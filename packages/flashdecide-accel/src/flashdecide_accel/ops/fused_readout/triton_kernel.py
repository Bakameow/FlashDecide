"""Track 5: Triton fused readout kernels (middle tier of the 3-tier ladder).

100% CUDA-Graph capturable: zero host-blocking ``.item()`` / ``.any()`` calls
in the hot path; row bounds and ``-1`` padding slots are validated on-device,
and running online-softmax statistics ``(m_i, l_i)`` update strictly on valid
slots so extreme low temperatures never leak ``-1e30`` sentinel mass.
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor

try:  # pragma: no cover - exercised only on GPU nodes
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    TRITON_AVAILABLE = False

from .reference import resolve_temperatures

__all__ = [
    "TRITON_AVAILABLE",
    "triton_is_available",
    "triton_fused_option_readout",
    "triton_span_pool_readout",
]


def triton_is_available(device: torch.device | str) -> bool:
    """True when Triton is importable and ``device`` is a CUDA device."""
    if not TRITON_AVAILABLE:
        return False
    return torch.device(device).type == "cuda"


def _require_triton(device: torch.device) -> None:
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not importable on this node; use the reference path.")
    if device.type != "cuda":
        raise RuntimeError(f"Triton kernels require a CUDA device, got {device}.")


if TRITON_AVAILABLE:

    @triton.jit
    def _fused_option_readout_kernel(
        H_ptr,  # [N, D] hidden states
        W_ptr,  # [Rows, D] readout/lm_head weight
        NW_ptr,  # [D] final-norm weight (unused when HAS_NORM is False)
        IDS_ptr,  # [N, C] int32 option row ids (-1 padding)
        TEMP_ptr,  # [N] fp32 temperatures
        LOGITS_ptr,  # [N, C] fp32 raw (pre-temperature) logits out
        PROBS_ptr,  # [N, C] fp32 softmax probs out
        D,
        C,
        W_ROWS,
        stride_hn,
        stride_wn,
        EPS: tl.constexpr,
        HAS_NORM: tl.constexpr,
        ADD_UNIT_OFFSET: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        pid_n = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        h = tl.load(
            H_ptr + pid_n * stride_hn + offs_d, mask=mask_d, other=0.0
        ).to(tl.float32)
        if HAS_NORM:
            ss = tl.sum(h * h, axis=0) / D
            inv_rms = 1.0 / tl.sqrt(ss + EPS)
            nw = tl.load(NW_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            if ADD_UNIT_OFFSET:
                nw = nw + 1.0
            x = tl.where(mask_d, h * inv_rms * nw, 0.0)
        else:
            x = tl.where(mask_d, h, 0.0)

        inv_t = 1.0 / tl.load(TEMP_ptr + pid_n)

        # Pass A: sequential fixed-order option loop with valid-guarded online softmax.
        m_i = -float("inf")
        l_i = 0.0
        for c in range(0, C):
            row_id = tl.load(IDS_ptr + pid_n * C + c)
            valid = (row_id >= 0) & (row_id < W_ROWS)
            safe_id = tl.where(valid, row_id, 0)
            w = tl.load(W_ptr + safe_id * stride_wn + offs_d, mask=mask_d, other=0.0).to(
                tl.float32
            )
            z = tl.sum(x * w, axis=0)
            z_out = tl.where(valid, z, -float("inf"))
            tl.store(LOGITS_ptr + pid_n * C + c, z_out)

            z_scaled = z * inv_t
            m_cand = tl.maximum(m_i, z_scaled)
            m_new = tl.where(valid, m_cand, m_i)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - m_new))
            l_cand = l_i * alpha + tl.exp(z_scaled - m_new)
            l_i = tl.where(valid, l_cand, l_i)
            m_i = m_new

        # Pass B: finalize probs strictly on valid slots.
        l_safe = tl.maximum(l_i, 1.0e-38)
        m_safe = tl.where(m_i == -float("inf"), 0.0, m_i)
        for c in range(0, C):
            row_id = tl.load(IDS_ptr + pid_n * C + c)
            valid = (row_id >= 0) & (row_id < W_ROWS)
            z = tl.load(LOGITS_ptr + pid_n * C + c)
            p = tl.where(valid, tl.exp(z * inv_t - m_safe) / l_safe, 0.0)
            tl.store(PROBS_ptr + pid_n * C + c, p)

    @triton.jit
    def _span_pool_readout_kernel(
        H_ptr,  # [T, D] hidden states of the whole flat batch
        W_ptr,  # [Rows, D] readout weight
        NW_ptr,  # [D] final-norm weight
        SPAN_ptr,  # [N, C, 2] int32 (start, end) flat bounds; (-1, -1) padding
        ROWIDS_ptr,  # [N, C] int32 weight rows (-1 padding)
        TEMP_ptr,  # [N] fp32 temperatures
        LOGITS_ptr,  # [N, C] fp32 raw logits out
        PROBS_ptr,  # [N, C] fp32 probs out
        D,
        C,
        H_TOTAL,
        W_ROWS,
        stride_ht,
        stride_wn,
        EPS: tl.constexpr,
        HAS_NORM: tl.constexpr,
        ADD_UNIT_OFFSET: tl.constexpr,
        MEAN_POOL: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        pid_n = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        if HAS_NORM:
            nw = tl.load(NW_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            if ADD_UNIT_OFFSET:
                nw = nw + 1.0
        else:
            nw = tl.zeros([BLOCK_D], dtype=tl.float32) + 1.0
        inv_t = 1.0 / tl.load(TEMP_ptr + pid_n)

        m_i = -float("inf")
        l_i = 0.0
        for c in range(0, C):
            s = tl.load(SPAN_ptr + (pid_n * C + c) * 2)
            e = tl.load(SPAN_ptr + (pid_n * C + c) * 2 + 1)
            row_id = tl.load(ROWIDS_ptr + pid_n * C + c)
            valid = (s >= 0) & (e > s) & (e <= H_TOTAL) & (row_id >= 0) & (row_id < W_ROWS)
            s_safe = tl.where(valid, s, 0)
            e_safe = tl.where(valid, e, s_safe + 1)
            span_len = e_safe - s_safe

            acc = tl.zeros([BLOCK_D], dtype=tl.float32)
            for t in range(s_safe, e_safe):
                h = tl.load(H_ptr + t * stride_ht + offs_d, mask=mask_d, other=0.0).to(
                    tl.float32
                )
                if HAS_NORM:
                    var = tl.sum(h * h, axis=0) / D
                    xn = tl.where(mask_d, h * (1.0 / tl.sqrt(var + EPS)) * nw, 0.0)
                else:
                    xn = tl.where(mask_d, h, 0.0)
                acc += xn
            pooled = acc / span_len if MEAN_POOL else acc

            safe_id = tl.where(valid, row_id, 0)
            w = tl.load(W_ptr + safe_id * stride_wn + offs_d, mask=mask_d, other=0.0).to(
                tl.float32
            )
            z = tl.sum(pooled * w, axis=0)
            z_out = tl.where(valid, z, -float("inf"))
            tl.store(LOGITS_ptr + pid_n * C + c, z_out)

            z_scaled = z * inv_t
            m_cand = tl.maximum(m_i, z_scaled)
            m_new = tl.where(valid, m_cand, m_i)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - m_new))
            l_cand = l_i * alpha + tl.exp(z_scaled - m_new)
            l_i = tl.where(valid, l_cand, l_i)
            m_i = m_new

        l_safe = tl.maximum(l_i, 1.0e-38)
        m_safe = tl.where(m_i == -float("inf"), 0.0, m_i)
        for c in range(0, C):
            s = tl.load(SPAN_ptr + (pid_n * C + c) * 2)
            e = tl.load(SPAN_ptr + (pid_n * C + c) * 2 + 1)
            row_id = tl.load(ROWIDS_ptr + pid_n * C + c)
            valid = (s >= 0) & (e > s) & (e <= H_TOTAL) & (row_id >= 0) & (row_id < W_ROWS)
            z = tl.load(LOGITS_ptr + pid_n * C + c)
            p = tl.where(valid, tl.exp(z * inv_t - m_safe) / l_safe, 0.0)
            tl.store(PROBS_ptr + pid_n * C + c, p)


def _pick_num_warps(block_d: int) -> int:
    return 8 if block_d >= 4096 else 4


def _next_pow2(value: int) -> int:
    out = 1
    while out < value:
        out *= 2
    return out


def triton_fused_option_readout(
    hidden_states: Tensor,
    option_token_ids: Tensor,
    vocab_weight: Tensor,
    norm_weight: Tensor | None = None,
    *,
    eps: float = 1e-6,
    norm_add_unit_offset: bool = False,
    temperatures: Tensor | float | None = None,
) -> Tuple[Tensor, Tensor]:
    """Triton twin of :func:`reference_fused_option_readout` (CUDA & CUDAGraph safe)."""
    device = hidden_states.device
    _require_triton(device)
    n_readout, dim = hidden_states.shape
    ids = option_token_ids.to(device=device, dtype=torch.int32).contiguous()
    temps = resolve_temperatures(temperatures, n_readout, device).contiguous()
    h = hidden_states.contiguous()
    w = vocab_weight.contiguous()
    has_norm = norm_weight is not None
    nw = norm_weight.to(device=device).contiguous() if has_norm else h
    n_opts = ids.shape[1]

    logits = torch.empty((n_readout, n_opts), device=device, dtype=torch.float32)
    probs = torch.empty((n_readout, n_opts), device=device, dtype=torch.float32)
    block_d = _next_pow2(dim)
    grid = (n_readout,)
    _fused_option_readout_kernel[grid](
        h,
        w,
        nw,
        ids,
        temps,
        logits,
        probs,
        dim,
        n_opts,
        w.shape[0],
        h.stride(0),
        w.stride(0),
        EPS=eps,
        HAS_NORM=has_norm,
        ADD_UNIT_OFFSET=norm_add_unit_offset,
        BLOCK_D=block_d,
        num_warps=_pick_num_warps(block_d),
    )
    return probs, logits


def triton_span_pool_readout(
    hidden_states: Tensor,
    span_bounds: Tensor,
    span_row_ids: Tensor,
    vocab_weight: Tensor,
    norm_weight: Tensor | None = None,
    *,
    eps: float = 1e-6,
    norm_add_unit_offset: bool = False,
    temperatures: Tensor | float | None = None,
    pooling: str = "mean",
) -> Tuple[Tensor, Tensor]:
    """Triton twin of :func:`reference_span_pool_readout` (CUDA & CUDAGraph safe)."""
    if pooling not in ("mean", "sum"):
        raise ValueError(f"pooling must be 'mean' or 'sum', got {pooling!r}.")
    device = hidden_states.device
    _require_triton(device)
    n_readout, n_opts = span_bounds.shape[0], span_bounds.shape[1]
    h = hidden_states.contiguous()
    w = vocab_weight.contiguous()
    has_norm = norm_weight is not None
    nw = norm_weight.to(device=device).contiguous() if has_norm else h
    bounds = span_bounds.to(device=device, dtype=torch.int32).contiguous()
    row_ids = span_row_ids.to(device=device, dtype=torch.int32).contiguous()
    temps = resolve_temperatures(temperatures, n_readout, device).contiguous()

    logits = torch.empty((n_readout, n_opts), device=device, dtype=torch.float32)
    probs = torch.empty((n_readout, n_opts), device=device, dtype=torch.float32)
    dim = h.shape[1]
    block_d = _next_pow2(dim)
    grid = (n_readout,)
    _span_pool_readout_kernel[grid](
        h,
        w,
        nw,
        bounds,
        row_ids,
        temps,
        logits,
        probs,
        dim,
        n_opts,
        h.shape[0],
        w.shape[0],
        h.stride(0),
        w.stride(0),
        EPS=eps,
        HAS_NORM=has_norm,
        ADD_UNIT_OFFSET=norm_add_unit_offset,
        MEAN_POOL=(pooling == "mean"),
        BLOCK_D=block_d,
        num_warps=_pick_num_warps(block_d),
    )
    return probs, logits
