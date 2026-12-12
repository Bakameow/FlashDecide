"""Track 5: Triton fused readout kernels (middle tier of the 3-tier ladder).

The hot kernel reads ``hidden_states[r, :]`` from HBM exactly once per readout
row, computes the fp32 RMSNorm in registers (no intermediate normalized-tensor
writeback), streams only the ``|C|`` valid ``option_token_ids[r, c]`` rows of
the weight matrix, applies the per-readout temperature, and finishes with an
online fp32 safe-softmax accumulated in a fixed sequential option order.

All kernels degrade gracefully: when Triton or a CUDA device is unavailable
(CPU CI nodes), ``triton_*`` wrappers raise ``RuntimeError`` and
``FusedOptionReadoutOp`` transparently falls back to the PyTorch reference.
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

from .reference import (
    masked_temperature_softmax,
    reference_fused_option_readout,
    reference_span_pool_readout,
    resolve_temperatures,
)

__all__ = [
    "TRITON_AVAILABLE",
    "triton_is_available",
    "triton_fused_option_readout",
    "triton_span_pool_readout",
]

# NOTE: the finite sentinel (-1.0e30) and -inf literals are inlined inside the
# jit kernels because @triton.jit cannot capture module-level globals.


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
        NW_ptr,  # [D] final-norm weight
        IDS_ptr,  # [N, C] int32 option row ids (-1 padding)
        TEMP_ptr,  # [N] fp32 temperatures
        LOGITS_ptr,  # [N, C] fp32 raw (pre-temperature) logits out
        PROBS_ptr,  # [N, C] fp32 softmax probs out
        D,
        C,
        stride_hn,
        stride_wn,
        EPS: tl.constexpr,
        ADD_UNIT_OFFSET: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        pid_n = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        # --- Load the hidden row once; RMSNorm in registers (fp32). ---
        h = tl.load(
            H_ptr + pid_n * stride_hn + offs_d, mask=mask_d, other=0.0
        ).to(tl.float32)
        ss = tl.sum(h * h, axis=0) / D
        inv_rms = 1.0 / tl.sqrt(ss + EPS)
        nw = tl.load(NW_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        if ADD_UNIT_OFFSET:
            nw = nw + 1.0
        x = tl.where(mask_d, h * inv_rms * nw, 0.0)

        inv_t = 1.0 / tl.load(TEMP_ptr + pid_n)

        # --- Pass A: sequential fixed-order option loop with online softmax stats. ---
        m_i = -1.0e30
        l_i = 0.0
        for c in range(0, C):
            row_id = tl.load(IDS_ptr + pid_n * C + c)
            valid = row_id >= 0
            safe_id = tl.where(valid, row_id, 0)
            w = tl.load(W_ptr + safe_id * stride_wn + offs_d, mask=mask_d, other=0.0).to(
                tl.float32
            )
            z = tl.sum(x * w, axis=0)
            z = tl.where(valid, z, float("-inf"))
            tl.store(LOGITS_ptr + pid_n * C + c, z)
            z_scaled = tl.where(valid, z * inv_t, -1.0e30)
            m_new = tl.maximum(m_i, z_scaled)
            l_i = l_i * tl.exp(m_i - m_new) + tl.exp(z_scaled - m_new)
            m_i = m_new

        # --- Pass B: finalize probs (re-reads only the tiny [C] logits row from L2). ---
        l_safe = tl.maximum(l_i, 1.0e-38)
        for c in range(0, C):
            row_id = tl.load(IDS_ptr + pid_n * C + c)
            valid = row_id >= 0
            z = tl.load(LOGITS_ptr + pid_n * C + c)
            p = tl.exp(tl.where(valid, z * inv_t, -1.0e30) - m_i) / l_safe
            tl.store(PROBS_ptr + pid_n * C + c, tl.where(valid, p, 0.0))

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
        stride_ht,
        stride_wn,
        EPS: tl.constexpr,
        ADD_UNIT_OFFSET: tl.constexpr,
        MEAN_POOL: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        pid_n = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        nw = tl.load(NW_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        if ADD_UNIT_OFFSET:
            nw = nw + 1.0
        inv_t = 1.0 / tl.load(TEMP_ptr + pid_n)

        m_i = -1.0e30
        l_i = 0.0
        for c in range(0, C):
            s = tl.load(SPAN_ptr + (pid_n * C + c) * 2)
            e = tl.load(SPAN_ptr + (pid_n * C + c) * 2 + 1)
            row_id = tl.load(ROWIDS_ptr + pid_n * C + c)
            valid = (s >= 0) & (e > s) & (row_id >= 0)
            s_safe = tl.where(valid, s, 0)
            e_safe = tl.where(valid, e, s_safe + 1)
            span_len = e_safe - s_safe

            # Pool per-token RMSNorm'ed vectors in fp32 registers.
            acc = tl.zeros([BLOCK_D], dtype=tl.float32)
            for t in range(s_safe, e_safe):
                h = tl.load(H_ptr + t * stride_ht + offs_d, mask=mask_d, other=0.0).to(
                    tl.float32
                )
                var = tl.sum(h * h, axis=0) / D
                xn = tl.where(mask_d, h * (1.0 / tl.sqrt(var + EPS)) * nw, 0.0)
                acc += xn
            pooled = acc / span_len if MEAN_POOL else acc

            safe_id = tl.where(row_id >= 0, row_id, 0)
            w = tl.load(W_ptr + safe_id * stride_wn + offs_d, mask=mask_d, other=0.0).to(
                tl.float32
            )
            z = tl.sum(pooled * w, axis=0)
            z = tl.where(valid, z, float("-inf"))
            tl.store(LOGITS_ptr + pid_n * C + c, z)
            z_scaled = tl.where(valid, z * inv_t, -1.0e30)
            m_new = tl.maximum(m_i, z_scaled)
            l_i = l_i * tl.exp(m_i - m_new) + tl.exp(z_scaled - m_new)
            m_i = m_new

        l_safe = tl.maximum(l_i, 1.0e-38)
        for c in range(0, C):
            row_id = tl.load(ROWIDS_ptr + pid_n * C + c)
            valid = row_id >= 0
            z = tl.load(LOGITS_ptr + pid_n * C + c)
            p = tl.exp(tl.where(valid, z * inv_t, -1.0e30) - m_i) / l_safe
            tl.store(PROBS_ptr + pid_n * C + c, tl.where(valid, p, 0.0))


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
    norm_weight: Tensor,
    *,
    eps: float = 1e-6,
    norm_add_unit_offset: bool = False,
    temperatures: Tensor | float | None = None,
) -> Tuple[Tensor, Tensor]:
    """Triton twin of :func:`reference_fused_option_readout` (CUDA only)."""
    device = hidden_states.device
    _require_triton(device)
    n_readout, dim = hidden_states.shape
    ids = option_token_ids.to(device=device, dtype=torch.int32).contiguous()
    temps = resolve_temperatures(temperatures, n_readout, device).contiguous()
    h = hidden_states.contiguous()
    w = vocab_weight.contiguous()
    nw = norm_weight.to(device=device).contiguous()
    n_opts = ids.shape[1]
    max_id = int(ids.max().item()) if ids.numel() else 0
    if max_id >= w.shape[0]:
        raise ValueError(
            f"option token id {max_id} out of range for vocab_weight rows {w.shape[0]}."
        )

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
        h.stride(0),
        w.stride(0),
        EPS=eps,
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
    norm_weight: Tensor,
    *,
    eps: float = 1e-6,
    norm_add_unit_offset: bool = False,
    temperatures: Tensor | float | None = None,
    pooling: str = "mean",
) -> Tuple[Tensor, Tensor]:
    """Triton twin of :func:`reference_span_pool_readout` (CUDA only)."""
    if pooling not in ("mean", "sum"):
        raise ValueError(f"pooling must be 'mean' or 'sum', got {pooling!r}.")
    device = hidden_states.device
    _require_triton(device)
    n_readout, n_opts = span_bounds.shape[0], span_bounds.shape[1]
    h = hidden_states.contiguous()
    w = vocab_weight.contiguous()
    nw = norm_weight.to(device=device).contiguous()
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
        h.stride(0),
        w.stride(0),
        EPS=eps,
        ADD_UNIT_OFFSET=norm_add_unit_offset,
        MEAN_POOL=(pooling == "mean"),
        BLOCK_D=block_d,
        num_warps=_pick_num_warps(block_d),
    )
    return probs, logits
