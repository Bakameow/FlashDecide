"""Track 6: ``SparseQueryGatherAttention`` — readout-only attention rows.

100% CUDA-Graph compatible when ``precomputed_vis_bounds=(vis_start_t, vis_end_t)``
is supplied on-device (or via ``prepare_sparse_query_bounds`` before capture).
"""

from __future__ import annotations

from typing import Sequence, Tuple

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

__all__ = [
    "SparseQueryGatherAttention",
    "prepare_sparse_query_bounds",
    "reference_sparse_query_attention",
]


def _r_max_per_sequence(
    cu_seqlens: Sequence[int],
    readout_flat_indices: Sequence[int],
    total_tokens: int,
) -> list[int]:
    n_seqs = len(cu_seqlens) - 1
    seq_of = [0] * total_tokens
    for s in range(n_seqs):
        for t in range(cu_seqlens[s], cu_seqlens[s + 1]):
            seq_of[t] = s
    r_max = [-1] * n_seqs
    for r in readout_flat_indices:
        r = int(r)
        if not (0 <= r < total_tokens):
            raise ValueError(f"readout flat index {r} out of range [0, {total_tokens}).")
        s = seq_of[r]
        r_max[s] = max(r_max[s], r)
    return r_max


def prepare_sparse_query_bounds(
    query_flat_indices: Sequence[int],
    cu_seqlens: Sequence[int],
    total_tokens: int,
    *,
    bidirectional: bool = False,
    device: torch.device | str = "cuda",
) -> Tuple[Tensor, Tensor]:
    """Pre-allocate device ``int32`` ``(vis_start, vis_end)`` tensors for CUDAGraph capture."""
    r_max = _r_max_per_sequence(cu_seqlens, query_flat_indices, total_tokens)
    seq_of = [0] * total_tokens
    for s in range(len(cu_seqlens) - 1):
        for t in range(cu_seqlens[s], cu_seqlens[s + 1]):
            seq_of[t] = s
    vis_start_l, vis_end_l = [], []
    for r_flat in query_flat_indices:
        r_flat = int(r_flat)
        s = seq_of[r_flat]
        vis_start_l.append(cu_seqlens[s])
        vis_end_l.append((r_max[s] + 1) if bidirectional else (r_flat + 1))
    return (
        torch.tensor(vis_start_l, device=device, dtype=torch.int32),
        torch.tensor(vis_end_l, device=device, dtype=torch.int32),
    )


def reference_sparse_query_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    query_flat_indices: Sequence[int],
    cu_seqlens: Sequence[int],
    *,
    bidirectional: bool = False,
    sm_scale: float | None = None,
) -> Tensor:
    """Pure PyTorch oracle."""
    n_r, h_q, d = q.shape
    total, h_kv, _ = k.shape
    if n_r != len(query_flat_indices):
        raise ValueError(
            f"q has {n_r} readout rows but {len(query_flat_indices)} query_flat_indices given."
        )
    if h_q % h_kv != 0:
        raise ValueError(f"H_q={h_q} not divisible by H_kv={h_kv}.")
    rep = h_q // h_kv
    scale = sm_scale if sm_scale is not None else 1.0 / (d**0.5)
    r_max = _r_max_per_sequence(cu_seqlens, query_flat_indices, total)

    out = torch.empty_like(q)
    q32 = q.float()
    k32 = k.float().repeat_interleave(rep, dim=1) if rep > 1 else k.float()
    v32 = v.float().repeat_interleave(rep, dim=1) if rep > 1 else v.float()
    for i, r_flat in enumerate(query_flat_indices):
        r_flat = int(r_flat)
        s = next(s for s in range(len(cu_seqlens) - 1) if cu_seqlens[s] <= r_flat < cu_seqlens[s + 1])
        vis_start = cu_seqlens[s]
        vis_end = (r_max[s] + 1) if bidirectional else (r_flat + 1)
        keys = k32[vis_start:vis_end].transpose(0, 1)
        vals = v32[vis_start:vis_end].transpose(0, 1)
        scores = torch.einsum("hd,hld->hl", q32[i], keys) * scale
        probs = torch.softmax(scores, dim=-1)
        out[i] = torch.einsum("hl,hld->hd", probs, vals).to(q.dtype)
    return out


if TRITON_AVAILABLE:

    @triton.jit
    def _sparse_query_attn_kernel(
        Q_ptr,  # [N_r, H_q, d]
        K_ptr,  # [T, H_kv, d]
        V_ptr,  # [T, H_kv, d]
        OUT_ptr,  # [N_r, H_q, d]
        VIS_START_ptr,  # [N_r] int32 inclusive visible start per query
        VIS_END_ptr,  # [N_r] int32 exclusive visible end per query
        sm_scale,
        D: tl.constexpr,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        GQA_REP: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0)
        i = pid // H_Q
        h = pid % H_Q
        h_kv = h // GQA_REP

        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        q = tl.load(
            Q_ptr + (i * H_Q + h) * D + offs_d, mask=mask_d, other=0.0
        ).to(tl.float32)

        vis_start = tl.load(VIS_START_ptr + i)
        vis_end = tl.load(VIS_END_ptr + i)

        m_i = -1.0e30
        l_i = 0.0
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        for n0 in range(vis_start, vis_end, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < vis_end
            k_tile = tl.load(
                K_ptr + (offs_n[:, None] * H_KV + h_kv) * D + offs_d[None, :],
                mask=mask_n[:, None] & mask_d[None, :],
                other=0.0,
            ).to(tl.float32)
            scores = tl.sum(k_tile * q[None, :], axis=1) * sm_scale
            scores = tl.where(mask_n, scores, -1.0e30)
            m_new = tl.maximum(m_i, tl.max(scores, axis=0))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(scores - m_new)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            v_tile = tl.load(
                V_ptr + (offs_n[:, None] * H_KV + h_kv) * D + offs_d[None, :],
                mask=mask_n[:, None] & mask_d[None, :],
                other=0.0,
            ).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
            m_i = m_new

        inv_l = 1.0 / tl.maximum(l_i, 1.0e-38)
        tl.store(
            OUT_ptr + (i * H_Q + h) * D + offs_d,
            (acc * inv_l).to(OUT_ptr.dtype.element_ty),
            mask=mask_d,
        )


class SparseQueryGatherAttention:
    """Dispatching operator: Triton flash-decoding-style kernel -> PyTorch reference."""

    def __init__(self, use_triton: bool | None = None) -> None:
        self.use_triton = use_triton

    def _prefer_triton(self, device: torch.device) -> bool:
        if self.use_triton is False:
            return False
        if self.use_triton is True:
            if not (TRITON_AVAILABLE and device.type == "cuda"):
                raise RuntimeError("use_triton=True but Triton/CUDA is unavailable.")
            return True
        return TRITON_AVAILABLE and device.type == "cuda"

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        query_flat_indices: Sequence[int] = (),
        cu_seqlens: Sequence[int] = (),
        *,
        bidirectional: bool = False,
        sm_scale: float | None = None,
        precomputed_vis_bounds: Tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        device = q.device
        if self._prefer_triton(device):
            return self._triton_forward(
                q,
                k,
                v,
                query_flat_indices,
                cu_seqlens,
                bidirectional=bidirectional,
                sm_scale=sm_scale,
                precomputed_vis_bounds=precomputed_vis_bounds,
            )
        return reference_sparse_query_attention(
            q,
            k,
            v,
            query_flat_indices,
            cu_seqlens,
            bidirectional=bidirectional,
            sm_scale=sm_scale,
        )

    forward_native = staticmethod(reference_sparse_query_attention)

    def _triton_forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        query_flat_indices: Sequence[int],
        cu_seqlens: Sequence[int],
        *,
        bidirectional: bool,
        sm_scale: float | None,
        precomputed_vis_bounds: Tuple[Tensor, Tensor] | None,
    ) -> Tensor:
        n_r, h_q, d = q.shape
        total, h_kv, _ = k.shape
        rep = h_q // h_kv
        scale = sm_scale if sm_scale is not None else 1.0 / (d**0.5)

        if precomputed_vis_bounds is not None:
            vis_start_t, vis_end_t = precomputed_vis_bounds
            if vis_start_t.shape[0] != n_r or vis_end_t.shape[0] != n_r:
                raise ValueError("precomputed_vis_bounds length must match q.shape[0].")
        else:
            if n_r != len(query_flat_indices):
                raise ValueError(
                    f"q has {n_r} readout rows but {len(query_flat_indices)} query_flat_indices given."
                )
            vis_start_t, vis_end_t = prepare_sparse_query_bounds(
                query_flat_indices,
                cu_seqlens,
                total,
                bidirectional=bidirectional,
                device=q.device,
            )

        q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
        out = torch.empty_like(q_c)
        grid = (n_r * h_q,)
        block_d = 1
        while block_d < d:
            block_d *= 2
        _sparse_query_attn_kernel[grid](
            q_c,
            k_c,
            v_c,
            out,
            vis_start_t,
            vis_end_t,
            scale,
            D=d,
            H_Q=h_q,
            H_KV=h_kv,
            GQA_REP=rep,
            BLOCK_N=64,
            BLOCK_D=block_d,
            num_warps=4,
        )
        return out

    __call__ = forward
