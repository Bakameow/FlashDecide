"""Track 6: ``SparseQueryGatherAttention`` — readout-only attention rows.

Computes GQA/MHA attention exclusively for ``Q_readout [N_readout, H_q, d]``
attending over each readout's visible K/V history, collapsing the last
``full_attention`` layer from an ``O(L^2)`` (bidirectional matrix) /
``[L-1, L]``-row problem to ``N_readout`` single-query ``1 x L``
dot-product attentions (docs/D3_VLLM_BASELINE.md §2.3, Track 6).

Visibility semantics (lossless in both ``d3`` attention modes):

- ``causal``: readout at flat position ``r`` sees ``[seq_start, r]``;
- ``bidirectional`` (``noncausal_full_attention``): readout sees
  ``[seq_start, r_max]`` of its sequence, where ``r_max`` is the last
  readout of the sequence — tokens beyond ``r_max`` are never computed and
  never visible (matching the lossless-pruning contract).

Both tiers keep all softmax statistics in fp32; the Triton kernel processes
KV tiles sequentially at a fixed ``BLOCK_N = 64`` so results are
batch-composition invariant (DeterminismMode-friendly).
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

__all__ = ["SparseQueryGatherAttention", "reference_sparse_query_attention"]

_NEG_INF = float("-inf")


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
    """Pure PyTorch oracle.

    Args:
        q: ``[N_r, H_q, d]`` readout queries.
        k, v: ``[T, H_kv, d]`` full-width K/V (rows outside the computed
            Zone-1/2 range are ignored via visibility masking).
        query_flat_indices: flat position of each query row.
        cu_seqlens: ragged sequence boundaries.

    Returns:
        ``[N_r, H_q, d]`` attention output in ``q.dtype`` (softmax fp32).
    """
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
        keys = k32[vis_start:vis_end].transpose(0, 1)  # [H_q, L_vis, d]
        vals = v32[vis_start:vis_end].transpose(0, 1)
        scores = torch.einsum("hd,hld->hl", q32[i], keys) * scale  # [H_q, L_vis]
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
        pid = tl.program_id(0)  # (n_r * H_Q + h)
        i = pid // H_Q
        h = pid % H_Q
        h_kv = h // GQA_REP

        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        q = tl.load(
            Q_ptr + (i * H_Q + h) * D + offs_d, mask=mask_d, other=0.0
        ).to(tl.float32)

        # The wrapper folds causal masking into [vis_start, vis_end): under
        # causal mode vis_end = r + 1, under bidirectional vis_end = r_max + 1.
        vis_start = tl.load(VIS_START_ptr + i)
        vis_end = tl.load(VIS_END_ptr + i)

        m_i = -1.0e30
        l_i = 0.0
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        for n0 in range(vis_start, vis_end, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < vis_end
            kv_head = h_kv
            k_tile = tl.load(
                K_ptr + (offs_n[:, None] * H_KV + kv_head) * D + offs_d[None, :],
                mask=mask_n[:, None] & mask_d[None, :],
                other=0.0,
            ).to(tl.float32)  # [BLOCK_N, BLOCK_D]
            scores = tl.sum(k_tile * q[None, :], axis=1) * sm_scale  # [BLOCK_N]
            scores = tl.where(mask_n, scores, -1.0e30)
            m_new = tl.maximum(m_i, tl.max(scores, axis=0))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(scores - m_new)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            v_tile = tl.load(
                V_ptr + (offs_n[:, None] * H_KV + kv_head) * D + offs_d[None, :],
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
        query_flat_indices: Sequence[int],
        cu_seqlens: Sequence[int],
        *,
        bidirectional: bool = False,
        sm_scale: float | None = None,
    ) -> Tensor:
        device = q.device
        if self._prefer_triton(device):
            return self._triton_forward(
                q, k, v, query_flat_indices, cu_seqlens,
                bidirectional=bidirectional, sm_scale=sm_scale,
            )
        return reference_sparse_query_attention(
            q, k, v, query_flat_indices, cu_seqlens,
            bidirectional=bidirectional, sm_scale=sm_scale,
        )

    forward_native = reference_sparse_query_attention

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
    ) -> Tensor:
        n_r, h_q, d = q.shape
        total, h_kv, _ = k.shape
        if n_r != len(query_flat_indices):
            raise ValueError(
                f"q has {n_r} readout rows but {len(query_flat_indices)} query_flat_indices given."
            )
        rep = h_q // h_kv
        scale = sm_scale if sm_scale is not None else 1.0 / (d**0.5)
        r_max = _r_max_per_sequence(cu_seqlens, query_flat_indices, total)
        seq_of = [0] * total
        for s in range(len(cu_seqlens) - 1):
            for t in range(cu_seqlens[s], cu_seqlens[s + 1]):
                seq_of[t] = s

        vis_start_l, vis_end_l = [], []
        for r_flat in query_flat_indices:
            r_flat = int(r_flat)
            s = seq_of[r_flat]
            vis_start_l.append(cu_seqlens[s])
            vis_end_l.append((r_max[s] + 1) if bidirectional else (r_flat + 1))
        device = q.device
        vis_start_t = torch.tensor(vis_start_l, device=device, dtype=torch.int32)
        vis_end_t = torch.tensor(vis_end_l, device=device, dtype=torch.int32)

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
