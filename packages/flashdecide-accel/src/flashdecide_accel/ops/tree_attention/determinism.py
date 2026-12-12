"""Track 7: ``DeterminismMode`` enforcement — batch-size invariant reductions.

Continuous batching normally lets floating-point results drift with batch
composition (split-K tile assignment, batch-dependent kernel selection,
atomics). FlashDecide eliminates every drift source for structured decisions:

- **fixed KV tile size** ``B_N = 64`` for all attention kernels
  (``sparse_query_attn``, ``triton_tree_attn``) — tile boundaries never
  depend on the surrounding batch;
- **fixed-order sequential fp32 online-softmax statistics** ``(m_i, l_i,
  acc_i)`` — KV tiles are consumed in ascending order, one program per
  (query row, head), no atomics and no cross-request reduction;
- **fixed-order option reduction** in the fused readout kernel (sequential
  ``c`` loop, fp32 statistics).

This module provides the reference implementations of those deterministic
reduction orders (used by unit tests to pin kernel parity) and the scope
resolution for :class:`DeterminismMode`:

- ``OFF``: no constraint (fastest, drift allowed);
- ``READOUT``: deterministic reduction at readout positions & the readout
  softmax (the default serving mode);
- ``FULL``: deterministic reduction everywhere (all attention rows).
"""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
from torch import Tensor

from flashdecide_protocol import DeterminismMode

__all__ = [
    "DETERMINISM_KV_TILE",
    "deterministic_readout_softmax",
    "deterministic_tiled_attention",
    "deterministic_scope",
]

DETERMINISM_KV_TILE = 64


def deterministic_scope(mode: DeterminismMode) -> Tuple[bool, bool]:
    """``(readout_deterministic, all_rows_deterministic)`` for a mode."""
    if mode == DeterminismMode.OFF:
        return False, False
    if mode == DeterminismMode.READOUT:
        return True, False
    if mode == DeterminismMode.FULL:
        return True, True
    raise ValueError(f"Unknown DeterminismMode: {mode!r}")


def deterministic_readout_softmax(
    raw_logits: Tensor,
    temperatures: Tensor,
    valid: Tensor,
    *,
    tile: int = 8,
) -> Tensor:
    """Sequential fixed-order fp32 softmax over option logits.

    Mirrors the fused readout kernel's reduction order exactly (chunked
    running statistics, never a whole-row ``torch.softmax`` whose reduction
    tree could differ across batch shapes).
    """
    logits = raw_logits.float()
    temps = temperatures.reshape(-1).float()
    n, c = logits.shape
    out = torch.zeros_like(logits)
    for i in range(n):
        m_i = -float("inf")
        l_i = 0.0
        stats: list[Tuple[float, float]] = []  # (m_before, z_scaled) per chunk
        for c0 in range(0, c, tile):
            chunk = logits[i, c0 : c0 + tile] / temps[i]
            chunk = torch.where(
                valid[i, c0 : c0 + tile], chunk, torch.full_like(chunk, -float("inf"))
            )
            m_chunk = float(chunk.max()) if chunk.numel() else -float("inf")
            m_new = max(m_i, m_chunk)
            l_i = l_i * (torch.exp(torch.tensor(m_i - m_new)).item() if m_i != -float("inf") else 0.0)
            l_i += float(torch.exp(chunk - m_new).sum())
            stats.append((m_new, chunk))
            m_i = m_new
        for c0, (m_new, chunk) in enumerate(stats):
            start = c0 * tile
            p = torch.exp(chunk - m_new) / max(l_i, 1e-38)
            p = torch.where(valid[i, start : start + tile], p, torch.zeros_like(p))
            out[i, start : start + p.shape[0]] = p
    return out


def deterministic_tiled_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    bidirectional: bool = False,
    sm_scale: float | None = None,
    tile: int = DETERMINISM_KV_TILE,
) -> Tensor:
    """Single-sequence attention with fixed-order 64-tile fp32 online softmax.

    One deterministic reduction per query row; mirrors the Triton kernels'
    accumulation order so tests can pin parity between CPU and GPU tiers
    independently of batch composition.
    """
    n_tok, h_q, d = q.shape
    _, h_kv, _ = k.shape
    rep = h_q // h_kv
    scale = sm_scale if sm_scale is not None else 1.0 / (d**0.5)
    k_rep = k.repeat_interleave(rep, dim=1) if rep > 1 else k
    v_rep = v.repeat_interleave(rep, dim=1) if rep > 1 else v
    q32, k32, v32 = q.float(), k_rep.float(), v_rep.float()

    out = torch.empty_like(q)
    for i in range(n_tok):
        vis_end = n_tok if bidirectional else i + 1
        for h in range(h_q):
            m_i = -float("inf")
            l_i = 0.0
            acc = torch.zeros(d, dtype=torch.float32)
            for n0 in range(0, vis_end, tile):
                end = min(n0 + tile, vis_end)
                scores = (k32[n0:end, h] @ q32[i, h]) * scale
                m_chunk = float(scores.max())
                m_new = max(m_i, m_chunk)
                alpha = torch.exp(torch.tensor(m_i - m_new)).item() if m_i != -float("inf") else 0.0
                p = torch.exp(scores - m_new)
                l_i = l_i * alpha + float(p.sum())
                acc = acc * alpha + p @ v32[n0:end, h]
                m_i = m_new
            out[i, h] = (acc / max(l_i, 1e-38)).to(q.dtype)
    return out
