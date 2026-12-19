"""Track 7: ``SharedTrunkBlockDiagonalAttention`` — tree-packed attention.

100% CUDA-Graph compatible when ``device_layout`` (from
``prepare_device_tree_layout``) is supplied before capture.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import torch
from torch import Tensor

from flashdecide_accel import TreeBranchLayout

try:  # pragma: no cover - exercised only on GPU nodes
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    TRITON_AVAILABLE = False

__all__ = [
    "DeviceTreeLayout",
    "SharedTrunkBlockDiagonalAttention",
    "prepare_device_tree_layout",
    "reference_shared_trunk_block_diagonal_attention",
    "TRITON_AVAILABLE",
]


def _layout_tensors(layout: TreeBranchLayout):
    total = max(
        [layout.trunk_len] + [end for _, end in layout.branch_phys_ranges] + [0]
    )
    branch_of = [-1] * total
    for b, (start, end) in enumerate(layout.branch_phys_ranges):
        for t in range(start, end):
            branch_of[t] = b
    return total, branch_of, layout.logical_rope_positions()


@dataclass(frozen=True)
class DeviceTreeLayout:
    """Pre-allocated GPU index tensors for CUDAGraph-safe tree attention."""

    total_tokens: int
    trunk_len: int
    row_branch: Tensor
    row_pos: Tensor
    branch_starts: Tensor
    branch_ends: Tensor


def prepare_device_tree_layout(
    layout: TreeBranchLayout,
    device: torch.device | str = "cuda",
) -> DeviceTreeLayout:
    """Materialize tree layout metadata on ``device`` once outside CUDAGraph capture."""
    total, branch_of, positions = _layout_tensors(layout)
    return DeviceTreeLayout(
        total_tokens=total,
        trunk_len=layout.trunk_len,
        row_branch=torch.tensor(branch_of, device=device, dtype=torch.int32),
        row_pos=torch.tensor(positions, device=device, dtype=torch.int32),
        branch_starts=torch.tensor(
            [s for s, _ in layout.branch_phys_ranges], device=device, dtype=torch.int32
        ),
        branch_ends=torch.tensor(
            [e for _, e in layout.branch_phys_ranges], device=device, dtype=torch.int32
        ),
    )


def reference_shared_trunk_block_diagonal_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    layout: TreeBranchLayout,
    *,
    bidirectional: bool = False,
    sm_scale: float | None = None,
) -> Tensor:
    """Pure PyTorch oracle (vectorized masked softmax in fp32)."""
    total, branch_of, positions = _layout_tensors(layout)
    n_tok, h_q, d = q.shape
    _, h_kv, _ = k.shape
    if q.shape[0] != total or k.shape[0] != total:
        raise ValueError("q/k/v rows must match the packed layout length.")
    if h_q % h_kv:
        raise ValueError(f"H_q={h_q} not divisible by H_kv={h_kv}.")
    rep = h_q // h_kv
    scale = sm_scale if sm_scale is not None else 1.0 / (d**0.5)

    branch_t = torch.tensor(branch_of, device=q.device, dtype=torch.long)
    bi = branch_t[:, None]
    bj = branch_t[None, :]
    allowed = torch.where(bi == -1, bj == -1, (bj == -1) | (bj == bi))
    if not bidirectional:
        pos_t = torch.tensor(positions, device=q.device, dtype=torch.long)
        allowed = allowed & (pos_t[None, :] <= pos_t[:, None])

    k_rep = k.repeat_interleave(rep, dim=1) if rep > 1 else k
    v_rep = v.repeat_interleave(rep, dim=1) if rep > 1 else v
    q32, k32, v32 = q.float(), k_rep.float(), v_rep.float()
    scores = torch.einsum("thd,shd->hts", q32, k32) * scale
    scores = scores.masked_fill(~allowed.unsqueeze(0), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = torch.einsum("hts,shd->thd", probs, v32)
    return out.to(q.dtype)


if TRITON_AVAILABLE:

    @triton.jit
    def _tree_block_diag_attn_kernel(
        Q_ptr,  # [T, H_q, d]
        K_ptr,  # [T, H_kv, d]
        V_ptr,  # [T, H_kv, d]
        OUT_ptr,  # [T, H_q, d]
        ROW_BRANCH_ptr,  # [T] int32 (-1 trunk)
        ROW_POS_ptr,  # [T] int32 logical positions
        BRANCH_STARTS_ptr,  # [M] int32
        BRANCH_ENDS_ptr,  # [M] int32
        sm_scale,
        TRUNK_LEN,
        D: tl.constexpr,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        GQA_REP: tl.constexpr,
        BIDIRECTIONAL: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0)
        t_q = pid // H_Q
        h = pid % H_Q
        h_kv = h // GQA_REP

        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        q = tl.load(Q_ptr + (t_q * H_Q + h) * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        pos_q = tl.load(ROW_POS_ptr + t_q)
        branch_q = tl.load(ROW_BRANCH_ptr + t_q)

        m_i = -1.0e30
        l_i = 0.0
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        # Pass 1: trunk tiles (visible to every query row).
        for n0 in range(0, TRUNK_LEN, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < TRUNK_LEN
            if BIDIRECTIONAL:
                vis = mask_n
            else:
                vis = mask_n & (tl.load(ROW_POS_ptr + tl.where(mask_n, offs_n, 0)) <= pos_q)
            k_tile = tl.load(
                K_ptr + (offs_n[:, None] * H_KV + h_kv) * D + offs_d[None, :],
                mask=vis[:, None] & mask_d[None, :],
                other=0.0,
            ).to(tl.float32)
            scores = tl.sum(k_tile * q[None, :], axis=1) * sm_scale
            scores = tl.where(vis, scores, -1.0e30)
            m_new = tl.maximum(m_i, tl.max(scores, axis=0))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(scores - m_new)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            v_tile = tl.load(
                V_ptr + (offs_n[:, None] * H_KV + h_kv) * D + offs_d[None, :],
                mask=vis[:, None] & mask_d[None, :],
                other=0.0,
            ).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
            m_i = m_new

        # Pass 2: own branch tiles (skipped for trunk query rows).
        if branch_q >= 0:
            b_start = tl.load(BRANCH_STARTS_ptr + branch_q)
            b_end = tl.load(BRANCH_ENDS_ptr + branch_q)
            for n0 in range(b_start, b_end, BLOCK_N):
                offs_n = n0 + tl.arange(0, BLOCK_N)
                mask_n = offs_n < b_end
                pos_n = tl.load(ROW_POS_ptr + tl.where(mask_n, offs_n, 0))
                if BIDIRECTIONAL:
                    vis = mask_n
                else:
                    vis = mask_n & (pos_n <= pos_q)
                k_tile = tl.load(
                    K_ptr + (offs_n[:, None] * H_KV + h_kv) * D + offs_d[None, :],
                    mask=vis[:, None] & mask_d[None, :],
                    other=0.0,
                ).to(tl.float32)
                scores = tl.sum(k_tile * q[None, :], axis=1) * sm_scale
                scores = tl.where(vis, scores, -1.0e30)
                m_new = tl.maximum(m_i, tl.max(scores, axis=0))
                alpha = tl.exp(m_i - m_new)
                p = tl.exp(scores - m_new)
                l_i = l_i * alpha + tl.sum(p, axis=0)
                v_tile = tl.load(
                    V_ptr + (offs_n[:, None] * H_KV + h_kv) * D + offs_d[None, :],
                    mask=vis[:, None] & mask_d[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
                m_i = m_new

        inv_l = 1.0 / tl.maximum(l_i, 1.0e-38)
        tl.store(
            OUT_ptr + (t_q * H_Q + h) * D + offs_d,
            (acc * inv_l).to(OUT_ptr.dtype.element_ty),
            mask=mask_d,
        )


class SharedTrunkBlockDiagonalAttention:
    """Dispatching tree attention op: Triton block-sparse kernel -> reference."""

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
        layout: TreeBranchLayout | None = None,
        *,
        bidirectional: bool = False,
        sm_scale: float | None = None,
        device_layout: DeviceTreeLayout | None = None,
    ) -> Tensor:
        if self._prefer_triton(q.device):
            return self._triton_forward(
                q, k, v, layout, bidirectional, sm_scale, device_layout=device_layout
            )
        if layout is None:
            raise ValueError("layout is required on the non-Triton reference path.")
        return reference_shared_trunk_block_diagonal_attention(
            q, k, v, layout, bidirectional=bidirectional, sm_scale=sm_scale
        )

    def forward_block(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        rows: Sequence[int] | Tensor,
        *,
        bidirectional: bool = True,
        sm_scale: float | None = None,
    ) -> Tensor:
        """Attention restricted to one explicit row block (dispatches to Triton on CUDA)."""
        if isinstance(rows, Tensor):
            idx = rows.to(device=q.device, dtype=torch.long)
            n_rows = int(idx.shape[0])
        else:
            row_list = list(rows)
            idx = torch.as_tensor(row_list, dtype=torch.long, device=q.device)
            n_rows = len(row_list)
        sub_layout = TreeBranchLayout(
            request_id="block",
            trunk_phys_start=0,
            trunk_len=0,
            branch_phys_ranges=((0, n_rows),),
            branch_readout_phys_indices=(n_rows - 1,) if n_rows else (),
        )
        return self.forward(
            q[idx], k[idx], v[idx], sub_layout, bidirectional=bidirectional, sm_scale=sm_scale
        )

    forward_native = staticmethod(reference_shared_trunk_block_diagonal_attention)

    def _triton_forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        layout: TreeBranchLayout | None,
        bidirectional: bool,
        sm_scale: float | None,
        *,
        device_layout: DeviceTreeLayout | None = None,
    ) -> Tensor:
        if device_layout is None:
            if layout is None:
                raise ValueError("Either layout or device_layout must be provided.")
            device_layout = prepare_device_tree_layout(layout, device=q.device)

        n_tok, h_q, d = q.shape
        if n_tok != device_layout.total_tokens:
            raise ValueError("q/k/v rows must match device_layout.total_tokens.")
        _, h_kv, _ = k.shape
        rep = h_q // h_kv
        scale = sm_scale if sm_scale is not None else 1.0 / (d**0.5)

        q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
        out = torch.empty_like(q_c)
        block_d = 1
        while block_d < d:
            block_d *= 2
        _tree_block_diag_attn_kernel[(n_tok * h_q,)](
            q_c,
            k_c,
            v_c,
            out,
            device_layout.row_branch,
            device_layout.row_pos,
            device_layout.branch_starts,
            device_layout.branch_ends,
            scale,
            device_layout.trunk_len,
            D=d,
            H_Q=h_q,
            H_KV=h_kv,
            GQA_REP=rep,
            BIDIRECTIONAL=bidirectional,
            BLOCK_N=64,
            BLOCK_D=block_d,
            num_warps=4,
        )
        return out

    __call__ = forward
