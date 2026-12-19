"""Track 6: lossless last-layer readout pruner.

Compatible with both duck-typed mini-transformer layers and real HuggingFace /
vLLM decoder layers (``Qwen3_5DecoderLayer`` with fused ``[2 * H_q * head_dim]``
``q_proj`` query+gate & ``q_norm``/``k_norm`` ``nn.Module``s + partial M-RoPE,
``Qwen3DecoderLayer``, ``Qwen2DecoderLayer``, ``LlamaDecoderLayer``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence, Tuple

import torch
from torch import Tensor

from .sparse_query_attn import SparseQueryGatherAttention, prepare_sparse_query_bounds
from .zones import LastLayerZonePlan

__all__ = [
    "DeviceZonePlan",
    "LastLayerReadoutPruner",
    "FlatKVCache",
    "apply_rope_reference",
    "apply_cos_sin_rope",
]


def _rmsnorm(x: Tensor, weight: Tensor, eps: float, add_unit_offset: bool) -> Tensor:
    x32 = x.float()
    y = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + eps)
    w = weight.float()
    if add_unit_offset:
        w = 1.0 + w
    return (y * w).to(x.dtype)


def apply_cos_sin_rope(x: Tensor, cos_rows: Tensor, sin_rows: Tensor) -> Tensor:
    """Apply precomputed ``(cos_rows, sin_rows)`` ``[N, rot_dim]`` to ``x`` ``[N, H, head_dim]``.

    Matches HuggingFace ``apply_rotary_pos_emb`` (including partial RoPE where
    ``rot_dim < head_dim``, e.g., ``d3`` ``rot_dim=64`` of ``head_dim=256``).
    """
    rot_dim = cos_rows.shape[-1]
    x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
    half = rot_dim // 2
    rotated = torch.cat([-x_rot[..., half:], x_rot[..., :half]], dim=-1)
    c = cos_rows.unsqueeze(1)
    s = sin_rows.unsqueeze(1)
    out_rot = (x_rot * c) + (rotated * s)
    return torch.cat([out_rot, x_pass], dim=-1).to(x.dtype)


def apply_rope_reference(
    q: Tensor,
    k: Tensor,
    positions: Sequence[int] | Tensor,
    *,
    rotary_dim: int | None = None,
    base: float = 10000.0,
) -> Tuple[Tensor, Tensor]:
    """Standard RoPE with the HF ``rotate_half`` pairing convention."""
    _, _, d = q.shape
    r_dim = rotary_dim if rotary_dim is not None else d
    if r_dim % 2:
        raise ValueError(f"rotary_dim must be even, got {r_dim}.")
    inv_freq_half = 1.0 / (
        base ** (torch.arange(0, r_dim, 2, dtype=torch.float32, device=q.device) / r_dim)
    )
    if isinstance(positions, Tensor):
        pos = positions.to(device=q.device, dtype=torch.float32).reshape(-1)
    else:
        pos = torch.tensor(list(positions), dtype=torch.float32, device=q.device)
    angles = pos[:, None] * inv_freq_half[None, :]
    cos = torch.cat([angles.cos(), angles.cos()], dim=-1)
    sin = torch.cat([angles.sin(), angles.sin()], dim=-1)
    # Note: keep exact float32 precision matching MockAttention's reference
    def _rotate_fp32(x: Tensor) -> Tensor:
        x32 = x.float()
        x_rot, x_pass = x32[..., :r_dim], x32[..., r_dim:]
        half = r_dim // 2
        x1, x2 = x_rot[..., :half], x_rot[..., half:]
        cos_h = angles.cos()[:, None, :]
        sin_h = angles.sin()[:, None, :]
        rotated = torch.cat([x1 * cos_h - x2 * sin_h, x2 * cos_h + x1 * sin_h], dim=-1)
        return torch.cat([rotated, x_pass], dim=-1).to(x.dtype)

    return _rotate_fp32(q), _rotate_fp32(k)


@dataclass(frozen=True)
class DeviceZonePlan:
    """Pre-allocated GPU index tensors for 100% CUDAGraph-safe pruned execution."""

    kv_idx: Tensor
    readout_idx: Tensor
    vis_start: Tensor
    vis_end: Tensor
    readout_list: Tuple[int, ...]

    @classmethod
    def from_plan(
        cls,
        plan: LastLayerZonePlan,
        *,
        bidirectional: bool = False,
        device: torch.device | str = "cuda",
    ) -> "DeviceZonePlan":
        ro_sorted = tuple(sorted(int(i) for i in plan.readout_flat_indices))
        vis_start, vis_end = prepare_sparse_query_bounds(
            ro_sorted,
            plan.cu_seqlens,
            plan.total_tokens,
            bidirectional=bidirectional,
            device=device,
        )
        return cls(
            kv_idx=torch.tensor(plan.kv_compute_indices, dtype=torch.long, device=device),
            readout_idx=torch.tensor(ro_sorted, dtype=torch.long, device=device),
            vis_start=vis_start,
            vis_end=vis_end,
            readout_list=ro_sorted,
        )


class FlatKVCache:
    """Simple full-width flat KV sidecar used by tests & micro-benchmarks."""

    def __init__(self, total_tokens: int, num_kv_heads: int, head_dim: int) -> None:
        self.k_cache = torch.zeros(total_tokens, num_kv_heads, head_dim)
        self.v_cache = torch.zeros(total_tokens, num_kv_heads, head_dim)
        self.written_indices: tuple[int, ...] = ()

    def write(self, flat_indices: Sequence[int] | Tensor, k: Tensor, v: Tensor) -> None:
        if isinstance(flat_indices, Tensor):
            idx = flat_indices.to(device=k.device, dtype=torch.long)
            if not idx.is_cuda:
                self.written_indices = tuple(int(i) for i in idx.tolist())
        else:
            idx = torch.as_tensor(list(flat_indices), dtype=torch.long, device=k.device)
            self.written_indices = tuple(int(i) for i in flat_indices)
        self.k_cache[idx] = k.to(self.k_cache.device).to(self.k_cache.dtype)
        self.v_cache[idx] = v.to(self.v_cache.device).to(self.v_cache.dtype)

    def to(self, device) -> "FlatKVCache":
        self.k_cache = self.k_cache.to(device)
        self.v_cache = self.v_cache.to(device)
        return self


def _infer_attn_geometry(attn) -> Tuple[int, int, int, bool]:
    """Infer ``(h_q, h_kv, head_dim, has_fused_q_gate)`` across HF & mock attention layers.

    Handles ``Qwen3_5Attention`` where ``q_proj`` outputs ``2 * h_q * head_dim``
    (interleaved query + output gate per head) while ``o_proj`` consumes
    ``h_q * head_dim``.
    """
    q_rows = int(attn.q_proj.weight.shape[0])
    k_rows = int(attn.k_proj.weight.shape[0])
    o_in_cols = int(attn.o_proj.weight.shape[1])

    head_dim = getattr(attn, "head_dim", None)
    if head_dim is None:
        for attr in ("num_attention_heads", "num_heads", "n_heads", "H_q", "h_q"):
            n_h = getattr(attn, attr, None)
            if n_h:
                head_dim = o_in_cols // int(n_h)
                break
    if not head_dim or o_in_cols % int(head_dim) != 0 or k_rows % int(head_dim) != 0:
        raise ValueError(
            "Cannot infer (H_q, H_kv, head_dim) from self_attn; expose `head_dim`."
        )
    head_dim = int(head_dim)
    h_q = o_in_cols // head_dim
    h_kv = k_rows // head_dim
    if q_rows == 2 * o_in_cols:
        has_fused_q_gate = True
    elif q_rows == o_in_cols:
        has_fused_q_gate = False
    else:
        raise ValueError(
            f"Unsupported q_proj/o_proj shape ratio: q_rows={q_rows}, o_in_cols={o_in_cols}."
        )
    return h_q, h_kv, head_dim, has_fused_q_gate


def _apply_head_norm(
    x: Tensor,
    attn,
    module_attr: str,
    weight_attr: str,
    eps: float,
    add_unit_offset: bool,
) -> Tensor:
    norm_mod = getattr(attn, module_attr, None)
    if norm_mod is not None and callable(norm_mod):
        return norm_mod(x)
    norm_w = getattr(attn, weight_attr, None)
    if norm_w is not None:
        return _rmsnorm(x, norm_w.to(x.device), eps, add_unit_offset)
    return x


class LastLayerReadoutPruner:
    """Zone-aware pruned forward for the final decoder layer."""

    def __init__(self, *, sm_scale: float | None = None, use_triton: bool | None = None) -> None:
        self.sm_scale = sm_scale
        self.attn = SparseQueryGatherAttention(use_triton=use_triton)

    def forward_pruned(
        self,
        layer,
        hidden_states: Tensor,
        plan: LastLayerZonePlan,
        *,
        position_ids: Tensor | Sequence[int] | None = None,
        position_embeddings: Tuple[Tensor, Tensor] | None = None,
        bidirectional: bool = False,
        kv_cache=None,
        rope_fn: Callable[[Tensor, Tensor, Sequence[int] | Tensor], Tuple[Tensor, Tensor]] | None = None,
        norm_eps: float = 1e-6,
        norm_add_unit_offset: bool = False,
        rope_rotary_dim: int | None = None,
        device_plan: DeviceZonePlan | None = None,
    ) -> Tensor:
        """Run the pruned last-layer forward and return ``[T, D]`` outputs."""
        attn = layer.self_attn
        total, _ = hidden_states.shape
        device = hidden_states.device
        h_q, h_kv, head_dim, has_fused_q_gate = _infer_attn_geometry(attn)

        if position_ids is None:
            position_ids = torch.tensor(
                [t - plan.cu_seqlens[plan.sequence_of(t)] for t in range(total)],
                dtype=torch.long,
                device=device,
            )
        elif isinstance(position_ids, Tensor):
            position_ids = position_ids.to(device=device, dtype=torch.long).reshape(-1)
        else:
            position_ids = torch.tensor(list(position_ids), dtype=torch.long, device=device)

        if device_plan is not None:
            kv_idx = device_plan.kv_idx
            readout_idx = device_plan.readout_idx
            pre_bounds = (device_plan.vis_start, device_plan.vis_end)
            ro_list = device_plan.readout_list
            have_kv = kv_idx.shape[0] > 0
            have_readout = readout_idx.shape[0] > 0
        else:
            kv_idx = torch.as_tensor(plan.kv_compute_indices, dtype=torch.long, device=device)
            ro_list = tuple(sorted(int(i) for i in plan.readout_flat_indices))
            readout_idx = torch.as_tensor(ro_list, dtype=torch.long, device=device)
            pre_bounds = None
            have_kv = len(plan.kv_compute_indices) > 0
            have_readout = len(ro_list) > 0

        cos_all: Tensor | None = None
        sin_all: Tensor | None = None
        if position_embeddings is not None:
            cos_raw, sin_raw = position_embeddings
            cos_all = cos_raw.reshape(-1, cos_raw.shape[-1])
            sin_all = sin_raw.reshape(-1, sin_raw.shape[-1])

        rope = (
            rope_fn
            if rope_fn is not None
            else (lambda q, k, p: apply_rope_reference(q, k, p, rotary_dim=rope_rotary_dim))
        )

        output = hidden_states.clone()

        # ---- Zone 1 + Zone 2 KV path: input_layernorm -> K/V -> k_norm -> RoPE(K). ----
        k_buf = torch.zeros(total, h_kv, head_dim, dtype=hidden_states.dtype, device=device)
        v_buf = torch.zeros(total, h_kv, head_dim, dtype=hidden_states.dtype, device=device)
        if have_kv:
            normed_kv = layer.input_layernorm(hidden_states[kv_idx])
            k_kv = attn.k_proj(normed_kv).view(-1, h_kv, head_dim)
            v_kv = attn.v_proj(normed_kv).view(-1, h_kv, head_dim)
            k_kv = _apply_head_norm(
                k_kv, attn, "k_norm", "k_norm_weight", norm_eps, norm_add_unit_offset
            )
            if cos_all is not None and sin_all is not None:
                k_rope = apply_cos_sin_rope(k_kv, cos_all[kv_idx], sin_all[kv_idx])
            else:
                k_rope, _ = rope(k_kv, k_kv, position_ids[kv_idx])
            k_buf[kv_idx] = k_rope
            v_buf[kv_idx] = v_kv
            if kv_cache is not None:
                kv_cache.write(kv_idx if device_plan is not None else plan.kv_compute_indices, k_rope, v_kv)

        if not have_readout:
            return output

        # ---- Zone 2 full compute: Q (+ fused gate) -> q_norm -> RoPE -> 1xL attention. ----
        normed_ro = layer.input_layernorm(hidden_states[readout_idx])
        fused_gate: Tensor | None = None
        if has_fused_q_gate:
            q_raw, gate_raw = torch.chunk(
                attn.q_proj(normed_ro).view(-1, h_q, head_dim * 2), 2, dim=-1
            )
            q_ro = q_raw.contiguous()
            fused_gate = gate_raw.reshape(-1, h_q * head_dim)
        else:
            q_ro = attn.q_proj(normed_ro).view(-1, h_q, head_dim)

        q_ro = _apply_head_norm(
            q_ro, attn, "q_norm", "q_norm_weight", norm_eps, norm_add_unit_offset
        )
        if cos_all is not None and sin_all is not None:
            q_ro = apply_cos_sin_rope(q_ro, cos_all[readout_idx], sin_all[readout_idx])
        else:
            q_ro, _ = rope(q_ro, q_ro, position_ids[readout_idx])

        scale = self.sm_scale if self.sm_scale is not None else getattr(attn, "scaling", None)
        attn_out = self.attn(
            q_ro,
            k_buf,
            v_buf,
            ro_list,
            plan.cu_seqlens,
            bidirectional=bidirectional,
            sm_scale=scale,
            precomputed_vis_bounds=pre_bounds,
        ).reshape(-1, h_q * head_dim)

        if fused_gate is not None:
            attn_out = attn_out * torch.sigmoid(fused_gate)
        elif hasattr(attn, "gate_proj") and getattr(attn, "gate_proj", None) is not None:
            gate = attn.gate_proj(normed_ro)
            attn_out = attn_out * torch.sigmoid(gate)

        attn_out = attn.o_proj(attn_out.to(hidden_states.dtype))

        # ---- Residual + post-attn norm + MLP for Zone 2 only. ----
        h2 = hidden_states[readout_idx] + attn_out
        h3 = h2 + layer.mlp(layer.post_attention_layernorm(h2))
        output[readout_idx] = h3
        return output

    __call__ = forward_pruned
