"""Track 6: lossless last-layer readout pruner.

Executes a duck-typed decoder layer's forward pass under a
:class:`~flashdecide_accel.ops.last_layer_prune.zones.LastLayerZonePlan`:

- **Zone 1** (visible/cacheable context): ``input_layernorm -> k_norm ->
  K_proj -> RoPE(K)`` and ``V_proj`` only (+ KV cache writes). ``Q_proj``,
  attention rows, ``O_proj``, post-attn norm and the SwiGLU MLP are skipped.
- **Zone 2** (readout tokens): full last-layer compute via
  :class:`SparseQueryGatherAttention` (single-query ``1 x L`` attention over
  the visible history) + optional sigmoid gate + ``O_proj`` + residual +
  post-attn norm + MLP.
- **Zone 3** (trailing redundant): 100% skipped (including ``KV_proj``).

Rows outside Zone 2 are passed through unchanged — downstream consumers only
read Zone-2 rows (the fused readout) and the KV cache.

Mathematical guarantee (AGENTS.md redline 3): the Zone-2 output equals the
unpruned full-sequence forward bit-for-bit on deterministic hardware because
(a) K/V for every causally visible / cacheable token are computed from the
identical normalized inputs, (b) the readout attention covers exactly the
same visible range, and (c) residual/MLP math is unchanged.
"""

from __future__ import annotations

from typing import Callable, Sequence, Tuple

import torch
from torch import Tensor

from .sparse_query_attn import SparseQueryGatherAttention
from .zones import LastLayerZonePlan, PruningZone

__all__ = [
    "LastLayerReadoutPruner",
    "FlatKVCache",
    "apply_rope_reference",
]


def _rmsnorm(x: Tensor, weight: Tensor, eps: float, add_unit_offset: bool) -> Tensor:
    x32 = x.float()
    y = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + eps)
    w = weight.float()
    if add_unit_offset:
        w = 1.0 + w
    return (y * w).to(x.dtype)


def apply_rope_reference(
    q: Tensor,
    k: Tensor,
    positions: Sequence[int] | Tensor,
    *,
    rotary_dim: int | None = None,
    base: float = 10000.0,
) -> Tuple[Tensor, Tensor]:
    """Standard RoPE with the HF ``rotate_half`` pairing convention.

    Applies rotation to the first ``rotary_dim`` (default: all) head dims;
    ``positions`` are logical (post tree-restart) positions per token. Inject
    ``rope_fn`` for partial-RoPE variants like the ``d3`` ``full_attention``
    layers (``rotary_dim=64`` of ``head_dim=256``).
    """
    n_tok, h, d = q.shape
    r_dim = rotary_dim if rotary_dim is not None else d
    if r_dim % 2:
        raise ValueError(f"rotary_dim must be even, got {r_dim}.")
    inv_freq_half = 1.0 / (base ** (torch.arange(0, r_dim, 2, dtype=torch.float32) / r_dim))
    pos = torch.as_tensor(list(positions), dtype=torch.float32, device=q.device)
    angles = pos[:, None] * inv_freq_half.to(q.device)[None, :]  # [N, r/2]
    cos, sin = angles.cos(), angles.sin()

    def _rotate(x: Tensor) -> Tensor:
        x32 = x.float()
        x_rot, x_pass = x32[..., :r_dim], x32[..., r_dim:]
        x1, x2 = x_rot[..., : r_dim // 2], x_rot[..., r_dim // 2 :]
        cos_b = cos[:, None, :]  # [N, H, r/2]
        sin_b = sin[:, None, :]
        rotated = torch.cat([x1 * cos_b - x2 * sin_b, x2 * cos_b + x1 * sin_b], dim=-1)
        return torch.cat([rotated, x_pass], dim=-1).to(x.dtype)

    return _rotate(q), _rotate(k)


class FlatKVCache:
    """Simple full-width flat KV sidecar used by tests & micro-benchmarks.

    Real deployments substitute the vLLM GPU KV cache writer (same
    ``write(flat_indices, k, v)`` protocol).
    """

    def __init__(self, total_tokens: int, num_kv_heads: int, head_dim: int) -> None:
        self.k_cache = torch.zeros(total_tokens, num_kv_heads, head_dim)
        self.v_cache = torch.zeros(total_tokens, num_kv_heads, head_dim)
        self.written_indices: tuple[int, ...] = ()

    def write(self, flat_indices: Sequence[int], k: Tensor, v: Tensor) -> None:
        idx = torch.as_tensor(list(flat_indices), dtype=torch.long, device=k.device)
        self.k_cache[idx] = k.to(self.k_cache.device).to(self.k_cache.dtype)
        self.v_cache[idx] = v.to(self.v_cache.device).to(self.v_cache.dtype)
        self.written_indices = tuple(int(i) for i in flat_indices)

    def to(self, device) -> "FlatKVCache":
        self.k_cache = self.k_cache.to(device)
        self.v_cache = self.v_cache.to(device)
        return self


class LastLayerReadoutPruner:
    """Zone-aware pruned forward for the final decoder layer.

    Layer duck-type protocol (both mock mini-transformers and HF-style
    ``Qwen2``/``Qwen3``/``Qwen3_5``/``Llama`` decoder layers satisfy it):

    - ``layer.input_layernorm(x)`` / ``layer.post_attention_layernorm(x)``
    - ``layer.self_attn.q_proj|k_proj|v_proj|o_proj`` — Linear-like callables
    - optional ``layer.self_attn.q_norm_weight`` / ``k_norm_weight`` — per-head
      RMSNorm weights (``d3`` head-level q/k norm)
    - optional ``layer.self_attn.gate_proj`` — ``d3`` sigmoid output gate
    - ``layer.mlp(x)`` — SwiGLU (or any) feed-forward callable
    """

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
        bidirectional: bool = False,
        kv_cache=None,
        rope_fn: Callable[[Tensor, Tensor, Sequence[int]], Tuple[Tensor, Tensor]] | None = None,
        norm_eps: float = 1e-6,
        norm_add_unit_offset: bool = False,
        rope_rotary_dim: int | None = None,
    ) -> Tensor:
        """Run the pruned last-layer forward and return ``[T, D]`` outputs."""
        attn = layer.self_attn
        total, dim = hidden_states.shape
        device = hidden_states.device
        q_rows = attn.q_proj.weight.shape[0]
        head_dim = getattr(attn, "head_dim", None)
        if head_dim is None:
            for attr in ("num_attention_heads", "num_heads", "n_heads", "H_q"):
                n_h = getattr(attn, attr, None)
                if n_h:
                    head_dim = q_rows // n_h
                    break
        if not head_dim or q_rows % head_dim or attn.k_proj.weight.shape[0] % head_dim:
            raise ValueError(
                "Cannot infer (H_q, H_kv, head_dim) from self_attn; expose a "
                "`head_dim` (or `num_attention_heads`) attribute."
            )
        h_q = q_rows // head_dim
        h_kv = attn.k_proj.weight.shape[0] // head_dim

        if position_ids is None:
            position_ids = torch.tensor(
                [t - plan.cu_seqlens[plan.sequence_of(t)] for t in range(total)],
                dtype=torch.long,
            )
        pos = position_ids.to(device=device, dtype=torch.long)

        kv_idx = torch.as_tensor(plan.kv_compute_indices, dtype=torch.long, device=device)
        readout_idx = torch.as_tensor(sorted(plan.readout_flat_indices), dtype=torch.long, device=device)
        have_kv = kv_idx.numel() > 0
        have_readout = readout_idx.numel() > 0

        rope = rope_fn if rope_fn is not None else (lambda q, k, p: apply_rope_reference(q, k, p, rotary_dim=rope_rotary_dim))

        output = hidden_states.clone()

        # ---- Zone 1 + Zone 2 KV path: input_layernorm -> k_norm -> K/V -> RoPE(K). ----
        k_buf = torch.zeros(total, h_kv, head_dim, dtype=hidden_states.dtype, device=device)
        v_buf = torch.zeros(total, h_kv, head_dim, dtype=hidden_states.dtype, device=device)
        if have_kv:
            normed_kv = layer.input_layernorm(hidden_states[kv_idx])
            k_kv = attn.k_proj(normed_kv).view(-1, h_kv, head_dim)
            v_kv = attn.v_proj(normed_kv).view(-1, h_kv, head_dim)
            if hasattr(attn, "k_norm_weight") and getattr(attn, "k_norm_weight", None) is not None:
                k_kv = _rmsnorm(k_kv, attn.k_norm_weight.to(device), norm_eps, norm_add_unit_offset)
            k_pos = pos[kv_idx].tolist()
            k_rope, _ = rope(k_kv, k_kv, k_pos)
            k_buf[kv_idx] = k_rope
            v_buf[kv_idx] = v_kv
            if kv_cache is not None:
                kv_cache.write(plan.kv_compute_indices, k_rope, v_kv)

        if not have_readout:
            return output

        # ---- Zone 2 full compute: Q -> q_norm -> RoPE -> sparse 1xL attention. ----
        normed_ro = layer.input_layernorm(hidden_states[readout_idx])
        q_ro = attn.q_proj(normed_ro).view(-1, h_q, head_dim)
        if hasattr(attn, "q_norm_weight") and getattr(attn, "q_norm_weight", None) is not None:
            q_ro = _rmsnorm(q_ro, attn.q_norm_weight.to(device), norm_eps, norm_add_unit_offset)
        q_ro, _ = rope(q_ro, q_ro, pos[readout_idx].tolist())

        attn_out = self.attn(
            q_ro, k_buf, v_buf, [int(i) for i in readout_idx], plan.cu_seqlens,
            bidirectional=bidirectional, sm_scale=self.sm_scale,
        ).reshape(-1, h_q * head_dim)

        if hasattr(attn, "gate_proj") and getattr(attn, "gate_proj", None) is not None:
            gate = attn.gate_proj(normed_ro)
            attn_out = attn_out * torch.sigmoid(gate)

        attn_out = attn.o_proj(attn_out.to(hidden_states.dtype))

        # ---- Residual + post-attn norm + MLP for Zone 2 only. ----
        h2 = hidden_states[readout_idx] + attn_out
        h3 = h2 + layer.mlp(layer.post_attention_layernorm(h2))
        output[readout_idx] = h3
        return output

    __call__ = forward_pruned
