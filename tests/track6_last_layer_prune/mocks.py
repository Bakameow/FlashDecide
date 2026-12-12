"""Shared duck-typed mini-transformer mocks for Track 6 tests.

Implements the exact layer protocol consumed by
``LastLayerReadoutPruner`` / ``DecisionModelAdapter`` (submodule layout +
``forward(h, position_ids=..., bidirectional=...)``) plus a
``forward_with_states`` oracle exposing intermediate RoPE'ed K/V for
bit-for-bit cache assertions.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from flashdecide_accel.ops.last_layer_prune.pruner import apply_rope_reference


class MockRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, add_unit_offset: bool = False) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim) * 0.02 + 1.0)
        self.eps = eps
        self.add_unit_offset = add_unit_offset

    def forward(self, x: Tensor) -> Tensor:
        x32 = x.float()
        y = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        w = self.weight.float()
        if self.add_unit_offset:
            w = 1.0 + w
        return (y * w).to(x.dtype)


class MockAttention(nn.Module):
    def __init__(
        self,
        hidden: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        gated: bool = False,
        qk_norm: bool = False,
    ) -> None:
        super().__init__()
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(hidden, num_q_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_q_heads * head_dim, hidden, bias=False)
        self.gated = gated
        if gated:
            self.gate_proj = nn.Linear(hidden, num_q_heads * head_dim, bias=False)
        self.qk_norm = qk_norm
        if qk_norm:
            self.q_norm_weight = nn.Parameter(torch.randn(head_dim) * 0.05 + 1.0)
            self.k_norm_weight = nn.Parameter(torch.randn(head_dim) * 0.05 + 1.0)

    def project_kv_q(self, normed: Tensor):
        q = self.q_proj(normed).view(-1, self.num_q_heads, self.head_dim)
        k = self.k_proj(normed).view(-1, self.num_kv_heads, self.head_dim)
        v = self.v_proj(normed).view(-1, self.num_kv_heads, self.head_dim)
        if self.qk_norm:
            k = _head_rmsnorm(k, self.k_norm_weight)
            q = _head_rmsnorm(q, self.q_norm_weight)
        return q, k, v


def _head_rmsnorm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    x32 = x.float()
    y = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (y * (1.0 + weight.float())).to(x.dtype)


class MockMLP(nn.Module):
    """SwiGLU feed-forward."""

    def __init__(self, hidden: int, intermediate: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class MockDecoderLayer(nn.Module):
    def __init__(
        self,
        hidden: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int | None = None,
        *,
        intermediate: int | None = None,
        add_unit_offset: bool = False,
        gated: bool = False,
        qk_norm: bool = False,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        head_dim = head_dim if head_dim is not None else hidden // num_q_heads
        intermediate = intermediate if intermediate is not None else 4 * hidden
        self.input_layernorm = MockRMSNorm(hidden, eps, add_unit_offset)
        self.post_attention_layernorm = MockRMSNorm(hidden, eps, add_unit_offset)
        self.self_attn = MockAttention(
            hidden, num_q_heads, num_kv_heads, head_dim, gated=gated, qk_norm=qk_norm
        )
        self.mlp = MockMLP(hidden, intermediate)

    def forward(self, h: Tensor, position_ids: Tensor, bidirectional: bool = False) -> Tensor:
        h_out, _, _ = self.forward_with_states(h, position_ids, bidirectional)
        return h_out

    def forward_sdpa(self, h: Tensor, position_ids: Tensor, bidirectional: bool = False) -> Tensor:
        """Same math as ``forward_with_states`` but attention via SDPA per
        sequence (memory-efficient; the realistic serving baseline)."""
        import torch.nn.functional as F

        attn = self.self_attn
        normed = self.input_layernorm(h)
        q, k, v = attn.project_kv_q(normed)
        q, k = apply_rope_reference(q, k, position_ids.tolist())
        rep = attn.num_q_heads // attn.num_kv_heads
        k_rep = k.repeat_interleave(rep, dim=1) if rep > 1 else k
        v_rep = v.repeat_interleave(rep, dim=1) if rep > 1 else v

        n_tok = position_ids.shape[0]
        seq_of = _seq_of_from_positions(position_ids, n_tok)
        bounds: dict[int, tuple[int, int]] = {}
        for i, s in enumerate(seq_of):
            lo, _ = bounds.get(s, (i, i))
            bounds[s] = (lo, i + 1)
        ctx = torch.empty_like(q)
        for s, (lo, hi) in bounds.items():
            qs = q[lo:hi].transpose(0, 1)
            ks = k_rep[lo:hi].transpose(0, 1)
            vs = v_rep[lo:hi].transpose(0, 1)
            out = F.scaled_dot_product_attention(
                qs.float(), ks.float(), vs.float(),
                is_causal=not bidirectional,
                scale=attn.head_dim**-0.5,
            )
            ctx[lo:hi] = out.transpose(0, 1).to(q.dtype)

        flat = ctx.reshape(n_tok, -1).to(h.dtype)
        if attn.gated:
            flat = flat * torch.sigmoid(attn.gate_proj(normed))
        attn_out = attn.o_proj(flat)
        h2 = h + attn_out
        return h2 + self.mlp(self.post_attention_layernorm(h2))

    def forward_with_states(self, h: Tensor, position_ids: Tensor, bidirectional: bool):
        attn = self.self_attn
        total = h.shape[0]
        normed = self.input_layernorm(h)
        q, k, v = attn.project_kv_q(normed)
        q, k = apply_rope_reference(q, k, position_ids.tolist())
        k_rope, v_states = k, v

        rep = attn.num_q_heads // attn.num_kv_heads
        k_rep = k.repeat_interleave(rep, dim=1) if rep > 1 else k
        v_rep = v.repeat_interleave(rep, dim=1) if rep > 1 else v
        q32, k32, v32 = q.float(), k_rep.float(), v_rep.float()
        scores = torch.einsum("thd,shd->hts", q32, k32) / (attn.head_dim**0.5)

        n_tok = position_ids.shape[0]
        seq_of = _seq_of_from_positions(position_ids, n_tok)
        allowed = torch.zeros(n_tok, n_tok, dtype=torch.bool, device=h.device)
        for i in range(n_tok):
            for j in range(n_tok):
                if seq_of[i] == seq_of[j] and (bidirectional or j <= i):
                    allowed[i, j] = True
        scores = scores.masked_fill(~allowed, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        ctx = torch.einsum("hts,shd->thd", probs, v32)

        flat = ctx.reshape(total, -1).to(h.dtype)
        if attn.gated:
            flat = flat * torch.sigmoid(attn.gate_proj(normed))
        attn_out = attn.o_proj(flat)
        h2 = h + attn_out
        return h2 + self.mlp(self.post_attention_layernorm(h2)), k_rope, v_states


def _seq_of_from_positions(position_ids: Tensor, n_tok: int) -> list[int]:
    """Recover ragged sequence groups: positions restart at 0 per sequence."""
    seq_of: list[int] = []
    cur = 0
    prev = -1
    for p in position_ids.tolist():
        if prev != -1 and p <= prev:
            cur += 1
        seq_of.append(cur)
        prev = p
    return seq_of


class MockModel(nn.Module):
    """Duck-typed backbone consumed by ``DecisionModelAdapter``."""

    def __init__(
        self,
        vocab: int,
        hidden: int,
        num_layers: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int | None = None,
        *,
        intermediate: int | None = None,
        add_unit_offset: bool = False,
        gated: bool = False,
        qk_norm: bool = False,
        attention_mode: str = "causal",
        first_full_attn_layer: int = 1,
        readout_rows: int = 255,
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList(
            [
                MockDecoderLayer(
                    hidden,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    intermediate=intermediate,
                    add_unit_offset=add_unit_offset,
                    gated=gated,
                    qk_norm=qk_norm,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = MockRMSNorm(hidden, add_unit_offset=add_unit_offset)
        self.rms_norm_add_unit_offset = add_unit_offset
        self.attention_mode = attention_mode
        self.first_full_attn_layer = first_full_attn_layer
        weight = torch.randn(readout_rows, hidden) / hidden**0.5
        self.readout_weight = weight

    def full_forward(self, input_ids: Tensor, position_ids: Tensor, bidirectional_from: int):
        h = self.embed_tokens(input_ids)
        for idx, layer in enumerate(self.layers):
            h = layer(h, position_ids, bidirectional=idx >= bidirectional_from)
        return h
