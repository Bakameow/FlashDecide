"""Self-contained mock tree-serving model for Track 7 tests & benchmarks.

Same submodule protocol as the Track 6 mocks (consumed by the pruner and the
adapter), but the default ``forward`` uses memory-efficient SDPA so e2e
serving tests and benchmarks scale to realistic packed-tree sizes, and layers
accept an optional ``branch_spans`` carrying the packed tree layout
(branch-isolated attention: trunk rows attend the trunk; branch rows attend
``[trunk | own branch]``). ``forward_dense`` keeps the exact masked-softmax
oracle for tight-equivalence checks at small sizes.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from flashdecide_accel.ops.last_layer_prune.pruner import apply_rope_reference


class RMSNorm(nn.Module):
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


def _head_rmsnorm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    x32 = x.float()
    y = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (y * (1.0 + weight.float())).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, hidden: int, h_q: int, h_kv: int, head_dim: int, *, qk_norm: bool = True) -> None:
        super().__init__()
        self.h_q, self.h_kv, self.head_dim = h_q, h_kv, head_dim
        self.q_proj = nn.Linear(hidden, h_q * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, h_kv * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, h_kv * head_dim, bias=False)
        self.o_proj = nn.Linear(h_q * head_dim, hidden, bias=False)
        self.qk_norm = qk_norm
        if qk_norm:
            self.q_norm_weight = nn.Parameter(torch.randn(head_dim) * 0.05 + 1.0)
            self.k_norm_weight = nn.Parameter(torch.randn(head_dim) * 0.05 + 1.0)

    def project(self, normed: Tensor):
        q = self.q_proj(normed).view(-1, self.h_q, self.head_dim)
        k = self.k_proj(normed).view(-1, self.h_kv, self.head_dim)
        v = self.v_proj(normed).view(-1, self.h_kv, self.head_dim)
        if self.qk_norm:
            k = _head_rmsnorm(k, self.k_norm_weight)
            q = _head_rmsnorm(q, self.q_norm_weight)
        return q, k, v


class MLP(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def seq_groups_from_positions(position_ids: Tensor) -> dict[int, tuple[int, int]]:
    """Recover ragged [lo, hi) groups from restarted positions."""
    groups: dict[int, tuple[int, int]] = {}
    cur, prev = 0, -1
    for i, p in enumerate(position_ids.tolist()):
        if prev != -1 and p <= prev:
            cur += 1
        lo, _ = groups.get(cur, (i, i))
        groups[cur] = (lo, i + 1)
        prev = p
    return groups


class Layer(nn.Module):
    def __init__(self, hidden: int, h_q: int, h_kv: int, head_dim: int, inter: int, *, add_unit_offset: bool) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(hidden, add_unit_offset=add_unit_offset)
        self.post_attention_layernorm = RMSNorm(hidden, add_unit_offset=add_unit_offset)
        self.self_attn = Attention(hidden, h_q, h_kv, head_dim)
        self.mlp = MLP(hidden, inter)

    def _attention_blocks(self, n_tok: int, position_ids: Tensor, branch_spans):
        """Rows each query-group attends. With ``branch_spans`` (packed tree
        layout) branches attach to the trunk; otherwise restart-position
        ragged groups are independent sequences."""
        if branch_spans is not None:
            trunk_len = n_tok - sum(e - s for s, e in branch_spans)
            trunk = list(range(trunk_len))
            blocks = [trunk] + [trunk + list(range(s, e)) for s, e in branch_spans]
            own = [trunk] + [list(range(s, e)) for s, e in branch_spans]
            return blocks, own
        blocks = [list(range(lo, hi)) for lo, hi in seq_groups_from_positions(position_ids).values()]
        return blocks, blocks

    def _attn_out(self, h: Tensor, position_ids: Tensor, bidirectional: bool, dense: bool, branch_spans=None):
        attn = self.self_attn
        normed = self.input_layernorm(h)
        q, k, v = attn.project(normed)
        q, k = apply_rope_reference(q, k, position_ids.tolist())
        rep = attn.h_q // attn.h_kv
        k_rep = k.repeat_interleave(rep, dim=1) if rep > 1 else k
        v_rep = v.repeat_interleave(rep, dim=1) if rep > 1 else v
        n_tok = h.shape[0]
        blocks, own = self._attention_blocks(n_tok, position_ids, branch_spans)

        if dense:
            q32, k32, v32 = q.float(), k_rep.float(), v_rep.float()
            scores = torch.einsum("thd,shd->hts", q32, k32) / (attn.head_dim**0.5)
            allowed = torch.zeros(n_tok, n_tok, dtype=torch.bool, device=h.device)
            for rows, writers in zip(blocks, own):
                for i in writers:
                    allowed[i, rows] = True
            if not bidirectional:
                # Physical order preserves logical order inside every block
                # (trunk precedes its branches; positions ascend within each).
                allowed &= torch.tril(torch.ones(n_tok, n_tok, dtype=torch.bool, device=h.device))
            scores = scores.masked_fill(~allowed, float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            ctx = torch.einsum("hts,shd->thd", probs, v32).to(q.dtype)
        else:
            ctx = torch.empty_like(q)
            for rows, writers in zip(blocks, own):
                idx = torch.as_tensor(rows, dtype=torch.long, device=h.device)
                out = F.scaled_dot_product_attention(
                    q[idx].transpose(0, 1).float(),
                    k_rep[idx].transpose(0, 1).float(),
                    v_rep[idx].transpose(0, 1).float(),
                    is_causal=not bidirectional,
                    scale=attn.head_dim**-0.5,
                ).transpose(0, 1)
                # Writers are a subset of rows (branches attach to the trunk).
                pos_in_block = torch.as_tensor(
                    [rows.index(w) for w in writers], dtype=torch.long, device=h.device
                )
                widx = torch.as_tensor(writers, dtype=torch.long, device=h.device)
                ctx[widx] = out[pos_in_block].to(q.dtype)

        flat = ctx.reshape(n_tok, -1).to(h.dtype)
        return attn.o_proj(flat), normed

    def forward(self, h: Tensor, position_ids: Tensor, bidirectional: bool = False, branch_spans=None) -> Tensor:
        attn_out, _ = self._attn_out(h, position_ids, bidirectional, dense=False, branch_spans=branch_spans)
        h2 = h + attn_out
        return h2 + self.mlp(self.post_attention_layernorm(h2))

    def forward_dense(self, h: Tensor, position_ids: Tensor, bidirectional: bool = False, branch_spans=None) -> Tensor:
        attn_out, _ = self._attn_out(h, position_ids, bidirectional, dense=True, branch_spans=branch_spans)
        h2 = h + attn_out
        return h2 + self.mlp(self.post_attention_layernorm(h2))


class MockTreeModel(nn.Module):
    def __init__(
        self,
        vocab: int = 111,
        hidden: int = 64,
        num_layers: int = 4,
        h_q: int = 8,
        h_kv: int = 2,
        head_dim: int = 8,
        inter: int = 128,
        *,
        add_unit_offset: bool = True,
        attention_mode: str = "causal",
        first_full_attn_layer: int = 2,
        readout_rows: int = 255,
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList(
            [Layer(hidden, h_q, h_kv, head_dim, inter, add_unit_offset=add_unit_offset) for _ in range(num_layers)]
        )
        self.norm = RMSNorm(hidden, add_unit_offset=add_unit_offset)
        self.rms_norm_add_unit_offset = add_unit_offset
        self.attention_mode = attention_mode
        self.first_full_attn_layer = first_full_attn_layer
        self.readout_weight = torch.randn(readout_rows, hidden) / hidden**0.5
