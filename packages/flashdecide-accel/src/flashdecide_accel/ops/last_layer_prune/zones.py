"""Track 6: Three-zone causal-visibility classification for lossless last-layer pruning.

Zones (docs/AGENT_TASKS.md Track 6 / AGENTS.md redline 3):

- **Zone 1** — preceding causally visible context ``t <= r`` for some readout
  token ``r`` plus explicitly cacheable Prefix-Cache tokens: compute ONLY
  ``input_layernorm + KV_proj + RoPE(K)`` (with KV cache writes). ``Q_proj``,
  attention rows, ``O_proj``, post-attn norm and the SwiGLU MLP are 100%
  skipped.
- **Zone 2** — ``readout_flat_indices``: full last-layer compute
  ``[N_readout, D]`` (attention over the visible history + MLP).
- **Zone 3** — trailing tokens ``t > r_max`` needed by neither any readout
  nor any cache block: skip 100% of compute including ``KV_proj``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

from flashdecide_accel import PruningZone

__all__ = [
    "LastLayerZonePlan",
    "classify_last_layer_zones",
    "expand_cacheable_blocks",
    "estimate_last_layer_cost",
]


@dataclass(frozen=True)
class LastLayerZonePlan:
    """Flat-batch token classification plus per-zone index views.

    ``cu_seqlens`` uses the vLLM ragged convention: sequence ``i`` covers
    flat tokens ``[cu_seqlens[i], cu_seqlens[i + 1])``.
    """

    total_tokens: int
    cu_seqlens: Tuple[int, ...]
    zone_of_token: Tuple[PruningZone, ...]
    readout_flat_indices: Tuple[int, ...]

    @property
    def zone1_indices(self) -> Tuple[int, ...]:
        return tuple(i for i, z in enumerate(self.zone_of_token) if z is PruningZone.VISIBLE_OR_CACHEABLE_CONTEXT)

    @property
    def zone2_indices(self) -> Tuple[int, ...]:
        return tuple(i for i, z in enumerate(self.zone_of_token) if z is PruningZone.READOUT_TARGET)

    @property
    def zone3_indices(self) -> Tuple[int, ...]:
        return tuple(i for i, z in enumerate(self.zone_of_token) if z is PruningZone.TRAILING_REDUNDANT)

    @property
    def kv_compute_indices(self) -> Tuple[int, ...]:
        """Tokens whose K/V projections must still be computed (Zone 1 ∪ Zone 2)."""
        return tuple(
            i
            for i, z in enumerate(self.zone_of_token)
            if z is not PruningZone.TRAILING_REDUNDANT
        )

    def sequence_of(self, flat_index: int) -> int:
        """Ragged sequence id owning ``flat_index`` (binary search over cu_seqlens)."""
        lo, hi = 0, len(self.cu_seqlens) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.cu_seqlens[mid] <= flat_index:
                lo = mid
            else:
                hi = mid - 1
        return lo


def expand_cacheable_blocks(
    cu_seqlens: Sequence[int],
    *,
    cacheable_prefix_lengths: Sequence[int] | None = None,
    block_size: int = 16,
) -> Tuple[int, ...]:
    """Expand block-aligned cacheable prefixes into flat token indices.

    Args:
        cacheable_prefix_lengths: per-sequence number of leading tokens the
            scheduler wants in Prefix Cache (already block-aligned by the
            caller or rounded down to a multiple of ``block_size`` here).
    """
    if cacheable_prefix_lengths is None:
        return ()
    if len(cacheable_prefix_lengths) != len(cu_seqlens) - 1:
        raise ValueError(
            f"cacheable_prefix_lengths ({len(cacheable_prefix_lengths)}) must match "
            f"sequence count ({len(cu_seqlens) - 1})."
        )
    keep: list[int] = []
    for s, prefix_len in enumerate(cacheable_prefix_lengths):
        seq_len = cu_seqlens[s + 1] - cu_seqlens[s]
        aligned = min(int(prefix_len), seq_len) // block_size * block_size
        keep.extend(range(cu_seqlens[s], cu_seqlens[s] + aligned))
    return tuple(keep)


def classify_last_layer_zones(
    *,
    total_tokens: int,
    cu_seqlens: Sequence[int],
    readout_flat_indices: Sequence[int] = (),
    kv_keep_flat_indices: Sequence[int] = (),
    bidirectional_readout: bool = False,
) -> LastLayerZonePlan:
    """Partition flat batch tokens into the three pruning zones.

    Args:
        total_tokens: total token count of the ragged batch.
        cu_seqlens: ragged cumulative sequence lengths (len = n_seqs + 1,
            starts at 0, ends at ``total_tokens``).
        readout_flat_indices: Zone-2 readout positions (e.g. the final token
            of each decision sequence; in mixed batches the current decode
            token of every autoregressive request).
        kv_keep_flat_indices: additional flat tokens whose KV must be
            computed & written for Prefix Cache (e.g. from
            :func:`expand_cacheable_blocks`).
        bidirectional_readout: set ``True`` for the ``d3``
            ``"noncausal_full_attention"`` mode where readouts attend the
            whole sequence: every non-readout token of a sequence containing
            a readout becomes Zone 1 (KV-only), keeping the prune lossless.

    Raises:
        ValueError: on inconsistent ragged geometry or out-of-range indices.
    """
    if not cu_seqlens or cu_seqlens[0] != 0 or cu_seqlens[-1] != total_tokens:
        raise ValueError(
            f"cu_seqlens must start at 0 and end at total_tokens={total_tokens}, got {list(cu_seqlens)!r}."
        )
    for a, b in zip(cu_seqlens, cu_seqlens[1:]):
        if b < a:
            raise ValueError(f"cu_seqlens must be non-decreasing, got {list(cu_seqlens)!r}.")

    n_seqs = len(cu_seqlens) - 1
    seq_of = [0] * total_tokens
    for s in range(n_seqs):
        for t in range(cu_seqlens[s], cu_seqlens[s + 1]):
            seq_of[t] = s

    r_max_per_seq = [-1] * n_seqs
    for r in readout_flat_indices:
        r = int(r)
        if not (0 <= r < total_tokens):
            raise ValueError(f"readout flat index {r} out of range [0, {total_tokens}).")
        s = seq_of[r]
        r_max_per_seq[s] = max(r_max_per_seq[s], r)

    kv_keep = frozenset(int(i) for i in kv_keep_flat_indices)
    for i in kv_keep:
        if not (0 <= i < total_tokens):
            raise ValueError(f"kv_keep flat index {i} out of range [0, {total_tokens}).")

    readout_set = {int(x) for x in readout_flat_indices}
    zones: list[PruningZone] = []
    for t in range(total_tokens):
        s = seq_of[t]
        if t in readout_set:
            zones.append(PruningZone.READOUT_TARGET)
            continue
        has_readout = r_max_per_seq[s] >= 0
        if bidirectional_readout:
            # Readouts attend the whole sequence: keep every token's KV.
            needed = has_readout
        else:
            needed = has_readout and t <= r_max_per_seq[s]
        if needed or t in kv_keep:
            zones.append(PruningZone.VISIBLE_OR_CACHEABLE_CONTEXT)
        else:
            zones.append(PruningZone.TRAILING_REDUNDANT)

    return LastLayerZonePlan(
        total_tokens=total_tokens,
        cu_seqlens=tuple(int(x) for x in cu_seqlens),
        zone_of_token=tuple(zones),
        readout_flat_indices=tuple(int(x) for x in readout_flat_indices),
    )


def estimate_last_layer_cost(plan: LastLayerZonePlan, hidden: int) -> dict[str, float]:
    """Relative last-layer compute weights per token class (for benchmarks).

    Returns fraction of full-batch FLOPs consumed by the pruned execution:
    Zone-1 tokens cost only the KV projections, Zone-2 tokens the full layer,
    Zone-3 tokens nothing. Uses the standard transformer projection widths
    (4*H for attention in+out, 3*intermediate for SwiGLU) — the exact ratio
    is model dependent; this is the canonical reporting formula.
    """
    full_tokens = plan.total_tokens
    z1 = len(plan.zone1_indices)
    z2 = len(plan.zone2_indices)
    # KV_proj ≈ 2H of the ~10H total per token (attn 4H + SwiGLU 6H with 2.67x inter).
    per_full = 10.0
    per_kv_only = 2.0
    full_cost = full_tokens * per_full
    pruned_cost = z1 * per_kv_only + z2 * per_full
    return {
        "zone1_tokens": float(z1),
        "zone2_tokens": float(z2),
        "zone3_tokens": float(plan.total_tokens - z1 - z2),
        "full_relative_flops": full_cost / max(per_full, 1e-9),
        "pruned_relative_flops": pruned_cost / max(per_full, 1e-9),
        "estimated_speedup": (full_cost / pruned_cost) if pruned_cost > 0 else float("inf"),
        "hidden_size": float(hidden),
    }
