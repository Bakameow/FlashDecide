"""Track 7: Shared-State tree packing (``[Trunk | Branch_1 | ... | Branch_M]``).

Packs one ``SharedState (L_s)`` + ``M`` branches ``(L_1, ..., L_M)`` into the
ragged/tree physical layout and resolves the lossless trunk-sharing depth:

- ``attention_mode == "causal"``: every layer is causal, so trunk hidden
  states are branch-independent at ALL layers — share up to
  ``shared_trunk_max_layer = num_layers`` (fork both KV cache and recurrent
  state at ``L_s`` in a real vLLM deployment);
- ``attention_mode == "noncausal_full_attention"`` (``d3`` default): only the
  initial contiguous causal prefix before the first bidirectional
  ``full_attention`` layer is bit-identically reusable —
  ``shared_trunk_max_layer = first_full_attn_layer`` (default 3 per
  docs/D3_VLLM_BASELINE.md §2.3).

Branch tokens reset their logical RoPE positions to
``[trunk_len, trunk_len + branch_len)`` (``TreeBranchLayout.logical_rope_positions``)
so predictions are strictly invariant to sibling branch order, length, or
presence, and branch KV slots are transient (never registered into the global
Prefix Cache).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

from flashdecide_accel import TreeBranchLayout

__all__ = [
    "PackedTreeBatch",
    "pack_decision_tree_request",
    "build_branch_kv_tile_table",
    "resolve_shared_trunk_max_layer",
]


def resolve_shared_trunk_max_layer(
    *,
    num_layers: int,
    attention_mode: str = "causal",
    first_full_attn_layer: int = 3,
    shared_trunk_max_layer: int | None = None,
) -> int:
    """Resolve the lossless trunk-sharing depth (clamped to ``[0, num_layers]``)."""
    if num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}.")
    if attention_mode not in ("causal", "noncausal_full_attention"):
        raise ValueError(
            f"attention_mode must be 'causal' or 'noncausal_full_attention', got {attention_mode!r}."
        )
    if shared_trunk_max_layer is None:
        shared_trunk_max_layer = (
            num_layers if attention_mode == "causal" else int(first_full_attn_layer)
        )
    return max(0, min(int(shared_trunk_max_layer), num_layers))


@dataclass(frozen=True)
class PackedTreeBatch:
    """Physical packing of one shared-state tree request."""

    request_id: str
    flat_token_ids: Tuple[int, ...]
    layout: TreeBranchLayout
    shared_trunk_max_layer: int
    attention_mode: str

    @property
    def total_tokens(self) -> int:
        return len(self.flat_token_ids)

    @property
    def num_branches(self) -> int:
        return len(self.layout.branch_phys_ranges)

    def branch_of_row(self) -> list[int]:
        """``-1`` for trunk rows, else the branch index owning the row."""
        owner = [-1] * self.total_tokens
        for b, (start, end) in enumerate(self.layout.branch_phys_ranges):
            for t in range(start, end):
                owner[t] = b
        return owner

    def branch_readout_positions(self) -> list[list[int]]:
        """Logical positions visible to each branch's readout (for tests/debug)."""
        positions = self.layout.logical_rope_positions()
        out: list[list[int]] = []
        for start, end in self.layout.branch_phys_ranges:
            out.append(positions[start:end])
        return out


def pack_decision_tree_request(
    *,
    request_id: str,
    trunk_token_ids: Sequence[int],
    branch_token_ids: Sequence[Sequence[int]],
    num_layers: int,
    attention_mode: str = "causal",
    first_full_attn_layer: int = 3,
    shared_trunk_max_layer: int | None = None,
) -> PackedTreeBatch:
    """Pack ``[Trunk | Branch_1 | ... | Branch_M]`` and build the layout.

    Args:
        trunk_token_ids: shared-state token ids (length ``L_s >= 1``).
        branch_token_ids: per-branch suffix token ids (each ``L_b >= 1``);
          readout is the final token of each branch (``pooling="last"``).
    """
    trunk = [int(t) for t in trunk_token_ids]
    branches = [[int(t) for t in br] for br in branch_token_ids]
    if not trunk:
        raise ValueError("trunk_token_ids must be non-empty.")
    if not branches or any(len(br) == 0 for br in branches):
        raise ValueError("Every branch must carry at least one token.")

    flat = list(trunk)
    ranges: list[Tuple[int, int]] = []
    readouts: list[int] = []
    cursor = len(trunk)
    for br in branches:
        flat.extend(br)
        ranges.append((cursor, cursor + len(br)))
        readouts.append(cursor + len(br) - 1)
        cursor += len(br)

    layout = TreeBranchLayout(
        request_id=request_id,
        trunk_phys_start=0,
        trunk_len=len(trunk),
        branch_phys_ranges=tuple(ranges),
        branch_readout_phys_indices=tuple(readouts),
    )
    return PackedTreeBatch(
        request_id=request_id,
        flat_token_ids=tuple(flat),
        layout=layout,
        shared_trunk_max_layer=resolve_shared_trunk_max_layer(
            num_layers=num_layers,
            attention_mode=attention_mode,
            first_full_attn_layer=first_full_attn_layer,
            shared_trunk_max_layer=shared_trunk_max_layer,
        ),
        attention_mode=attention_mode,
    )


def build_branch_kv_tile_table(
    layout: TreeBranchLayout,
    *,
    tile_size: int = 64,
) -> Tuple[Tuple[int, ...], ...]:
    """KV tile ids each branch attends (trunk tiles + own branch tiles).

    Inter-branch off-diagonal tiles are structurally absent — block-sparse
    kernels consume this table to skip them entirely.
    """
    if tile_size <= 0:
        raise ValueError(f"tile_size must be positive, got {tile_size}.")
    total = layout.branch_phys_ranges[-1][1] if layout.branch_phys_ranges else layout.trunk_len
    n_tiles = (total + tile_size - 1) // tile_size
    trunk_tiles = tuple(t for t in range(n_tiles) if t * tile_size < layout.trunk_len)
    trunk_set = set(trunk_tiles)
    table: list[Tuple[int, ...]] = []
    for start, end in layout.branch_phys_ranges:
        own = tuple(
            t
            for t in range(n_tiles)
            if t not in trunk_set
            and not (end <= t * tile_size or (t + 1) * tile_size <= start)
        )
        table.append(trunk_tiles + own)  # boundary tile already counted in trunk
    return tuple(table)
