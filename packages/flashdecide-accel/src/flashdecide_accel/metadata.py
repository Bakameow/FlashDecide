"""Shared forward-pass metadata contracts for vLLM structured decision acceleration.

FROZEN CONTRACT FILE: Shared across Track 5 (FusedOptionReadout),
Track 6 (LastLayerReadoutPruner & DecisionModelAdapter), and
Track 7 (SharedStateTreeAttention & DeterminismMode).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from flashdecide_protocol import DeterminismMode, ReadoutMode


class PruningZone(str, Enum):
    """Three-zone causal visibility classification for lossless last-layer pruning."""

    VISIBLE_OR_CACHEABLE_CONTEXT = "zone_1_visible_or_cacheable_context"
    READOUT_TARGET = "zone_2_readout_target"
    TRAILING_REDUNDANT = "zone_3_trailing_redundant"


@dataclass(frozen=True)
class TreeBranchLayout:
    """Physical vs logical token indexing for one packed Shared-State Tree request.

    Mathematical Invariant:
    For branch b with physical slice [phys_start, phys_end), logical RoPE positions
    MUST reset to [trunk_len, trunk_len + (phys_end - phys_start)) so branch outputs
    are strictly invariant to sibling branch count, length, and permutation order.
    """

    request_id: str
    trunk_phys_start: int
    trunk_len: int
    branch_phys_ranges: tuple[tuple[int, int], ...]
    branch_readout_phys_indices: tuple[int, ...]

    def logical_rope_positions(self) -> list[int]:
        """Compute exact logical RoPE position IDs for the packed physical sequence."""
        positions = list(range(self.trunk_len))
        for start, end in self.branch_phys_ranges:
            branch_len = end - start
            positions.extend(range(self.trunk_len, self.trunk_len + branch_len))
        return positions


@dataclass(frozen=True)
class DecisionRequestSpec:
    """Engine-level sidecar specification attached to a structured decision request."""

    request_id: str
    readout_mode: ReadoutMode
    option_token_ids: tuple[tuple[int, ...], ...]
    temperatures: tuple[float, ...]
    branch_lengths: tuple[int, ...]
    trunk_length: int
    determinism_mode: DeterminismMode = DeterminismMode.READOUT
    enable_last_layer_pruning: bool = True
    enable_fused_readout: bool = True
    enable_tree_packing: bool = True


@dataclass(frozen=True)
class DecisionForwardMetadata:
    """Batch-level forward metadata consumed by custom ops in the last layer & readout head.

    Tensor payloads (torch.Tensor) are attached dynamically at runtime by GPUModelRunner
    or standalone micro-benchmarks so importing this contract never requires CUDA on CPU nodes.
    """

    total_tokens: int
    num_readouts: int
    max_options: int
    readout_flat_indices: tuple[int, ...]
    kv_keep_flat_indices: tuple[int, ...]
    padded_option_token_ids: tuple[tuple[int, ...], ...]
    option_span_flat_ranges: tuple[tuple[tuple[int, int], ...], ...] | None = None
    temperatures: tuple[float, ...] = ()
    tree_layouts: tuple[TreeBranchLayout, ...] = ()
    determinism_mode: DeterminismMode = DeterminismMode.READOUT
    has_mixed_autoregressive_requests: bool = False
