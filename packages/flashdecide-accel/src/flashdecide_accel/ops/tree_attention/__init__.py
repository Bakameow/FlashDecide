"""Track 7: SharedTrunkBlockDiagonalAttention, logical RoPE reset, and DeterminismMode."""

from __future__ import annotations

try:  # pragma: no cover - torch is a GPU-tier optional dependency
    from .determinism import (
        DETERMINISM_KV_TILE,
        deterministic_readout_softmax,
        deterministic_scope,
        deterministic_tiled_attention,
    )
    from .packing import (
        PackedTreeBatch,
        build_branch_kv_tile_table,
        pack_decision_tree_request,
        resolve_shared_trunk_max_layer,
    )
    from .triton_tree_attn import (
        TRITON_AVAILABLE,
        DeviceTreeLayout,
        SharedTrunkBlockDiagonalAttention,
        prepare_device_tree_layout,
        reference_shared_trunk_block_diagonal_attention,
    )

    TORCH_AVAILABLE = True
    _ERR = None
except ImportError as exc:  # pragma: no cover
    TORCH_AVAILABLE = False
    _ERR = exc

__all__ = [
    "DETERMINISM_KV_TILE",
    "DeviceTreeLayout",
    "PackedTreeBatch",
    "SharedTrunkBlockDiagonalAttention",
    "TRITON_AVAILABLE",
    "build_branch_kv_tile_table",
    "deterministic_readout_softmax",
    "deterministic_scope",
    "deterministic_tiled_attention",
    "pack_decision_tree_request",
    "prepare_device_tree_layout",
    "reference_shared_trunk_block_diagonal_attention",
    "resolve_shared_trunk_max_layer",
    "TORCH_AVAILABLE",
]


def __getattr__(name: str):  # pragma: no cover - PEP 562 lazy errors
    if name in __all__ and not TORCH_AVAILABLE:
        raise ImportError(
            f"{name!r} requires torch which is unavailable on this node: {_ERR}"
        )
    raise AttributeError(name)
