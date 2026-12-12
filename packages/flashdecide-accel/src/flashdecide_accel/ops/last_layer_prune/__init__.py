"""Track 6: 3-zone lossless LastLayerReadoutPruner & SparseQueryGatherAttention."""

from __future__ import annotations

try:  # pragma: no cover - torch is a GPU-tier optional dependency
    from .pruner import (
        DeviceZonePlan,
        FlatKVCache,
        LastLayerReadoutPruner,
        apply_cos_sin_rope,
        apply_rope_reference,
    )
    from .sparse_query_attn import (
        SparseQueryGatherAttention,
        prepare_sparse_query_bounds,
        reference_sparse_query_attention,
    )
    from .zones import (
        LastLayerZonePlan,
        classify_last_layer_zones,
        estimate_last_layer_cost,
        expand_cacheable_blocks,
    )

    TORCH_AVAILABLE = True
    _ERR = None
except ImportError as exc:  # pragma: no cover
    TORCH_AVAILABLE = False
    _ERR = exc

__all__ = [
    "DeviceZonePlan",
    "FlatKVCache",
    "LastLayerReadoutPruner",
    "LastLayerZonePlan",
    "SparseQueryGatherAttention",
    "apply_cos_sin_rope",
    "apply_rope_reference",
    "classify_last_layer_zones",
    "prepare_sparse_query_bounds",
    "reference_sparse_query_attention",
    "estimate_last_layer_cost",
    "expand_cacheable_blocks",
    "TORCH_AVAILABLE",
]


def __getattr__(name: str):  # pragma: no cover - PEP 562 lazy errors
    if name in __all__ and not TORCH_AVAILABLE:
        raise ImportError(
            f"{name!r} requires torch which is unavailable on this node: {_ERR}"
        )
    raise AttributeError(name)
