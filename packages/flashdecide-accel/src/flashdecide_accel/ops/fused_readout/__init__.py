"""Track 5: FusedOptionReadout & FusedSpanPoolReadout (PyTorch Ref + Triton).

Re-exports are guarded so CPU-only CI nodes without ``torch`` can still
import the package namespace; the heavy modules raise a clear ImportError
lazily via PEP 562 when actually accessed.
"""

from __future__ import annotations

try:  # pragma: no cover - torch is a GPU-tier optional dependency
    from .op import FusedOptionReadoutOp
    from .reference import (
        full_vocab_readout_baseline,
        reference_fused_option_readout,
        reference_rmsnorm,
        reference_span_pool_readout,
    )
    from .span_readout import FusedSpanPoolReadoutOp, build_padded_span_tensors
    from .triton_kernel import (
        TRITON_AVAILABLE,
        triton_fused_option_readout,
        triton_is_available,
        triton_span_pool_readout,
    )

    TORCH_AVAILABLE = True
    _ERR = None
except ImportError as exc:  # pragma: no cover
    TORCH_AVAILABLE = False
    _ERR = exc

__all__ = [
    "FusedOptionReadoutOp",
    "FusedSpanPoolReadoutOp",
    "build_padded_span_tensors",
    "full_vocab_readout_baseline",
    "reference_fused_option_readout",
    "reference_rmsnorm",
    "reference_span_pool_readout",
    "triton_fused_option_readout",
    "triton_is_available",
    "triton_span_pool_readout",
    "TRITON_AVAILABLE",
    "TORCH_AVAILABLE",
]


def __getattr__(name: str):  # pragma: no cover - PEP 562 lazy errors
    if name in __all__ and not TORCH_AVAILABLE:
        raise ImportError(
            f"{name!r} requires torch which is unavailable on this node: {_ERR}"
        )
    raise AttributeError(name)
