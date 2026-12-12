"""Tracks 6 & 7: DecisionModelAdapter (adapter.py) and serving entrypoint (serving.py)."""

from __future__ import annotations

try:  # pragma: no cover - torch is a GPU-tier optional dependency
    from .adapter import DecisionModelAdapter
    from .serving import DecisionServingCoordinator

    TORCH_AVAILABLE = True
    _ERR = None
except ImportError as exc:  # pragma: no cover
    TORCH_AVAILABLE = False
    _ERR = exc

__all__ = ["DecisionModelAdapter", "DecisionServingCoordinator", "TORCH_AVAILABLE"]


def __getattr__(name: str):  # pragma: no cover - PEP 562 lazy errors
    if name in __all__ and not TORCH_AVAILABLE:
        raise ImportError(
            f"{name!r} requires torch which is unavailable on this node: {_ERR}"
        )
    raise AttributeError(name)
