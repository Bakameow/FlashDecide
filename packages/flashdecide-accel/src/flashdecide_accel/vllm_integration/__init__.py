"""Tracks 6 & 7: DecisionModelAdapter (adapter.py) and serving entrypoint (serving.py)."""

from __future__ import annotations

_AVAILABLE_EXPORTS: list[str] = []
_ERR: Exception | None = None

try:  # pragma: no cover - torch is a GPU-tier optional dependency
    import torch as _torch  # noqa: F401

    TORCH_AVAILABLE = True
except ImportError as exc:  # pragma: no cover
    TORCH_AVAILABLE = False
    _ERR = exc

if TORCH_AVAILABLE:
    try:
        from .adapter import DecisionModelAdapter

        _AVAILABLE_EXPORTS.append("DecisionModelAdapter")
    except ImportError as exc:  # pragma: no cover
        _ERR = exc
    try:
        from .serving import DecisionServingCoordinator

        _AVAILABLE_EXPORTS.append("DecisionServingCoordinator")
    except ImportError:  # pragma: no cover - Track 6 standalone branch before Track 7 merge
        pass

__all__ = ["DecisionModelAdapter", "DecisionServingCoordinator", "TORCH_AVAILABLE"]


def __getattr__(name: str):  # pragma: no cover - PEP 562 lazy errors
    if name in __all__ and not TORCH_AVAILABLE:
        raise ImportError(
            f"{name!r} requires torch which is unavailable on this node: {_ERR}"
        )
    raise AttributeError(name)
