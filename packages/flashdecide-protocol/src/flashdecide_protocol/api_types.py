"""Wire contracts for single-state & shared-state multi-branch structured decisions.

FROZEN CONTRACT FILE: Shared between flashdecide-evo and flashdecide-accel.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping

from .schema import ReadoutMode, TypedOptionSchema


class DeterminismMode(str, Enum):
    """Batch-size invariance enforcement levels."""

    OFF = "off"
    READOUT = "readout"
    FULL = "full"


class LayoutOrder(str, Enum):
    """Prompt ordering between shared input content and option schema."""

    STATE_FIRST = "state_first"
    SCHEMA_FIRST = "schema_first"


@dataclass(frozen=True)
class LabeledSample:
    """Domain-agnostic labeled sample used across pool, validation, and test splits."""

    sample_id: str
    text: str
    label: str
    is_positive: bool
    metadata: Mapping[str, str | int | float] = field(default_factory=dict)


@dataclass(frozen=True)
class SharedState:
    """Shared prefix trunk across multiple decision branches."""

    content: str
    cache_namespace: str = "default"


@dataclass(frozen=True)
class OptionSpanRange:
    """Token interval [start_offset, end_offset) relative to branch start for OPTION_SPAN readout."""

    option_key: str
    start_offset: int
    end_offset: int


@dataclass(frozen=True)
class DecisionBranch:
    """One decision branch attached to a SharedState."""

    branch_id: str
    schema: TypedOptionSchema
    option_token_ids: tuple[int, ...] | None = None
    option_spans: tuple[OptionSpanRange, ...] | None = None
    rendered_suffix: str | None = None


@dataclass(frozen=True)
class DecisionTreeRequest:
    """Unified request supporting both online 1-post x R-rules and offline 1-sample x M-candidates."""

    shared_state: SharedState
    branches: tuple[DecisionBranch, ...]
    return_raw_logits: bool = True
    determinism_mode: DeterminismMode = DeterminismMode.READOUT
    layout_order: LayoutOrder = LayoutOrder.STATE_FIRST


@dataclass(frozen=True)
class BranchDecisionResult:
    """Calibrated output for a single DecisionBranch."""

    branch_id: str
    probs: Mapping[str, float]
    target_prob: float
    raw_logits: Mapping[str, float] | None = None


@dataclass(frozen=True)
class DecisionTreeResponse:
    """Response matching a DecisionTreeRequest in branch order."""

    results: tuple[BranchDecisionResult, ...]
    prefix_cache_hit: bool = False
    readout_mode: ReadoutMode = ReadoutMode.ANSWER_CODE


@dataclass(frozen=True)
class BackendCapabilities:
    """Capability discovery flags enabling graceful degradation across backends."""

    supports_tree_packing: bool = False
    supports_option_span_readout: bool = False
    returns_raw_option_logits: bool = False
    supports_readout_determinism: bool = False
