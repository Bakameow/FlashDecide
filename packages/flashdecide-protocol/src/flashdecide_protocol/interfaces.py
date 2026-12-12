"""Abstract interfaces decoupling all subsystems across FlashDecide.

FROZEN CONTRACT FILE: All Agent Tracks implement against these ABCs.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Mapping, Sequence

from .api_types import (
    BackendCapabilities,
    BranchDecisionResult,
    DecisionTreeRequest,
    DecisionTreeResponse,
    LabeledSample,
    LayoutOrder,
    OptionSpanRange,
)
from .schema import TypedOptionSchema


@dataclass(frozen=True)
class RenderedPrompt:
    """Model-ready prompt produced by a PromptRenderer."""

    full_text: str
    trunk_text: str
    branch_suffix_text: str
    option_answer_codes: Mapping[str, str] | None = None
    option_char_spans: tuple[OptionSpanRange, ...] | None = None


@dataclass(frozen=True)
class ViolationPair:
    """Threshold-free ranking violation pair (y_i = -, y_j = +, q(+|x_i) > q(+|x_j))."""

    neg_sample: LabeledSample
    pos_sample: LabeledSample
    neg_target_prob: float
    pos_target_prob: float
    raw_margin: float
    effective_margin: float
    cluster_id: int = 0


@dataclass(frozen=True)
class PairDiagnosis:
    """Structured System 2 diagnostic entry for one violation pair."""

    neg_sample_id: str
    pos_sample_id: str
    pos_discriminative_evidence: str
    neg_false_trigger_cause: str
    proposed_clause_adjustment: str


@dataclass(frozen=True)
class RevisionProposal:
    """Structured output returned by System 2 (diagnose-then-revise or crossover)."""

    diagnoses: tuple[PairDiagnosis, ...]
    revised_schema: TypedOptionSchema
    rationale_summary: str = ""


@dataclass(frozen=True)
class ConstraintContext:
    """Optional evaluation context passed to post-inference trust-region constraints."""

    anchor_old_probs: Mapping[str, Mapping[str, float]] | None = None
    anchor_new_probs: Mapping[str, Mapping[str, float]] | None = None


@dataclass(frozen=True)
class ConstraintCheckResult:
    """Outcome of a single RevisionConstraint check."""

    passed: bool
    constraint_name: str
    metric_value: float = 0.0
    threshold_value: float = 0.0
    feedback_message: str = ""
    shifted_sample_ids: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class BatchEvaluationResult:
    """Evaluation predictions of one TypedOptionSchema over a sequence of LabeledSamples."""

    schema_fingerprint: str
    per_sample: Mapping[str, BranchDecisionResult]


class PromptRenderer(ABC):
    """Renders (sample_text, TypedOptionSchema) without hardcoding domain strings."""

    @abstractmethod
    def render(
        self,
        sample_text: str,
        schema: TypedOptionSchema,
        layout_order: LayoutOrder = LayoutOrder.STATE_FIRST,
    ) -> RenderedPrompt:
        raise NotImplementedError


class DecisionBackend(ABC):
    """System 1 non-autoregressive decision backend interface."""

    @abstractmethod
    def capabilities(self) -> BackendCapabilities:
        raise NotImplementedError

    @abstractmethod
    def decide_tree(self, request: DecisionTreeRequest) -> DecisionTreeResponse:
        raise NotImplementedError

    @abstractmethod
    def evaluate_schema(
        self,
        schema: TypedOptionSchema,
        samples: Sequence[LabeledSample],
        *,
        return_raw_logits: bool = True,
    ) -> BatchEvaluationResult:
        raise NotImplementedError


class ReflectionBackend(ABC):
    """System 2 slow-thinking diagnostic & schema revision backend interface."""

    @abstractmethod
    def diagnose_and_revise(
        self,
        current_schema: TypedOptionSchema,
        violation_pairs: Sequence[ViolationPair],
        batch_stats: Mapping[str, float | int],
        retry_feedback: str | None = None,
    ) -> RevisionProposal:
        raise NotImplementedError

    @abstractmethod
    def crossover(
        self,
        parent_a: TypedOptionSchema,
        parent_b: TypedOptionSchema,
        parent_a_scores: Sequence[float],
        parent_b_scores: Sequence[float],
        retry_feedback: str | None = None,
    ) -> RevisionProposal:
        raise NotImplementedError


class RevisionConstraint(ABC):
    """Composable constraint in the pre/post-inference trust-region ConstraintChain."""

    requires_inference: bool = False

    @abstractmethod
    def validate(
        self,
        old_schema: TypedOptionSchema,
        new_schema: TypedOptionSchema,
        context: ConstraintContext | None = None,
    ) -> ConstraintCheckResult:
        raise NotImplementedError


class ThresholdCalibrationStrategy(ABC):
    """Maps pool calibration probabilities to a deployment decision threshold."""

    @abstractmethod
    def select_threshold(
        self,
        samples: Sequence[LabeledSample],
        evaluation: BatchEvaluationResult,
        *,
        target_prior: float | None = None,
    ) -> float:
        raise NotImplementedError


class EmbeddingProvider(ABC):
    """Pluggable frozen text embedding provider for violation-pair semantic clustering."""

    @abstractmethod
    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        raise NotImplementedError
