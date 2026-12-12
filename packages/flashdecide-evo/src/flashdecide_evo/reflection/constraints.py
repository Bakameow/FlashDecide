"""Track 2: dual trust-region constraint chain.

- ``SchemaStructureConstraint`` (pre-inference): immutable ``option_keys``,
  non-empty instruction/descriptions, no label-leakage placeholders;
- ``AdaptiveEditDistanceConstraint`` (pre-inference): character Levenshtein
  on ``canonical_editable_text`` bounded by ``max(L_abs, floor(rho * len(old)))``
  (``rho = 0`` reproduces the fixed ``L_max = 80`` patent embodiment);
- ``AnchorKLTrustRegionConstraint`` (post-inference): mean predictive
  ``KL(q_old || q_new)`` over the anchor subset <= ``max_anchor_kl`` plus a
  high-confidence (``max_k q >= 0.9``) prediction flip-rate guard, reporting
  the top-3 most-shifted anchor ids.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence, Tuple

from flashdecide_protocol import (
    ConstraintCheckResult,
    ConstraintContext,
    RevisionConstraint,
    TypedOptionSchema,
)

from .edit_distance import levenshtein_distance

__all__ = [
    "ConstraintChain",
    "SchemaStructureConstraint",
    "AdaptiveEditDistanceConstraint",
    "AnchorKLTrustRegionConstraint",
]

_PLACEHOLDER_MARKERS = ("TODO", "FIXME", "PLACEHOLDER", "<insert", "???")
_HIGH_CONFIDENCE = 0.9


class SchemaStructureConstraint(RevisionConstraint):
    requires_inference = False

    def validate(
        self,
        old_schema: TypedOptionSchema,
        new_schema: TypedOptionSchema,
        context: ConstraintContext | None = None,
    ) -> ConstraintCheckResult:
        if tuple(old_schema.option_keys) != tuple(new_schema.option_keys):
            return ConstraintCheckResult(
                passed=False,
                constraint_name="schema_structure",
                feedback_message="option_keys are immutable but were mutated.",
            )
        texts = [new_schema.task_instruction] + [
            new_schema.option_descriptions[k] for k in new_schema.option_keys
        ]
        for text in texts:
            if not text or not text.strip():
                return ConstraintCheckResult(
                    passed=False,
                    constraint_name="schema_structure",
                    feedback_message="instruction and every option description must be non-empty.",
                )
            upper = text.upper()
            for marker in _PLACEHOLDER_MARKERS:
                if marker.upper() in upper:
                    return ConstraintCheckResult(
                        passed=False,
                        constraint_name="schema_structure",
                        feedback_message=f"Placeholder marker {marker!r} leaked into the schema text.",
                    )
        return ConstraintCheckResult(passed=True, constraint_name="schema_structure")

    def name(self) -> str:
        return "schema_structure"


class AdaptiveEditDistanceConstraint(RevisionConstraint):
    requires_inference = False

    def __init__(self, *, max_abs: int = 80, ratio: float = 0.25) -> None:
        self.max_abs = int(max_abs)
        self.ratio = float(ratio)

    def bound_for(self, old_text: str) -> int:
        return max(self.max_abs, math.floor(self.ratio * len(old_text)))

    def validate(
        self,
        old_schema: TypedOptionSchema,
        new_schema: TypedOptionSchema,
        context: ConstraintContext | None = None,
    ) -> ConstraintCheckResult:
        old_text = old_schema.canonical_editable_text()
        new_text = new_schema.canonical_editable_text()
        distance = levenshtein_distance(old_text, new_text)
        bound = self.bound_for(old_text)
        return ConstraintCheckResult(
            passed=distance <= bound,
            constraint_name="adaptive_edit_distance",
            metric_value=float(distance),
            threshold_value=float(bound),
            feedback_message=(
                f"Edit distance {distance} exceeds bound {bound}; shorten the revision."
                if distance > bound
                else ""
            ),
        )

    def name(self) -> str:
        return "adaptive_edit_distance"


class AnchorKLTrustRegionConstraint(RevisionConstraint):
    requires_inference = True

    def __init__(self, *, max_kl: float = 0.15, max_flip_rate: float = 0.10) -> None:
        self.max_kl = float(max_kl)
        self.max_flip_rate = float(max_flip_rate)

    @staticmethod
    def _kl(old: Mapping[str, float], new: Mapping[str, float]) -> float:
        total = 0.0
        for key, p in old.items():
            q = new.get(key, 0.0)
            p = float(p)
            if p > 0.0:
                total += p * math.log(p / max(q, 1e-12))
        return total

    @staticmethod
    def _argmax(mapping: Mapping[str, float]) -> str:
        return max(mapping.items(), key=lambda kv: kv[1])[0]

    def validate(
        self,
        old_schema: TypedOptionSchema,
        new_schema: TypedOptionSchema,
        context: ConstraintContext | None = None,
    ) -> ConstraintCheckResult:
        if context is None or context.anchor_old_probs is None or context.anchor_new_probs is None:
            raise ValueError("AnchorKLTrustRegionConstraint requires anchor probabilities in the context.")
        old_probs = context.anchor_old_probs
        new_probs = context.anchor_new_probs
        shared = [sid for sid in old_probs if sid in new_probs]
        if not shared:
            raise ValueError("Anchor subsets of old/new predictions do not overlap.")

        kls = {sid: self._kl(old_probs[sid], new_probs[sid]) for sid in shared}
        mean_kl = sum(kls.values()) / len(shared)
        shifted = sorted(kls.items(), key=lambda kv: -kv[1])[:3]

        high_conf = [
            sid
            for sid in shared
            if max(old_probs[sid].values()) >= _HIGH_CONFIDENCE
        ]
        flips = sum(
            1
            for sid in high_conf
            if self._argmax(old_probs[sid]) != self._argmax(new_probs.get(sid, {}))
        )
        flip_rate = flips / len(high_conf) if high_conf else 0.0

        passed = mean_kl <= self.max_kl and flip_rate <= self.max_flip_rate
        reason = ""
        if mean_kl > self.max_kl:
            reason = f"mean anchor KL {mean_kl:.4f} exceeds {self.max_kl:.4f}."
        elif flip_rate > self.max_flip_rate:
            reason = f"high-confidence flip rate {flip_rate:.3f} exceeds {self.max_flip_rate:.3f}."
        return ConstraintCheckResult(
            passed=passed,
            constraint_name="anchor_kl_trust_region",
            metric_value=mean_kl,
            threshold_value=self.max_kl,
            feedback_message=reason,
            shifted_sample_ids=tuple(sid for sid, _ in shifted),
        )

    def name(self) -> str:
        return "anchor_kl_trust_region"


class ConstraintChain:
    """Ordered execution of pre-inference and post-inference constraints."""

    def __init__(self, constraints: Sequence[RevisionConstraint]) -> None:
        self.constraints = list(constraints)

    def validate_pre_inference(
        self, old_schema: TypedOptionSchema, new_schema: TypedOptionSchema
    ) -> Tuple[bool, Sequence[ConstraintCheckResult]]:
        checks = [
            c.validate(old_schema, new_schema)
            for c in self.constraints
            if not c.requires_inference
        ]
        return all(c.passed for c in checks), checks

    def validate_post_inference(
        self,
        old_schema: TypedOptionSchema,
        new_schema: TypedOptionSchema,
        context: ConstraintContext,
    ) -> Tuple[bool, Sequence[ConstraintCheckResult]]:
        checks = [
            c.validate(old_schema, new_schema, context)
            for c in self.constraints
            if c.requires_inference
        ]
        return all(c.passed for c in checks), checks
