"""Track 2: ``DiagnoseThenReviseCoordinator`` — revision under dual trust regions.

Orchestration (per round):

1. ask the reflection backend for a ``RevisionProposal``;
2. run pre-inference constraints (structure + edit distance); on failure,
   retry with diagnostic feedback (``max_constraint_retries``);
3. evaluate the revised schema on the anchor subset via the injected
   callable, run the KL/flip trust region; on failure, retry with feedback;
4. return the accepted revision, or mark rejected (caller rolls back).

The anchor evaluation callable is injected so the coordinator stays
backend-agnostic (mock backend in tests, LocalD3/HTTP backend in
production).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence, Tuple

from flashdecide_protocol import (
    ConstraintCheckResult,
    ConstraintContext,
    ReflectionBackend,
    RevisionProposal,
    TypedOptionSchema,
    ViolationPair,
)

from .constraints import ConstraintChain

__all__ = ["DiagnoseThenReviseCoordinator", "RevisionOutcome"]

AnchorEvaluator = Callable[
    [TypedOptionSchema], Mapping[str, Mapping[str, float]]
]  # schema -> {sample_id: {option_key: prob}}


@dataclass
class RevisionOutcome:
    accepted: bool
    schema: TypedOptionSchema
    checks: Tuple[ConstraintCheckResult, ...] = ()
    feedback: str = ""
    proposal: RevisionProposal | None = None
    retries_used: int = 0


class DiagnoseThenReviseCoordinator:
    def __init__(
        self,
        reflection_backend: ReflectionBackend,
        constraint_chain: ConstraintChain,
        *,
        max_constraint_retries: int = 1,
    ) -> None:
        self.backend = reflection_backend
        self.chain = constraint_chain
        self.max_constraint_retries = max(0, int(max_constraint_retries))

    # ------------------------------------------------------------------ #
    def revise(
        self,
        current_schema: TypedOptionSchema,
        violation_pairs: Sequence[ViolationPair],
        batch_stats: Mapping[str, float | int],
        *,
        anchor_old_probs: Mapping[str, Mapping[str, float]],
        evaluate_anchor: AnchorEvaluator,
    ) -> RevisionOutcome:
        feedback: str | None = None
        retries = 0
        proposal: RevisionProposal | None = None
        all_checks: list[ConstraintCheckResult] = []

        while True:
            proposal = self.backend.diagnose_and_revise(
                current_schema, violation_pairs, batch_stats, retry_feedback=feedback
            )
            candidate = proposal.revised_schema

            ok_pre, pre_checks = self.chain.validate_pre_inference(current_schema, candidate)
            all_checks.extend(pre_checks)
            if not ok_pre:
                if retries < self.max_constraint_retries:
                    retries += 1
                    feedback = "REJECTED (pre-inference): " + "; ".join(
                        c.feedback_message for c in pre_checks if not c.passed
                    )
                    continue
                return RevisionOutcome(
                    accepted=False,
                    schema=current_schema,
                    checks=tuple(all_checks),
                    feedback=feedback or "pre-inference constraint failed",
                    proposal=proposal,
                    retries_used=retries,
                )

            anchor_new_probs = evaluate_anchor(candidate)
            context = ConstraintContext(
                anchor_old_probs=anchor_old_probs, anchor_new_probs=anchor_new_probs
            )
            ok_post, post_checks = self.chain.validate_post_inference(
                current_schema, candidate, context
            )
            all_checks.extend(post_checks)
            if not ok_post:
                if retries < self.max_constraint_retries:
                    retries += 1
                    feedback = "REJECTED (trust region): " + "; ".join(
                        c.feedback_message for c in post_checks if not c.passed
                    )
                    continue
                return RevisionOutcome(
                    accepted=False,
                    schema=current_schema,
                    checks=tuple(all_checks),
                    feedback=feedback or "trust-region constraint failed",
                    proposal=proposal,
                    retries_used=retries,
                )

            return RevisionOutcome(
                accepted=True,
                schema=candidate,
                checks=tuple(all_checks),
                feedback="",
                proposal=proposal,
                retries_used=retries,
            )

    # ------------------------------------------------------------------ #
    def crossover_revise(
        self,
        parent_a: TypedOptionSchema,
        parent_b: TypedOptionSchema,
        parent_a_scores: Sequence[float],
        parent_b_scores: Sequence[float],
        *,
        anchor_old_probs: Mapping[str, Mapping[str, float]],
        evaluate_anchor: AnchorEvaluator,
        reference_schema: TypedOptionSchema,
    ) -> RevisionOutcome:
        """Crossover under the same constraint chain (full-thesis mode)."""
        feedback: str | None = None
        retries = 0
        all_checks: list[ConstraintCheckResult] = []
        while True:
            proposal = self.backend.crossover(
                parent_a, parent_b, parent_a_scores, parent_b_scores, retry_feedback=feedback
            )
            candidate = proposal.revised_schema
            ok_pre, pre_checks = self.chain.validate_pre_inference(reference_schema, candidate)
            all_checks.extend(pre_checks)
            if not ok_pre:
                if retries < self.max_constraint_retries:
                    retries += 1
                    feedback = "REJECTED (pre-inference): " + "; ".join(
                        c.feedback_message for c in pre_checks if not c.passed
                    )
                    continue
                return RevisionOutcome(
                    accepted=False, schema=reference_schema, checks=tuple(all_checks),
                    feedback=feedback or "pre-inference constraint failed", proposal=proposal,
                    retries_used=retries,
                )
            anchor_new_probs = evaluate_anchor(candidate)
            context = ConstraintContext(
                anchor_old_probs=anchor_old_probs, anchor_new_probs=anchor_new_probs
            )
            ok_post, post_checks = self.chain.validate_post_inference(
                reference_schema, candidate, context
            )
            all_checks.extend(post_checks)
            if not ok_post:
                if retries < self.max_constraint_retries:
                    retries += 1
                    feedback = "REJECTED (trust region): " + "; ".join(
                        c.feedback_message for c in post_checks if not c.passed
                    )
                    continue
                return RevisionOutcome(
                    accepted=False, schema=reference_schema, checks=tuple(all_checks),
                    feedback=feedback or "trust-region constraint failed", proposal=proposal,
                    retries_used=retries,
                )
            return RevisionOutcome(
                accepted=True, schema=candidate, checks=tuple(all_checks), feedback="",
                proposal=proposal, retries_used=retries,
            )
