"""Track 3: zero-inference-cost temperature recalibration.

Audits cached ``raw_logits`` (BranchDecisionResult.raw_logits, PRE-temperature
logits by contract) with a 1D scalar ``alpha_m in [0.5, 2.0]`` fitted by
golden-section search minimizing prior-weighted NLL, but ONLY when the
current ECE exceeds ``ece_recalibration_trigger`` — degenerating to a no-op
at or below the trigger (patent baseline disables the audit entirely).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence, Tuple

from flashdecide_protocol import BatchEvaluationResult, LabeledSample, TypedOptionSchema

from ..pareto.metrics import expected_calibration_error, weighted_nll

__all__ = ["LightweightTemperatureCalibrator", "TemperatureAuditResult"]

_GOLDEN = (math.sqrt(5.0) - 1.0) / 2.0


@dataclass(frozen=True)
class TemperatureAuditResult:
    recalibrated: bool
    alpha: float = 1.0
    ece_before: float = 0.0
    ece_after: float = 0.0
    nll_before: float = 0.0
    nll_after: float = 0.0


class LightweightTemperatureCalibrator:
    def __init__(
        self,
        *,
        eval_prior: float = 0.5,
        prod_prior: float = 0.5,
        ece_trigger: float = 0.08,
        alpha_min: float = 0.5,
        alpha_max: float = 2.0,
        iterations: int = 40,
        use_prod_prior_weights: bool = False,
    ) -> None:
        self.eval_prior = float(eval_prior)
        self.prod_prior = float(prod_prior)
        self.ece_trigger = float(ece_trigger)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.iterations = int(iterations)
        self.use_prod_prior_weights = bool(use_prod_prior_weights)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _apply_softmax(
        raw_logits: Mapping[str, float], keys: Sequence[str], temperature: float
    ) -> Mapping[str, float]:
        scaled = [float(raw_logits[k]) / max(temperature, 1e-9) for k in keys]
        top = max(scaled)
        exps = [math.exp(v - top) for v in scaled]
        total = sum(exps)
        return {k: exps[i] / total for i, k in enumerate(keys)}

    def _audit_inputs(
        self, schema: TypedOptionSchema, samples: Sequence[LabeledSample], evaluation: BatchEvaluationResult
    ) -> Tuple[list[float], list[float], list[float]]:
        """Returns (current probs, refit probs at alpha=1, weights) per sample."""
        keys = schema.option_keys
        base_temp = schema.effective_temperature
        probs_now, probs_refit, weights = [], [], []
        n_pos = sum(1 for s in samples if s.is_positive)
        n_neg = len(samples) - n_pos
        if n_pos == 0 or n_neg == 0:
            raise ValueError("Temperature audit needs both classes.")
        for s in samples:
            res = evaluation.per_sample.get(s.sample_id)
            if res is None or res.raw_logits is None:
                continue
            probs_now.append(float(res.target_prob))
            positive_mass = schema.aggregate_target_prob(
                self._apply_softmax(res.raw_logits, keys, base_temp)
            )
            probs_refit.append(positive_mass)
            fit_prior = self.prod_prior if self.use_prod_prior_weights else self.eval_prior
            weights.append(
                fit_prior / n_pos if s.is_positive else (1.0 - fit_prior) / n_neg
            )
        if not probs_now:
            raise ValueError("No cached raw_logits available for the audit.")
        return probs_now, probs_refit, weights

    # ------------------------------------------------------------------ #
    def audit(
        self,
        schema: TypedOptionSchema,
        samples: Sequence[LabeledSample],
        evaluation: BatchEvaluationResult,
    ) -> TemperatureAuditResult:
        probs_now, probs_refit, weights = self._audit_inputs(schema, samples, evaluation)
        labels = [s.is_positive for s in samples if s.sample_id in evaluation.per_sample]
        ece_before = expected_calibration_error(probs_now, labels)
        if ece_before <= self.ece_trigger:
            return TemperatureAuditResult(
                recalibrated=False, alpha=1.0, ece_before=ece_before, ece_after=ece_before
            )

        raw_items = [
            res.raw_logits
            for s in samples
            if (res := evaluation.per_sample.get(s.sample_id)) is not None and res.raw_logits is not None
        ]
        keys = schema.option_keys
        base_temp = schema.effective_temperature

        def nll_at(alpha: float) -> float:
            probs = [
                schema.aggregate_target_prob(
                    self._apply_softmax(raw, keys, base_temp * alpha)
                )
                for raw in raw_items
            ]
            clipped = [min(max(p, 1e-12), 1.0 - 1e-12) for p in probs]
            return weighted_nll(clipped, labels, weights)

        lo, hi = self.alpha_min, self.alpha_max
        c = hi - _GOLDEN * (hi - lo)
        d = lo + _GOLDEN * (hi - lo)
        for _ in range(self.iterations):
            if nll_at(c) < nll_at(d):
                hi = d
            else:
                lo = c
            c = hi - _GOLDEN * (hi - lo)
            d = lo + _GOLDEN * (hi - lo)
        alpha = (lo + hi) / 2.0

        probs_after = [
            schema.aggregate_target_prob(self._apply_softmax(raw, keys, base_temp * alpha))
            for raw in raw_items
        ]
        return TemperatureAuditResult(
            recalibrated=True,
            alpha=alpha,
            ece_before=ece_before,
            ece_after=expected_calibration_error(probs_after, labels),
            nll_before=nll_at(1.0),
            nll_after=nll_at(alpha),
        )

    def recalibrated_schema(
        self,
        schema: TypedOptionSchema,
        samples: Sequence[LabeledSample],
        evaluation: BatchEvaluationResult,
    ) -> Tuple[TypedOptionSchema, TemperatureAuditResult]:
        audit = self.audit(schema, samples, evaluation)
        if not audit.recalibrated:
            return schema, audit
        return schema.with_revision(temp_scale_factor=schema.temp_scale_factor * audit.alpha), audit
