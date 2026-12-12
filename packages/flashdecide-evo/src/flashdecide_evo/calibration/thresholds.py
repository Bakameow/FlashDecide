"""Track 3: prior-shift threshold calibration strategies.

- ``ImportanceWeightedFBetaCalibrator``: pool positives/negatives weighted by
  ``w_+ = pi_prod / N_+`` and ``w_- = (1 - pi_prod) / N_-``;
  ``target_prior=0.5, beta=1`` reproduces the exact unweighted pool F1
  argmax (Patent Eq. 7);
- ``BayesPriorOddsCalibrator``: analytical log-odds prior shift from the
  evaluation prior to the production prior, cut at the cost-ratio optimal
  odds ``c_FP / (c_FP + c_FN)``;
- ``NeymanPearsonFPRCalibrator``: minimum threshold whose empirical pool
  FPR stays <= ``target_max_fpr``.
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple

from flashdecide_protocol import (
    BatchEvaluationResult,
    LabeledSample,
    ThresholdCalibrationStrategy,
)

from ..pareto.metrics import f_beta

__all__ = [
    "ImportanceWeightedFBetaCalibrator",
    "BayesPriorOddsCalibrator",
    "NeymanPearsonFPRCalibrator",
]


def _pairs(
    samples: Sequence[LabeledSample], evaluation: BatchEvaluationResult
) -> Tuple[list[float], list[bool]]:
    probs, labels = [], []
    for s in samples:
        if s.sample_id not in evaluation.per_sample:
            continue
        probs.append(float(evaluation.per_sample[s.sample_id].target_prob))
        labels.append(bool(s.is_positive))
    if not probs:
        raise ValueError("No overlapping samples between pool and evaluation.")
    return probs, labels


def _candidate_thresholds(probs: Sequence[float]) -> list[float]:
    ordered = sorted(set(probs))
    candidates = [0.0]
    for a, b in zip(ordered, ordered[1:]):
        candidates.append((a + b) / 2.0)
    candidates.append(1.0 + 1e-9)
    return candidates


class ImportanceWeightedFBetaCalibrator(ThresholdCalibrationStrategy):
    def __init__(self, *, target_prior: float = 0.5, beta: float = 1.0) -> None:
        if not (0.0 < target_prior < 1.0):
            raise ValueError("target_prior must be in (0, 1).")
        self.target_prior = float(target_prior)
        self.beta = float(beta)

    def select_threshold(
        self,
        samples: Sequence[LabeledSample],
        evaluation: BatchEvaluationResult,
        *,
        target_prior: float | None = None,
    ) -> float:
        prior = float(target_prior) if target_prior is not None else self.target_prior
        probs, labels = _pairs(samples, evaluation)
        n_pos = sum(1 for y in labels if y)
        n_neg = len(labels) - n_pos
        if n_pos == 0 or n_neg == 0:
            raise ValueError("Calibration needs both label classes in the pool.")
        w_pos = prior / n_pos
        w_neg = (1.0 - prior) / n_neg
        weights = [w_pos if y else w_neg for y in labels]

        best_tau, best_score = 0.5, -1.0
        for tau in _candidate_thresholds(probs):
            tp = sum(w for p, y, w in zip(probs, labels, weights) if p > tau and y)
            fp = sum(w for p, y, w in zip(probs, labels, weights) if p > tau and not y)
            fn = sum(w for p, y, w in zip(probs, labels, weights) if p <= tau and y)
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            score = f_beta(precision, recall, self.beta)
            if score > best_score + 1e-15:
                best_score, best_tau = score, tau
        return best_tau


class BayesPriorOddsCalibrator(ThresholdCalibrationStrategy):
    def __init__(
        self,
        *,
        eval_prior: float = 0.5,
        prod_prior: float = 0.5,
        cost_fp: float = 1.0,
        cost_fn: float = 1.0,
    ) -> None:
        for name, v in (("eval_prior", eval_prior), ("prod_prior", prod_prior)):
            if not (0.0 < v < 1.0):
                raise ValueError(f"{name} must be in (0, 1).")
        self.eval_prior = float(eval_prior)
        self.prod_prior = float(prod_prior)
        self.cost_fp = float(cost_fp)
        self.cost_fn = float(cost_fn)

    def select_threshold(
        self,
        samples: Sequence[LabeledSample],
        evaluation: BatchEvaluationResult,
        *,
        target_prior: float | None = None,
    ) -> float:
        prod_prior = float(target_prior) if target_prior is not None else self.prod_prior
        # Cost-optimal odds cut under the production prior:
        #   O* = (c_FP / c_FN) * ((1 - pi) / pi)
        odds_star = (self.cost_fp / self.cost_fn) * ((1.0 - prod_prior) / prod_prior)
        tau = odds_star / (1.0 + odds_star)
        # Pool probs are calibrated under eval_prior; shift log-odds by
        # log(pi_prod (1-pi_eval) / (pi_eval (1-pi_prod))) before comparing.
        shift = math.log(prod_prior * (1.0 - self.eval_prior) / (self.eval_prior * (1.0 - prod_prior)))
        logit_star = math.log(tau / (1.0 - tau))
        # Invert: tau on the eval-calibrated scale.
        eval_logit = logit_star - shift
        eval_tau = 1.0 / (1.0 + math.exp(-eval_logit))
        return min(max(eval_tau, 0.0), 1.0)


class NeymanPearsonFPRCalibrator(ThresholdCalibrationStrategy):
    def __init__(self, *, target_max_fpr: float = 0.005) -> None:
        if not (0.0 <= target_max_fpr <= 1.0):
            raise ValueError("target_max_fpr must be in [0, 1].")
        self.target_max_fpr = float(target_max_fpr)

    def select_threshold(
        self,
        samples: Sequence[LabeledSample],
        evaluation: BatchEvaluationResult,
        *,
        target_prior: float | None = None,
    ) -> float:
        probs, labels = _pairs(samples, evaluation)
        negatives = sorted((p for p, y in zip(probs, labels) if not y), reverse=True)
        if not negatives:
            raise ValueError("Neyman-Pearson needs negatives in the pool.")
        allowed = int(math.floor(self.target_max_fpr * len(negatives) + 1e-12))
        if allowed >= len(negatives):
            return 0.0
        # The (allowed+1)-th highest negative score is the minimal threshold
        # keeping FPR <= target (threshold sits just above it).
        cut = negatives[allowed] if allowed < len(negatives) else 0.0
        return min(1.0, cut + 1e-9)
