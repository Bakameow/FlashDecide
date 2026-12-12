"""Track 3: tie-aware ranking & calibration metrics.

``tie_aware_auroc`` implements the exact Patent Eq. (4):

    AUC = 1 - (|V| + 0.5 * N_tie) / (N_+ * N_-)

with ``|V|`` the number of (negative, positive) pairs the scorer mis-orders
and ``N_tie`` the number of tied pairs — analytically identical to the
concordance definition and robust on small, discretized pools.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence, Tuple

__all__ = [
    "tie_aware_auroc",
    "f_beta",
    "precision_recall_fpr",
    "expected_calibration_error",
    "weighted_nll",
]


def tie_aware_auroc(scores: Sequence[float], labels: Sequence[bool]) -> float:
    """Patent Eq. (4); ``scores`` are target probabilities, ``labels`` is_positive."""
    if len(scores) != len(labels):
        raise ValueError("scores and labels must align.")
    pos = [float(s) for s, y in zip(scores, labels) if y]
    neg = [float(s) for s, y in zip(scores, labels) if not y]
    n_pos, n_neg = len(pos), len(neg)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC needs at least one positive and one negative.")
    violations = 0
    ties = 0
    for p in pos:
        for n in neg:
            if n > p:
                violations += 1
            elif n == p:
                ties += 1
    return 1.0 - (violations + 0.5 * ties) / (n_pos * n_neg)


def f_beta(precision: float, recall: float, beta: float = 1.0) -> float:
    if precision + recall <= 0.0:
        return 0.0
    b2 = beta * beta
    return (1.0 + b2) * precision * recall / (b2 * precision + recall)


def precision_recall_fpr(
    labels: Sequence[bool], predictions: Sequence[bool]
) -> Tuple[float, float, float]:
    tp = sum(1 for y, yh in zip(labels, predictions) if y and yh)
    fp = sum(1 for y, yh in zip(labels, predictions) if not y and yh)
    fn = sum(1 for y, yh in zip(labels, predictions) if y and not yh)
    tn = sum(1 for y, yh in zip(labels, predictions) if not y and not yh)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return precision, recall, fpr


def expected_calibration_error(
    probs: Sequence[float], labels: Sequence[bool], num_bins: int = 10
) -> float:
    """M-bin ECE: |accuracy - confidence| weighted by bin occupancy."""
    if num_bins < 1:
        raise ValueError("num_bins must be >= 1.")
    n = len(probs)
    if n == 0:
        return 0.0
    buckets: list[list[int]] = [[] for _ in range(num_bins)]
    for p, y in zip(probs, labels):
        idx = min(num_bins - 1, int(float(p) * num_bins))
        buckets[idx].append(1 if y else 0)
    ece = 0.0
    for i, hits in enumerate(buckets):
        if not hits:
            continue
        lower, upper = i / num_bins, (i + 1) / num_bins
        center = (lower + upper) / 2
        acc = sum(hits) / len(hits)
        ece += (len(hits) / n) * abs(acc - center)
    return ece


def weighted_nll(
    probs: Sequence[float], labels: Sequence[bool], weights: Sequence[float]
) -> float:
    total_w = sum(weights)
    if total_w <= 0:
        raise ValueError("weights must sum positive.")
    nll = 0.0
    for p, y, w in zip(probs, labels, weights):
        p = min(max(float(p), 1e-12), 1.0 - 1e-12)
        nll += w * (-(math.log(p) if y else math.log(1.0 - p)))
    return nll / total_w
