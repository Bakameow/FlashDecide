"""Maximize empirical recall at a precision floor, using only adaptation scores."""
import math
from itertools import groupby


def project_precision(precision, positives, total, target):
    """Reweight positive predictive value under a change of class prior only."""
    if target is None:
        return precision
    if not 0 < target < 1:
        raise ValueError("Target violation prevalence must be strictly between 0 and 1")
    if precision is None or not 0 < positives < total:
        return None
    signal = precision * target * (total - positives)
    noise = (1 - precision) * (1 - target) * positives
    return signal / (signal + noise)


def measure(scores, labels, threshold, floor=0.8, *, target=None):
    if len(scores) != len(labels) or not scores or not 0 < floor <= 1:
        raise ValueError("Expected nonempty aligned data and a valid precision floor")
    if any(not 0 <= p <= 1 for p in scores) or any(y not in (0, 1) for y in labels):
        raise ValueError("Expected probabilities and binary labels")
    called = [y for p, y in zip(scores, labels) if p > threshold]
    positives = sum(labels)
    tp = sum(called)
    fp = len(called) - tp
    precision = tp / len(called) if called else None
    recall = tp / positives if positives else None
    ppv = project_precision(precision, positives, len(labels), target)
    met = ppv is not None and ppv >= floor
    extra = {} if target is None else {"target_prevalence": target, "projected_precision": ppv}
    return dict(n=len(labels), tp=tp, fp=fp, fn=positives-tp, tn=len(labels)-positives-fp,
                precision=precision, recall=recall, met=met, qualified_recall=recall if met else None, **extra)


def select(scores, labels, floor=0.8, *, z=0.0, target=None):
    """Strict score > threshold. Never split a tie. Return 1.0 to abstain if infeasible.

    Optional Wilson lower-bound screen is a heuristic on the fitting pool,
    not a post-selection guarantee for correlated or shifted traffic.
    """
    measure(scores, labels, 1.0, floor, target=target)
    positives = sum(labels)
    if not math.isfinite(z) or z < 0:
        raise ValueError("Invalid Wilson multiplier")
    groups = [(p, [y for _, y in items]) for p, items in groupby(
        sorted(zip(scores, labels), reverse=True), key=lambda item: item[0])]
    n = tp = 0
    best, threshold = (0, 0.0), 1.0
    for i, (high, block) in enumerate(groups):
        if high == 0:
            break
        tp += sum(block)
        n += len(block)
        p = tp / n
        lower = (p + z*z/(2*n) - z*math.sqrt((p*(1-p) + z*z/(4*n))/n)) / (1 + z*z/n)
        lower = project_precision(max(0., lower), positives, len(labels), target)
        if lower is not None and lower >= floor and (tp, p) > best:
            low = groups[i+1][0] if i+1 < len(groups) else 0.0
            mid = low + (high-low)/2
            threshold = mid if mid < high else low
            best = (tp, p)
    return threshold


class RecallAtPrecision:
    def __init__(self, floor, target=None):
        project_precision(None, 0, 0, target)
        self.target = target
        if not 0 < floor <= 1:
            raise ValueError("precision_floor must be in (0,1]")
        self.floor = floor

    def select_threshold(self, rows, evaluation):
        return select([evaluation.per_sample[s.sample_id].target_prob for s in rows],
                      [s.is_positive for s in rows], self.floor, target=self.target)

    def metrics(self, rows, evaluation, tau):
        return measure([evaluation.per_sample[s.sample_id].target_prob for s in rows],
                       [s.is_positive for s in rows], tau, self.floor, target=self.target)
