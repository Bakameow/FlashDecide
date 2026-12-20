"""Calibration-only operating points and prevalence-weighted ranking summaries."""

if __package__:
    from . import run_sccd_budget as curve
else:
    import run_sccd_budget as curve

FLOORS = (0.5, 0.6, 0.7, 0.8, 0.9)
CAPS = (0.0, 0.001, 0.005, 0.01, 0.05)


def ranked(scores, labels):
    import numpy as np

    x = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=bool)
    if (
        x.shape != y.shape
        or not x.size
        or not np.isfinite(x).all()
        or y.all()
        or not y.any()
    ):
        raise ValueError("Expected finite scores and both classes")
    idx = np.argsort(-x, kind="stable")
    end = np.r_[np.diff(x[idx]) != 0, True]
    tp = np.cumsum(y[idx])[end]
    fp = np.cumsum(~y[idx])[end]
    return x[idx][end], tp / y.sum(), fp / (~y).sum()


def ppv(tpr, fpr, prior):
    return prior * tpr / (prior * tpr + (1 - prior) * fpr)


def fpr_threshold(scores, labels, cap):
    import numpy as np

    vals, r, f = ranked(scores, labels)
    ok = np.flatnonzero((f <= cap) & (r > 0) & (vals > 0))
    if not len(ok):
        return 1.0
    j = ok[r[ok].argmax()]
    hi = vals[j]
    lo = vals[j + 1] if j + 1 < len(vals) else 0.0
    mid = lo + (hi - lo) / 2
    return float(mid if mid < hi else lo)


def evaluate(parts, scores):
    import numpy as np

    cal, test = parts["cal"], parts["test"]
    a, b = scores["cal"], scores["test"]
    ya, yb = curve.labels(cal), curve.labels(test)
    _, r, f = ranked(b, yb)
    area = lambda p: float(np.dot(np.diff(r, prepend=0.0), ppv(r, f, p)))
    report = {"ap": area(sum(yb) / len(yb)), "rates": [], "caps": []}
    for p in curve.data.RATES:
        row = {"prior": p, "ap": area(p), "floors": []}
        for floor in FLOORS:
            tau = curve.select(a, ya, floor, target=p)
            ca = curve.measure(a, ya, tau, floor, target=p)
            te = curve.measure(b, yb, tau, floor, target=p)
            row["floors"].append(
                {
                    "floor": floor,
                    "tau": tau,
                    "cal_tp": ca["tp"],
                    "cal_fp": ca["fp"],
                    "tp": te["tp"],
                    "fp": te["fp"],
                    "p": te["projected_precision"],
                    "r": te["recall"],
                    "qualified": te["qualified_recall"],
                }
            )
        report["rates"].append(row)
    for cap in CAPS:
        tau = fpr_threshold(a, ya, cap)
        te = curve.measure(b, yb, tau)
        fpr = te["fp"] / (te["fp"] + te["tn"])
        report["caps"].append(
            {
                "cap": cap,
                "tau": tau,
                "tp": te["tp"],
                "fp": te["fp"],
                "fpr": fpr,
                "r": te["recall"],
                "qualified": te["recall"] if fpr <= cap and te["tp"] else None,
            }
        )
    return report
