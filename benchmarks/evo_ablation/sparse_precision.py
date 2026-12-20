"""Positive predictive value for rare violations under prior shift."""
import math
from flashdecide_evo.runner.precision import measure, select


def scenarios(splits, scores, floor=.8, rates=(.001, .005, .01, .05)):
    labels = {k: [s.is_positive for s in getattr(splits, k)] for k in ("pool", "val", "test")}
    reference = select(scores["pool"], labels["pool"], floor)
    rows = []
    for rate in rates:
        threshold = select(scores["pool"], labels["pool"], floor, target=rate)
        row = {"target": rate, "threshold": threshold, "pool_feasible": threshold < 1,
               "unadjusted_threshold": reference,
               "unadjusted_test": measure(scores["test"], labels["test"], reference, floor, target=rate)}
        for k in labels:
            row[k] = measure(scores[k], labels[k], threshold, floor, target=rate)
        for k in ("unadjusted_test", "test"):
            m = row[k]
            negative = m["fp"] + m["tn"]
            m["false_positive_rate"] = m["fp"] / negative if negative else None
            if m["recall"]:
                budget = rate * m["recall"] * (1-floor) / ((1-rate)*floor)
                m["max_fpr_for_floor"] = min(1., budget)
                if 0 < budget < 1:
                    m["iid_negatives_if_zero_fp_95"] = math.ceil(math.log(.05)/math.log1p(-budget))
        rows.append(row)
    return rows
