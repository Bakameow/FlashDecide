"""Binary positive-class calibration error for the thesis benchmarks."""
import math


def mean_score_ece(probs, labels, num_bins=10):
    """Equal-width bins. Use the actual mean prediction in each nonempty bin."""
    if num_bins < 1 or not len(probs) or len(probs) != len(labels):
        raise ValueError("Nonempty aligned probabilities and labels required")
    residuals = [0.0] * num_bins
    for p, y in zip(probs, labels):
        if not 0 <= p <= 1 or y not in (0, 1):
            raise ValueError("Expected probabilities and binary labels")
        residuals[min(int(p * num_bins), num_bins - 1)] += float(p) - float(y)
    return math.fsum(abs(x) for x in residuals) / len(probs)


def split_fingerprint(splits):
    """Bind a reusable artifact to the same labeled data and assignments."""
    import hashlib
    import json

    digest = hashlib.sha256()
    for part, samples in enumerate((splits.pool, splits.anchor, *splits.val_folds, splits.test)):
        for sample in samples:
            row = [part, sample.sample_id, sample.text, sample.label, sample.is_positive]
            digest.update(json.dumps(row, ensure_ascii=False).encode("utf-8") + b"\n")
    return digest.hexdigest()
