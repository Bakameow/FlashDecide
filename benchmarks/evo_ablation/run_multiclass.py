"""Evaluate all original classes by direct argmax using a frozen domain pack."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from flashdecide_evo.data.domain_loader import JevBenchJsonlLoader, JevBenchTaskSpec
from flashdecide_evo.data import (assert_zero_leakage, deduplicate_by_normalized_text,
                                  deterministic_order, normalized_text_hash)
from flashdecide_evo.runner.cli import load_domain_pack
from flashdecide_evo.runner.scheduled_d3 import ScheduledD3Backend
from flashdecide_protocol import TypedOptionSchema


def multiclass_metrics(keys, truth, predictions):
    if not truth or len(truth) != len(predictions) or len(set(keys)) != len(keys):
        raise ValueError("Expected nonempty aligned predictions and distinct classes")
    index = {k: i for i, k in enumerate(keys)}
    matrix = [[0 for _ in keys] for _ in keys]
    for label, predicted in zip(truth, predictions):
        if label not in index or predicted not in index:
            raise ValueError("Unknown label or prediction")
        matrix[index[label]][index[predicted]] += 1
    per_class = {}
    for i, key in enumerate(keys):
        tp = matrix[i][i]
        actual, called = sum(matrix[i]), sum(row[i] for row in matrix)
        per_class[key] = {"support": actual, "predicted": called,
                          "precision": tp / max(1, called), "recall": tp / max(1, actual),
                          "f1": 2 * tp / max(1, actual + called)}
    return {"n": len(truth), "accuracy": sum(matrix[i][i] for i in index.values()) / len(truth),
            "macro_f1": sum(m["f1"] for m in per_class.values()) / len(keys),
            "per_class": per_class, "true_by_predicted": matrix}


def fit_offsets(keys, probabilities, labels):
    """Fit class intercepts by iterative proportional fitting on the pool.

    Match the mean predicted distribution to observed frequencies, with
    unit pseudocounts. Shift all offsets to make the final class the reference.
    """
    if not labels or len(probabilities) != len(labels) or not set(labels) <= set(keys):
        raise ValueError("Expected aligned probabilities and valid pool labels")
    if any(not 0 <= row[k] <= 1 for row in probabilities for k in keys):
        raise ValueError("Expected finite probabilities in [0, 1]")
    rows = [[max(float(row[k]), 1e-15) for k in keys] for row in probabilities]
    target = [(labels.count(k) + 1) / (len(labels) + len(keys)) for k in keys]
    scale = [1.0] * len(keys)
    for step in range(1, 513):
        observed = [0.0] * len(keys)
        for row in rows:
            weights = [p*s for p, s in zip(row, scale)]
            total = sum(weights)
            for i, weight in enumerate(weights):
                observed[i] += weight / total
        actual = [a / len(rows) for a in observed]
        if max(abs(t - a) for t, a in zip(target, actual)) < 1e-7:
            return {k: math.log(s / scale[-1]) for k, s in zip(keys, scale)}, step
        scale = [s*t/a for s, t, a in zip(scale, target, actual)]
        peak = max(scale)
        scale = [s / peak for s in scale]
    raise ValueError("Class marginal fitting did not converge")


def calibration_pool(train, test, count, seed):
    ids = {x.sample_id for x in test}
    texts = {normalized_text_hash(x.text) for x in test}
    eligible = deduplicate_by_normalized_text(
        x for x in train if x.sample_id not in ids and normalized_text_hash(x.text) not in texts)
    if not 0 < count <= len(eligible):
        raise ValueError("Insufficient eligible training rows")
    pool = deterministic_order(eligible, seed, "multiclass_pool")[:count]
    assert_zero_leakage(pool, deduplicate_by_normalized_text(test))
    return pool, len(eligible)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", required=True)
    parser.add_argument("--train", type=Path, help="Optional training split for fitting class offsets")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pool-size", type=int, default=160)
    parser.add_argument("--test", required=True, type=Path)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--json-out", required=True, type=Path)
    args = parser.parse_args()
    pack = load_domain_pack(args.pack)
    schema = TypedOptionSchema.from_dict(pack["initial_schema"])
    loader = JevBenchJsonlLoader(JevBenchTaskSpec(
        positive_labels=tuple(pack["positive_labels"]), state_fields=tuple(pack["state_fields"])))
    rows = loader.load(args.test)
    keys = schema.option_keys
    if any(x.label not in keys for x in rows):
        raise ValueError("Task labels must match the domain pack keys")
    model = ScheduledD3Backend(args.model_path, batch_size=args.batch_size)
    if args.train:
        train = loader.load(args.train)
        pool, eligible = calibration_pool(train, rows, args.pool_size, args.seed)
        predictions = model.evaluate_schema(schema, pool).per_sample
        offsets, steps = fit_offsets(keys, [predictions[x.sample_id].probs for x in pool],
                                     [x.label for x in pool])
        meta = {"train_n": len(train), "eligible": eligible, "pool_size": len(pool), "seed": args.seed,
                "train_sha256": hashlib.sha256(args.train.read_bytes()).hexdigest(),
                "counts": {k: sum(x.label == k for x in pool) for k in keys},
                "log_offsets": offsets, "iterations": steps}
        print(meta, flush=True)
    result = model.evaluate_schema(schema, rows).per_sample

    def evaluate(samples, bias=None):
        preds = []
        for x in samples:
            probs = result[x.sample_id].probs
            if bias is None:
                preds.append(max(keys, key=probs.__getitem__))
            else:
                preds.append(max(keys, key=lambda k: math.log(max(probs[k], 1e-15)) + bias[k]))
        return multiclass_metrics(keys, [x.label for x in samples], preds)

    report = {"pack": pack["pack_id"], "schema_fingerprint": schema.content_fingerprint(),
              "checkpoint": Path(args.model_path).name, "batch_size": args.batch_size,
              "class_order": list(keys), "test_sha256": hashlib.sha256(args.test.read_bytes()).hexdigest(),
              "all_rows": evaluate(rows), "unique_texts": evaluate(deduplicate_by_normalized_text(rows))}
    if args.train:
        report["calibration"] = meta
        report["adjusted_all_rows"] = evaluate(rows, offsets)
        report["adjusted_unique_texts"] = evaluate(deduplicate_by_normalized_text(rows), offsets)
        print(report["adjusted_all_rows"])
    args.json_out.write_text(json.dumps(report, indent=2) + "\n")
    print(report["all_rows"])


if __name__ == "__main__":
    main()
