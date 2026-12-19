"""Frozen-schema Platt baseline using separate train and test files, without old artifacts."""
import argparse
import hashlib
import json
import time
from pathlib import Path

if __package__:
    from . import run_paradigm_comparison as bench
else:
    import run_paradigm_comparison as bench

from flashdecide_evo.runner.scheduled_d3 import ScheduledD3Backend
from flashdecide_evo.data import (
    assert_zero_leakage, deduplicate_by_normalized_text, normalized_text_hash,
)


def adjust_prior(p, source, target):
    """Change prior odds while holding class-conditional likelihoods fixed."""
    if not 0 < source < 1 or not 0 < target < 1 or not 0 <= p <= 1:
        raise ValueError("Invalid posterior or prior")
    pos = p * target * (1 - source)
    neg = (1 - p) * source * (1 - target)
    return pos / (pos + neg)


def prepare(train, test, pool_size, seed):
    """Reserve every test row. Check overlap before and after pool sampling."""
    ids = {x.sample_id for x in test}
    if len(ids) != len(test) or not test:
        raise ValueError("Expected nonempty official test with unique IDs")
    texts = {normalized_text_hash(x.text) for x in test}
    filtered = [
        x for x in train if x.sample_id not in ids and normalized_text_hash(x.text) not in texts
    ]
    clean = deduplicate_by_normalized_text(filtered)
    unique = deduplicate_by_normalized_text(test)
    assert_zero_leakage(clean, unique)
    pool = bench.StratifiedPoolManager(seed=seed).build_pool(clean, pool_size=pool_size)
    if len(pool) != pool_size or len({x.is_positive for x in pool}) != 2:
        raise ValueError("Insufficient training samples or labels")
    assert_zero_leakage(pool, unique)
    return pool, unique, {
        "train": len(train), "train_overlap_removed": len(train) - len(filtered),
        "train_duplicates_removed": len(filtered) - len(clean), "eligible": len(clean),
        "eligible_positive": sum(x.is_positive for x in clean),
        "pool": len(pool), "pool_positive": sum(x.is_positive for x in pool),
        "test": len(test), "test_unique_texts": len(unique),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", required=True)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--test", required=True, type=Path)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--pool-size", type=int, default=160)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--train-prior", action="store_true",
                        help="Report extra estimators using prevalence in all eligible train labels")
    parser.add_argument("--length-bucketing", action="store_true")
    parser.add_argument("--json-out", required=True, type=Path)
    args = parser.parse_args()
    pack = bench.load_domain_pack(args.pack)
    loader = bench.JevBenchJsonlLoader(bench.JevBenchTaskSpec(
        positive_labels=tuple(pack["positive_labels"]), state_fields=tuple(pack["state_fields"])
    ))
    test = loader.load(args.test)
    pool, unique, counts = prepare(loader.load(args.train), test, args.pool_size, args.seed)
    print(counts, flush=True)
    schema = bench.TypedOptionSchema.from_dict(pack["initial_schema"])
    model = ScheduledD3Backend(args.model_path, device="cuda", batch_size=args.batch_size,
                               length_bucketing=args.length_bucketing)
    pool_eval = model.evaluate_schema(schema, pool)
    tau = bench.ImportanceWeightedFBetaCalibrator(target_prior=float(pack["eval_prior"])).select_threshold(
        pool, pool_eval
    )
    transform, slope, bias = bench._platt(
        [pool_eval.per_sample[x.sample_id].target_prob for x in pool], [x.is_positive for x in pool]
    )
    if args.train_prior:
        source = counts["pool_positive"] / counts["pool"]
        target = counts["eligible_positive"] / counts["eligible"]
        shifted_tau = bench.ImportanceWeightedFBetaCalibrator(target_prior=target).select_threshold(
            pool, pool_eval
        )
    start = time.perf_counter()
    scores = model.evaluate_schema(schema, test).per_sample
    test_s = time.perf_counter() - start
    output = {
        "length_bucketing": args.length_bucketing, "test_s": test_s,
        "pack": pack["pack_id"], "schema": schema.content_fingerprint(),
        "seed": args.seed, "batch_size": args.batch_size, "checkpoint": Path(args.model_path).name,
        "files_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.train, args.test)},
        "counts": counts, "slope": slope, "bias": bias, "eval_prior": pack["eval_prior"]
    }
    for name, group in (("official", test), ("first_per_text", unique)):
        probs = [scores[x.sample_id].target_prob for x in group]
        labels = [x.is_positive for x in group]
        calibrated = list(map(transform, probs))
        output[name] = {
            "positive": sum(labels),
            "raw": bench._metrics(probs, labels, tau),
            "platt": bench._metrics(calibrated, labels, transform(tau)),
            "changed_predictions": sum((p > tau) != (c > transform(tau)) for p, c in zip(probs, calibrated)),
        }
        if args.train_prior:
            corrected = [adjust_prior(p, source, target) for p in calibrated]
            output["train_prior"] = target
            output[name]["prior_only"] = bench._metrics(
                corrected, labels, adjust_prior(transform(tau), source, target)
            )
            output[name]["prior_and_threshold"] = bench._metrics(
                corrected, labels, adjust_prior(transform(shifted_tau), source, target)
            )
    args.json_out.write_text(json.dumps(output, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
