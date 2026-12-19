"""Replay fixed proposals or search a local clause bank on a frozen decision backend."""
import argparse
import json
import tempfile
import time
from pathlib import Path

if __package__:
    from . import run_paradigm_comparison as bench
else:
    import run_paradigm_comparison as bench

from flashdecide_evo.config import EvolutionConfig
from flashdecide_evo.runner.engine import EvolutionRunner
from flashdecide_evo.runner.clauses import ClauseReflection
from flashdecide_evo.runner.scheduled_d3 import ScheduledD3Backend
from flashdecide_evo.runner.search import SearchConfig
from flashdecide_evo.runner.wal import JsonlWalStore
from flashdecide_protocol import RevisionProposal


class Replay:
    def __init__(self, proposals):
        self.proposals = proposals

    def diagnose_and_revise(self, current_schema, violation_pairs, batch_stats, retry_feedback=None):
        descriptions = self.proposals[batch_stats["round"]]
        return RevisionProposal((), current_schema.with_revision(option_descriptions=descriptions))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--pack", required=True)
    parser.add_argument("--data", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--proposals", type=Path)
    source.add_argument("--clause-rounds", type=int, help="Use pack clauses for local feedback-driven editing")
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    pack = bench.load_domain_pack(args.pack)
    loader = bench.JevBenchJsonlLoader(bench.JevBenchTaskSpec(
        positive_labels=tuple(pack["positive_labels"]), state_fields=tuple(pack["state_fields"])
    ))
    data = bench._balanced_subset(loader.load(args.data), 1000, args.seed)
    splits = bench.StratifiedPoolManager(seed=args.seed).split_dataset(
        data, pool_size=160, anchor_size=40, num_val_folds=3, test_fraction=0.4)
    splits.assert_hygiene()
    proposals = json.loads(args.proposals.read_text()) if args.proposals else None
    rounds = len(proposals) if args.proposals else args.clause_rounds
    if rounds < 1:
        parser.error("Expected at least one revision round")
    model = ScheduledD3Backend(args.model_path)
    base = bench.TypedOptionSchema.from_dict(pack["initial_schema"])
    results = {"seed": args.seed, "pack": pack["pack_id"], "split_sha256": bench.split_fingerprint(splits),
               "proposal_file": args.proposals.name if args.proposals else None, "max_rounds": rounds,
               "checkpoint": Path(args.model_path).name}
    selected = {"seed_schema": base}
    modes = (("whole", EvolutionConfig), ("search", SearchConfig)) if proposals else (("clauses", SearchConfig),)
    for mode, cfg in modes:
        config = cfg(seed=args.seed, pool_size=len(splits.pool), anchor_size=len(splits.anchor),
                     max_rounds=rounds, enable_pareto_archive=False, enable_crossover=False,
                     enable_post_temp_recalibration=False, max_constraint_retries=0,
                     eval_prior=pack["eval_prior"], prod_prior=pack["prod_prior"])
        with tempfile.TemporaryDirectory() as tmp:
            wal = JsonlWalStore(Path(tmp) / "replay.jsonl")
            reflection = Replay(proposals) if proposals else ClauseReflection(base, pack["clauses"], wal)
            engine = EvolutionRunner(config, splits=splits, initial_schema=base, decision_backend=model,
                                     reflection_backend=reflection, wal=wal)
            engine._ensure_baseline_initialized()
            results["seed_val_f1"] = engine._best_val_f1
            artifact = engine.run()
            results[mode] = {
                "selection_val_f1": artifact.val_f1,
                "accepted_rounds": artifact.accepted_rounds,
                "descriptions": dict(artifact.schema.option_descriptions),
                "rounds": [r.payload["reason"] for r in wal.load() if r.stage == "outcome"],
                "edits": [r.payload.get("clause_edits", {}) for r in wal.load() if r.stage == "step4_revision"],
                "validation": [r.payload.get("val_f1") for r in wal.load() if r.stage == "outcome"],
                "candidates": [r.payload["search_trace"] for r in wal.load() if r.stage == "step4_revision"],
            }
            selected[mode] = artifact.schema
            print(mode, results[mode], flush=True)

    # Freeze all decisions before measuring test metrics.
    results["test"] = {}
    for method, schema in selected.items():
        probs, tau, _ = bench._eval_d3_schema(model, schema, splits.pool, splits.test, pack["eval_prior"])
        results["test"][method] = bench._metrics(probs, [x.is_positive for x in splits.test], tau)

    if not proposals:
        args.json_out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
        print(results["test"])
        return

    # Compare the same fresh inputs across two batch orders and across temperatures.
    # Cache resets are only for isolated timing. Score by ID to catch order errors.
    samples = splits.pool
    warm = samples[:8]
    model.evaluate_schema(base, warm)

    def timed(bucket, temperature, clear):
        if clear:
            model._cache.clear()
        model.length_bucketing = bucket
        start = time.perf_counter()
        out = model.evaluate_schema(base.with_revision(temp_scale_factor=temperature), samples)
        elapsed = time.perf_counter() - start
        return elapsed, [out.per_sample[x.sample_id].target_prob for x in samples]

    ref_time, raw = timed(False, 1.0, True)
    bucket_time, bucket = timed(True, 1.0, True)
    cached_time, cached = timed(True, 1.5, False)
    # Stock evaluator bypasses ScheduledD3Backend's temperature reuse.
    ordered = sorted(samples, key=lambda x: len(x.text))
    start = time.perf_counter()
    fresh = bench.LocalD3TransformersBackend.evaluate_schema(
        model, base.with_revision(temp_scale_factor=1.5), ordered
    )
    fresh_time = time.perf_counter() - start
    fresh_probs = [fresh.per_sample[x.sample_id].target_prob for x in samples]
    results["timing"] = {
        "n": len(samples), "batch": model.batch_size, "original_s": ref_time, "bucket_s": bucket_time,
        "max_bucket_error": max(abs(a-b) for a, b in zip(raw, bucket)),
        "bucket_changed_at_seed_tau": sum((a > results["test"]["seed_schema"]["eval_tau"]) !=
                                           (b > results["test"]["seed_schema"]["eval_tau"])
                                           for a, b in zip(raw, bucket)),
        "retemperature_cached_s": cached_time, "retemperature_fresh_s": fresh_time,
        "max_temperature_error": max(abs(a-b) for a, b in zip(cached, fresh_probs)),
    }
    args.json_out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print(results["test"], results["timing"])


if __name__ == "__main__":
    main()
