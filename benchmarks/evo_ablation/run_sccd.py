"""Post-disjoint SCCD evaluation of frozen precision-constrained decisions."""
import argparse
import hashlib
import json
import random
import tempfile
from pathlib import Path
from statistics import NormalDist

from flashdecide_evo.data import StratifiedPoolManager
from flashdecide_evo.runner.clauses import ClauseReflection
from flashdecide_evo.runner.engine import EvolutionRunner
from flashdecide_evo.runner.precision import measure, select
from flashdecide_evo.runner.scheduled_d3 import ScheduledD3Backend
from flashdecide_evo.runner.search import SearchConfig
from flashdecide_evo.runner.wal import JsonlWalStore
from flashdecide_protocol import TypedOptionSchema
if __package__:
    from .sparse_precision import scenarios
    from .sccd import load_sccd, infer, group_id
    from .reliability import split_fingerprint
else:
    from sparse_precision import scenarios
    from sccd import load_sccd, infer, group_id
    from reliability import split_fingerprint


class ByPost(StratifiedPoolManager):
    def stratified_val_folds(self, samples, *, num_folds):
        # Only used by edit screening. Assign whole posts to the same fold.
        groups = {}
        for row in samples:
            groups.setdefault(row.metadata["post"], []).append(row)
        if len(groups) < num_folds:
            raise ValueError("Too few distinct posts for grouped screening")
        folds = [[] for _ in range(num_folds)]
        for key in sorted(groups, key=lambda k: (-len(groups[k]), group_id(k, self.seed))):
            min(folds, key=len).extend(groups[key])
        return tuple(map(tuple, folds))


def cluster_interval(samples, scores, tau, draws=2000):
    """Percentile intervals resampling test posts, conditional on a frozen decision."""
    counts = {}
    for sample, score in zip(samples, scores):
        group = counts.setdefault(sample.metadata["post"], [0, 0, 0])
        group[0] += int(sample.is_positive and score > tau)
        group[1] += int(score > tau)
        group[2] += int(sample.is_positive)
    groups = list(counts.values())
    rng = random.Random(425)
    precisions, recalls = [], []
    for _ in range(draws):
        tp, called, positives = map(sum, zip(*rng.choices(groups, k=len(groups))))
        if called:
            precisions.append(tp / called)
        if positives:
            recalls.append(tp / positives)

    def interval(values):
        values.sort()
        return [values[int(q*(len(values)-1))] for q in (.025, .975)] if values else None

    return {"precision": interval(precisions), "recall": interval(recalls),
            "draws": draws, "valid_precision": len(precisions), "valid_recall": len(recalls)}


def evaluate(splits, scores, floor):
    labels = {k: [s.is_positive for s in getattr(splits, k)] for k in scores}
    report = {}
    for name, z in (("empirical", 0.0), ("wilson90", NormalDist().inv_cdf(.90))):
        tau = select(scores["pool"], labels["pool"], floor, z=z)
        row = {k: measure(scores[k], labels[k], tau, floor) for k in scores}
        row.update(threshold=tau, feasible=tau < 1)
        row["post_bootstrap_95"] = cluster_interval(splits.test, scores["test"], tau)
        for field, value in (("expression", "Implicit"), ("expression", "Explicit"), ("sarcasm", "Yes")):
            pos = [p for s, p in zip(splits.test, scores["test"])
                   if s.is_positive and s.metadata[field] == value]
            hits = sum(p > tau for p in pos)
            row["test_" + (value if field == "expression" else "sarcasm")] = {
                "hits": hits, "positive": len(pos), "recall": hits / len(pos) if pos else None}
        report[name] = row
    return report


def experiment(args, model, splits, stats, pack, base, cached=None):
    selected = base
    policy = {"seed": args.seed, "precision_floor": args.floor, "rounds": args.rounds,
              "batch_size": args.batch_size, "context": args.context, "checkpoint": Path(args.model_path).name,
              "source_sha256": {name: hashlib.sha256((args.data / name).read_bytes()).hexdigest()
                                for name in ("comments.csv", "posts.csv")},
              "split": split_fingerprint(splits), "schema": base.content_fingerprint(),
              "dataset": stats, "pack": pack["pack_id"]}
    if args.rounds:
        cfg = SearchConfig(seed=args.seed, precision_floor=args.floor, search_width=4,
                           target_prevalence=getattr(args, "target_prevalence", None),
                           pool_size=len(splits.pool), anchor_size=len(splits.anchor), max_rounds=args.rounds,
                           enable_crossover=False, enable_pareto_archive=False, max_constraint_retries=0,
                           enable_post_temp_recalibration=False, system2_cascade_budget=0)
        with tempfile.TemporaryDirectory() as tmp:
            wal = JsonlWalStore(Path(tmp) / "run.jsonl")
            engine = EvolutionRunner(cfg, splits=splits, initial_schema=base, decision_backend=model,
                                     reflection_backend=ClauseReflection(base, pack["clauses"], wal),
                                     pool_manager=ByPost(seed=args.seed), wal=wal)
            artifact = engine.run()
            selected = artifact.schema
            policy["search"] = {"edits": [r.payload["clause_edits"] for r in wal.load()
                                         if r.stage == "step4_revision"],
                                "screen": [r.payload["search_trace"] for r in wal.load()
                                           if r.stage == "step4_revision"],
                                "outcomes": [r.payload["reason"] for r in wal.load() if r.stage == "outcome"],
                                "descriptions": dict(selected.option_descriptions),
                                "validation": artifact.config_snapshot["validation"]}
            print(policy["search"]["outcomes"], flush=True)
    # No test scores are consulted before the final schema is frozen.
    if cached is not None:
        if cached["split"] != policy["split"] or cached["schema"] != policy["schema"]:
            raise ValueError("Unexpected cached split or prompt")
        baseline = {k: cached[k] for k in ("pool", "val", "test")}
    else:
        baseline = {k: infer(model, base, getattr(splits, k)) for k in ("pool", "val", "test")}
    policy["initial"] = evaluate(splits, baseline, args.floor)
    policy["initial_sparse"] = scenarios(splits, baseline, args.floor)
    target = getattr(args, "target_prevalence", None)
    final = baseline
    if selected.content_fingerprint() != base.content_fingerprint():
        final = {k: infer(model, selected, getattr(splits, k)) for k in baseline}
        policy["selected"] = evaluate(splits, final, args.floor)
    else:
        policy["selected"] = policy["initial"]
    if target is not None:
        policy["selection_target"] = scenarios(splits, final, args.floor, (target,))[0]
    return policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--pack", default="domain_packs/sccd_cn.json")
    parser.add_argument("--context", action="store_true")
    parser.add_argument("--target-prevalence", type=float, help="Use this positive rate during search")
    parser.add_argument("--floor", type=float, default=.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--sizes", type=int, nargs=3, default=(240, 60, 1500))
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args()
    splits, stats = load_sccd(args.data, seed=args.seed, sizes=args.sizes, context=args.context)
    pack = json.loads(Path(args.pack).read_text())
    base = TypedOptionSchema.from_dict(pack["initial_schema"])
    model = ScheduledD3Backend(args.model_path, batch_size=args.batch_size)
    report = experiment(args, model, splits, stats, pack, base)
    args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    point = report.get("selection_target", report["selected"]["empirical"])
    print(point["test"])


if __name__ == "__main__":
    main()
