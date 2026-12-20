"""Paired SCCD learning curves. Freeze every model before opening calibration labels."""

import json
import math
import tempfile
import time
from pathlib import Path

from flashdecide_evo.data import DatasetSplits
from flashdecide_evo.runner.clauses import ClauseReflection
from flashdecide_evo.runner.engine import EvolutionRunner
from flashdecide_evo.runner.precision import measure, select
from flashdecide_evo.runner.search import SearchConfig
from flashdecide_evo.runner.wal import JsonlWalStore
from flashdecide_protocol import (
    BatchEvaluationResult,
    BranchDecisionResult,
    TypedOptionSchema,
)

if __package__:
    from . import sccd_budget as data
    from .run_sccd import ByPost
else:
    import sccd_budget as data
    from run_sccd import ByPost


def screening_set(rows, scores, limit=320):
    """Keep a nested balanced core plus hard negatives mined from the rest."""
    if len(rows) <= limit:
        return tuple(rows)
    half = limit // 2
    pos = [s for s in rows if s.is_positive][:half]
    neg = [s for s in rows if not s.is_positive]
    n = half - half // 5
    picked = neg[:n] + sorted(neg[n:], key=lambda s: -scores[s.sample_id])[: half - n]
    return tuple(s for pair in zip(pos, picked) for s in pair)


def labels(rows):
    return [s.is_positive for s in rows]


def support(rows, scores, tau, metrics, rate):
    """Report post concentration and the impact of one more false positive."""
    tp_posts, fp_posts = set(), set()
    for row, score in zip(rows, scores):
        if score > tau:
            posts = tp_posts if row.is_positive else fp_posts
            posts.add(row.metadata.get("post", row.sample_id))
    metrics.update(tp_posts=len(tp_posts), fp_posts=len(fp_posts))
    metrics["ppv_one_more_fp"] = None
    if metrics["tn"] and metrics["tp"]:
        fpr = (metrics["fp"] + 1) / (metrics["fp"] + metrics["tn"])
        signal = rate * metrics["recall"]
        metrics["ppv_one_more_fp"] = signal / (signal + (1 - rate) * fpr)


def operating_points(cal_rows, cal_scores, test_rows, test_scores):
    # Only the calibration partition may set the deployed thresholds.
    points = []
    for rate in data.RATES:
        tau = select(cal_scores, labels(cal_rows), 0.80, target=rate)
        cal = measure(cal_scores, labels(cal_rows), tau, 0.80, target=rate)
        test = measure(test_scores, labels(test_rows), tau, 0.80, target=rate)
        support(test_rows, test_scores, tau, test, rate)
        points.append({"prior": rate, "threshold": tau, "cal": cal, "test": test})
    return points


def use_features(feats, head, temp):
    import torch

    logits = feats.float() @ head.float().T
    return torch.sigmoid(
        (logits[:, 0].double() - logits[:, 1].double()) / temp
    ).tolist()


class Memo:
    """Serve frozen-schema scores from the same hidden states as the probe."""

    def __init__(self, model, seed, lookup):
        self.model, self.seed, self.lookup = model, seed.content_fingerprint(), lookup

    def evaluate_schema(self, schema, samples):
        fingerprint = schema.content_fingerprint()
        if fingerprint != self.seed:
            return self.model.evaluate_schema(schema, samples)
        a, b = schema.option_keys
        result = {}
        for s in samples:
            p = self.lookup[s.sample_id]
            result[s.sample_id] = BranchDecisionResult(s.sample_id, {a: p, b: 1 - p}, p)
        return BatchEvaluationResult(schema_fingerprint=fingerprint, per_sample=result)


def evolve(budget, parts, base, pack, backend):
    train = parts["train"][: budget * 4 // 5]
    val = parts["val"][: budget // 5]
    pool = screening_set(train, backend.lookup)
    splits = DatasetSplits(pool=pool, anchor=pool[:40], val_folds=(val,), test=())
    splits.assert_hygiene()
    config = SearchConfig(
        seed=42,
        pool_size=len(pool),
        anchor_size=40,
        max_rounds=2,
        search_width=4,
        enable_pareto_archive=False,
        enable_crossover=False,
        enable_post_temp_recalibration=False,
        max_constraint_retries=0,
        system2_cascade_budget=0,
        precision_floor=0.8,
        target_prevalence=0.01,
    )
    with tempfile.TemporaryDirectory() as tmp:
        wal = JsonlWalStore(Path(tmp) / "run.jsonl")
        runner = EvolutionRunner(
            config,
            splits=splits,
            initial_schema=base,
            decision_backend=backend,
            reflection_backend=ClauseReflection(base, pack["clauses"], wal),
            pool_manager=ByPost(seed=42),
            wal=wal,
        )
        artifact = runner.run()
        records = wal.load()
    trace = {
        "screen_n": len(pool),
        "val_n": len(val),
        "train_n": len(train),
        "edits": [
            r.payload["clause_edits"] for r in records if r.stage == "step4_revision"
        ],
        "screens": [
            r.payload["search_trace"] for r in records if r.stage == "step4_revision"
        ],
        "outcomes": [r.payload["reason"] for r in records if r.stage == "outcome"],
        "schema": artifact.schema.content_fingerprint(),
        "descriptions": dict(artifact.schema.option_descriptions),
    }
    return artifact.schema, trace


def train_probe(x, rows, val_x, val, init):
    """Full-batch AdamW with a low-FPR validation criterion for checkpoint selection."""
    import torch
    from torch import nn

    torch.manual_seed(42)
    model = nn.Linear(x.shape[1], 1)
    with torch.no_grad():
        model.weight.copy_(init[None, :])
        model.bias.zero_()
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.05)
    y = torch.tensor(labels(rows), dtype=torch.float32)
    best, chosen = None, None
    path = []
    for step in range(1, 201):
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(model(x).flatten(), y)
        loss.backward()
        opt.step()
        if step not in (20, 50, 100, 200):
            continue
        with torch.no_grad():
            scores = model(val_x).flatten().tolist()
            # Threshold-free ordering on validation, never fit a cutoff on validation.
            positives = [p for p, s in zip(scores, val) if s.is_positive]
            negatives = sorted(
                (p for p, s in zip(scores, val) if not s.is_positive), reverse=True
            )
            top = negatives[: max(1, math.ceil(0.01 * len(negatives)))]
            rank = sum((p > n) + 0.5 * (p == n) for p in positives for n in top) / (
                len(positives) * len(top)
            )
            path.append([step, rank])
            if best is None or rank > best:
                best = rank
                chosen = (
                    model.weight.detach().clone(),
                    model.bias.detach().clone(),
                    step,
                )
    return chosen, path


def apply_probe(weights, x):
    import torch

    w, b, _ = weights
    logits = (x @ w.T + b).flatten().double()
    return torch.sigmoid(logits).tolist()


def atomic_write(path, report):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def main():
    import torch

    torch.set_num_threads(4)
    parser = data.arguments()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    parts = data.partition(args.data)
    pack = json.loads(args.pack.read_text())
    base = TypedOptionSchema.from_dict(pack["initial_schema"])
    checkpoint = Path(args.model_path).name
    model = data.ScheduledD3Backend(args.model_path, batch_size=args.batch)
    rt = model._d3_runtime
    head = rt.readout.float().cpu()
    if (
        tuple(base.option_keys) != ("CB", "Non-CB")
        or base.effective_temperature != 1.0
        or dict(base.option_weights) != {"CB": 1, "Non-CB": 0}
    ):
        raise ValueError("Expected the binary SCCD readout at unit schema temperature")

    def hidden(schema, name):
        return data.features(
            model, schema, parts[name], args.cache, checkpoint, args.batch
        )

    x = {k: hidden(base, k) for k in ("train", "val")}
    # Compare one matched batch with the packaged d3 decision path before sharing features.
    check = parts["train"][: args.batch]
    reference = model.evaluate_schema(base, check).per_sample
    delta = max(
        abs(reference[s.sample_id].target_prob - p)
        for s, p in zip(
            check, use_features(x["train"][: args.batch], head, rt.temperature)
        )
    )
    print("reference probability max deviation", delta, flush=True)
    if delta > 1e-5:
        raise ValueError("Cached hidden readout mismatch")
    initial_scores = {
        s.sample_id: p
        for k in x
        for s, p in zip(parts[k], use_features(x[k], head, rt.temperature))
    }
    backend = Memo(model, base, initial_scores)
    report = {
        "seed": 42,
        "checkpoint": checkpoint,
        "batch": args.batch,
        "selection_prior": 0.01,
        "readout_max_error": delta,
        "partitions": {
            k: {
                "n": len(v),
                "positive": sum(labels(v)),
                "posts": len({r.metadata["post"] for r in v}),
                "key": data.key_for(base, v, checkpoint, args.batch),
            }
            for k, v in parts.items()
        },
        "budgets": [],
    }
    probes, schemas = [], []
    for n in data.BUDGETS:
        a, b = n * 4 // 5, n // 5
        start = time.monotonic()
        w, path = train_probe(
            x["train"][:a],
            parts["train"][:a],
            x["val"][:b],
            parts["val"][:b],
            head[0] - head[1],
        )
        fit_seconds = time.monotonic() - start
        probes.append(w)
        start = time.monotonic()
        misses = len(model._cache)
        schema, trace = evolve(n, parts, base, pack, backend)
        trace.update(
            extra_model_rows=len(model._cache) - misses,
            incremental_seconds=time.monotonic() - start,
        )
        schemas.append(schema)
        report["budgets"].append(
            {
                "budget": n,
                "evolution": trace,
                "probe_seconds": fit_seconds,
                "probe_step": w[2],
                "validation_rank": path,
            }
        )
        print("frozen", n, trace["schema"], trace["outcomes"], w[2], flush=True)
        atomic_write(args.out, report)
    x.update({k: hidden(base, k) for k in ("cal", "test")})

    def assess(scores):
        return operating_points(
            parts["cal"], scores["cal"], parts["test"], scores["test"]
        )

    report["baseline"] = assess(
        {k: use_features(x[k], head, rt.temperature) for k in ("cal", "test")}
    )
    points = {base.content_fingerprint(): report["baseline"]}
    for row, w in zip(report["budgets"], probes):
        row["probe"] = assess({k: apply_probe(w, x[k]) for k in ("cal", "test")})
    atomic_write(args.out, report)
    for row, schema in zip(report["budgets"], schemas):
        key = schema.content_fingerprint()
        if key not in points:
            points[key] = assess(
                {
                    k: use_features(hidden(schema, k), head, rt.temperature)
                    for k in ("cal", "test")
                }
            )
        row["evolved"] = points[key]
        atomic_write(args.out, report)
    print("done", flush=True)


if __name__ == "__main__":
    main()
