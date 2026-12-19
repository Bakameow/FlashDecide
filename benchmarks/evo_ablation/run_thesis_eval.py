#!/usr/bin/env python3
"""Thesis benchmark harness: Zero-Shot vs Few-Shot ICL vs Patent Baseline vs Full Thesis.

Evaluates every method on the **exact same strictly held-out ``test`` split**
(zero leakage — ``test`` is never used for prompt selection, threshold tuning,
temperature fitting, or few-shot demonstration sampling). Reports:

- Classification & ranking quality: ``test_f1``, ``test_precision``,
  ``test_recall``, ``test_fpr``, ``test_auroc``, ``test_ece``, ``test_brier``;
- Adaptation & inference cost: System 2 calls / prompt+completion tokens /
  wall-clock adaptation time / System 1 average ms per test sample;
- Production-prior calibration diagnostics: ``prod_tau``, ``cascade_band``,
  ``temp_alpha``.
"""

from __future__ import annotations

if __package__:
    from .reliability import mean_score_ece, split_fingerprint
else:
    from reliability import mean_score_ece, split_fingerprint

import argparse
import json
import os
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "packages/flashdecide-protocol/src"))
sys.path.insert(0, str(REPO_ROOT / "packages/flashdecide-evo/src"))

from flashdecide_evo.backends import (  # noqa: E402
    DeterministicMockDecisionBackend,
    DeterministicMockReflectionBackend,
    OpenAICompatReflectionBackend,
)
from flashdecide_evo.calibration import ImportanceWeightedFBetaCalibrator  # noqa: E402
from flashdecide_evo.config import EvolutionConfig  # noqa: E402
from flashdecide_evo.data import (  # noqa: E402
    JevBenchJsonlLoader,
    JevBenchTaskSpec,
    StratifiedPoolManager,
    deterministic_order,
)
from flashdecide_evo.pareto.metrics import (  # noqa: E402
    expected_calibration_error,
    f_beta,
    precision_recall_fpr,
    tie_aware_auroc,
)
from flashdecide_evo.runner.cli import load_domain_pack  # noqa: E402
from flashdecide_evo.runner.search import SearchConfig
from flashdecide_evo.runner.engine import EvolutionRunner  # noqa: E402
from flashdecide_evo.runner.wal import JsonlWalStore  # noqa: E402
from flashdecide_protocol import (  # noqa: E402
    BatchEvaluationResult,
    DecisionBackend,
    LabeledSample,
    TypedOptionSchema,
)


def _evaluate_test_metrics(
    backend: DecisionBackend,
    schema: TypedOptionSchema,
    pool_samples: Sequence[LabeledSample],
    test_samples: Sequence[LabeledSample],
    *,
    eval_prior: float = 0.5,
    beta: float = 1.0,
) -> Dict[str, Any]:
    pool_eval = backend.evaluate_schema(schema, pool_samples)
    tau = ImportanceWeightedFBetaCalibrator(target_prior=eval_prior, beta=beta).select_threshold(
        pool_samples, pool_eval
    )
    t0 = time.perf_counter()
    test_eval: BatchEvaluationResult = backend.evaluate_schema(schema, test_samples)
    infer_s = time.perf_counter() - t0

    probs: List[float] = []
    labels: List[bool] = []
    preds: List[bool] = []
    for s in test_samples:
        res = test_eval.per_sample.get(s.sample_id)
        if res is None:
            continue
        p = float(res.target_prob)
        probs.append(p)
        labels.append(bool(s.is_positive))
        preds.append(p > tau)

    prec, rec, fpr = precision_recall_fpr(labels, preds)
    f1 = f_beta(prec, rec, beta=beta)
    has_both = any(labels) and any(not y for y in labels)
    auroc = tie_aware_auroc(probs, labels) if has_both else 0.5
    ece = mean_score_ece(probs, labels)
    brier = sum((p - (1.0 if y else 0.0)) ** 2 for p, y in zip(probs, labels)) / max(1, len(probs))
    return {
        "eval_tau": round(tau, 4),
        "test_f1": round(f1, 4),
        "test_precision": round(prec, 4),
        "test_recall": round(rec, 4),
        "test_fpr": round(fpr, 4),
        "test_auroc": round(auroc, 4),
        "test_ece": round(ece, 4),
        "legacy_ece_midpoint": round(expected_calibration_error(probs, labels), 4),
        "test_brier": round(brier, 4),
        "infer_ms_per_sample": round(1000.0 * infer_s / max(1, len(test_samples)), 2),
        "n_test": len(labels),
    }


def _build_few_shot_schema(
    base_schema: TypedOptionSchema,
    pool_samples: Sequence[LabeledSample],
    *,
    k: int,
    seed: int,
    max_chars: int = 180,
) -> TypedOptionSchema:
    """Balanced K-shot ICL schema using ONLY ``splits.pool`` demonstrations."""
    if k <= 0:
        return base_schema
    ordered = deterministic_order(pool_samples, seed, "few_shot_icl")
    positives = [s for s in ordered if s.is_positive]
    negatives = [s for s in ordered if not s.is_positive]
    half = max(1, k // 2)
    chosen: List[LabeledSample] = []
    for i in range(max(half, k - half)):
        if i < len(positives) and len(chosen) < k:
            chosen.append(positives[i])
        if i < len(negatives) and len(chosen) < k:
            chosen.append(negatives[i])
    demo_lines = []
    for idx, s in enumerate(chosen, start=1):
        snippet = " ".join((s.text or "").split())[:max_chars]
        demo_lines.append(f"Example {idx}: {snippet} -> {s.label}")
    icl_instruction = (
        base_schema.task_instruction.strip()
        + "\n\nReference examples:\n"
        + "\n".join(demo_lines)
    )
    return base_schema.with_revision(task_instruction=icl_instruction)


def _balanced_subset(
    samples: Sequence[LabeledSample], *, max_total: int, seed: int
) -> List[LabeledSample]:
    if max_total <= 0 or len(samples) <= max_total:
        return list(samples)
    ordered = deterministic_order(samples, seed, "thesis_subset")
    pos = [s for s in ordered if s.is_positive]
    neg = [s for s in ordered if not s.is_positive]
    half = max_total // 2
    take_pos = min(len(pos), half)
    take_neg = min(len(neg), max_total - take_pos)
    if take_pos + take_neg < max_total:
        take_pos = min(len(pos), max_total - take_neg)
    return pos[:take_pos] + neg[:take_neg]


def _make_reflection(args: argparse.Namespace):
    if args.reflection == "mock":
        return DeterministicMockReflectionBackend()
    api_key = os.environ.get(args.api_key_env) or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            f"Reflection backend 'openai' requires API key in env var {args.api_key_env!r} or OPENAI_API_KEY."
        )
    return OpenAICompatReflectionBackend(
        args.openai_base_url,
        model=args.openai_model,
        api_key=api_key,
        timeout=120.0,
        max_attempts=2,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--backend", default="mock", choices=["mock", "local"])
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--reflection", default="mock", choices=["mock", "openai"])
    parser.add_argument("--openai-base-url", default="https://api.deepseek.com")
    parser.add_argument("--openai-model", default="deepseek-chat")
    parser.add_argument("--api-key-env", default="ANTHROPIC_AUTH_TOKEN")
    parser.add_argument("--max-samples", type=int, default=240)
    parser.add_argument("--test-fraction", type=float, default=0.25)
    parser.add_argument("--pool-size", type=int, default=80)
    parser.add_argument("--batch-size-evo", type=int, default=24)
    parser.add_argument("--anchor-size", type=int, default=24)
    parser.add_argument("--max-rounds", type=int, default=4)
    parser.add_argument("--few-shot-k", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-edit-abs", type=int, default=None)
    parser.add_argument("--max-edit-ratio", type=float, default=None)
    parser.add_argument("--max-anchor-kl", type=float, default=None)
    parser.add_argument("--early-stop-patience", type=int, default=None)
    parser.add_argument("--search-width", type=int, default=0, help="Add bounded text search as an extra row")
    parser.add_argument("--max-pool-fpr", type=float, default=1.0)
    parser.add_argument("--length-bucketing", action="store_true")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    if not args.search_width and args.max_pool_fpr != 1.0:
        parser.error("--max-pool-fpr requires --search-width")
    pack = load_domain_pack(args.pack)
    loader = JevBenchJsonlLoader(
        JevBenchTaskSpec(
            positive_labels=tuple(pack.get("positive_labels", ())),
            state_fields=tuple(pack.get("state_fields", ())),
            instruction=pack.get("task_instruction"),
            schema_id=str(pack["initial_schema"].get("schema_id", "pack_schema")),
        )
    )
    all_samples, _ = loader.load_with_schema(args.data)
    subset = _balanced_subset(all_samples, max_total=args.max_samples, seed=args.seed)
    base_schema = TypedOptionSchema.from_dict(pack["initial_schema"])

    manager = StratifiedPoolManager(seed=args.seed)
    splits = manager.split_dataset(
        subset,
        round_idx=0,
        pool_size=min(args.pool_size, max(8, len(subset) // 2)),
        anchor_size=min(args.anchor_size, max(4, len(subset) // 8)),
        num_val_folds=3,
        test_fraction=args.test_fraction,
    )
    splits.assert_hygiene()
    print(
        f"Dataset={pack['pack_id']} | pool={len(splits.pool)} anchor={len(splits.anchor)} "
        f"val={len(splits.val)} test={len(splits.test)} (eval_prior={pack.get('eval_prior', 0.5)}, prod_prior={pack.get('prod_prior', 0.005)})"
    )

    if args.backend == "mock":
        backend: DecisionBackend = DeterministicMockDecisionBackend()
    else:
        from flashdecide_evo.runner.scheduled_d3 import ScheduledD3Backend

        if not args.model_path:
            raise ValueError("--model-path required for --backend local")
        backend = ScheduledD3Backend(
            args.model_path, device=args.device, batch_size=args.batch_size,
            length_bucketing=args.length_bucketing,
        )

    eval_prior = float(pack.get("eval_prior", 0.5))
    prod_prior = float(pack.get("prod_prior", 0.005))
    results: List[Dict[str, Any]] = []

    # 1. Zero-shot
    t0 = time.perf_counter()
    zs_metrics = _evaluate_test_metrics(
        backend, base_schema, splits.pool, splits.test, eval_prior=eval_prior
    )
    results.append(
        {
            "method": "zero_shot",
            **zs_metrics,
            "adapt_time_s": round(time.perf_counter() - t0, 2),
            "s2_calls": 0,
            "s2_total_tokens": 0,
            "accepted_rounds": 0,
        }
    )

    # 2. Few-shot ICL (same pool budget)
    icl_schema = _build_few_shot_schema(
        base_schema, splits.pool, k=args.few_shot_k, seed=args.seed
    )
    t0 = time.perf_counter()
    icl_metrics = _evaluate_test_metrics(
        backend, icl_schema, splits.pool, splits.test, eval_prior=eval_prior
    )
    results.append(
        {
            "method": f"few_shot_{args.few_shot_k}shot",
            **icl_metrics,
            "adapt_time_s": round(time.perf_counter() - t0, 2),
            "s2_calls": 0,
            "s2_total_tokens": 0,
            "accepted_rounds": 0,
        }
    )

    # 3 & 4. Patent baseline & Full thesis
    methods = [
        ("patent_baseline", EvolutionConfig.patent_baseline(seed=args.seed, max_rounds=args.max_rounds)),
        ("full_thesis", EvolutionConfig.full_thesis(seed=args.seed)),
    ]
    if args.search_width:
        methods.append(("search_thesis", SearchConfig(
            seed=args.seed, search_width=args.search_width, max_pool_fpr=args.max_pool_fpr
        )))
    def timing_key(schema):
        # The local evaluator caches raw logits independently of both temperatures.
        if args.backend == "local":
            schema = replace(schema, base_temperature=1.0, temp_scale_factor=1.0)
        return schema.content_fingerprint()

    timings = {timing_key(base_schema): zs_metrics["infer_ms_per_sample"],
               timing_key(icl_schema): icl_metrics["infer_ms_per_sample"]}
    for name, base_cfg in methods:
        cfg_kwargs = {
            **base_cfg.__dict__,
            "seed": args.seed,
            "max_rounds": args.max_rounds,
            "pool_size": len(splits.pool),
            "batch_size": min(args.batch_size_evo, len(splits.pool)),
            "anchor_size": len(splits.anchor),
            "eval_prior": eval_prior,
            "prod_prior": prod_prior,
        }
        if args.max_edit_abs is not None:
            cfg_kwargs["max_edit_distance_abs"] = args.max_edit_abs
        if args.max_edit_ratio is not None:
            cfg_kwargs["max_edit_distance_ratio"] = args.max_edit_ratio
        if args.max_anchor_kl is not None:
            cfg_kwargs["max_anchor_kl"] = args.max_anchor_kl
        if args.early_stop_patience is not None:
            cfg_kwargs["early_stop_patience"] = args.early_stop_patience
        cfg = type(base_cfg)(**cfg_kwargs)
        reflection = _make_reflection(args)
        with tempfile.TemporaryDirectory() as tmp:
            wal = JsonlWalStore(Path(tmp) / f"{name}.wal")
            runner = EvolutionRunner(
                cfg,
                splits=splits,
                initial_schema=base_schema,
                decision_backend=backend,
                reflection_backend=reflection,
                wal=wal,
                pool_manager=manager,
            )
            t0 = time.perf_counter()
            artifact = runner.run()
            adapt_s = time.perf_counter() - t0

        usage = reflection.usage_summary()
        metrics = _evaluate_test_metrics(
            backend, artifact.schema, splits.pool, splits.test, eval_prior=eval_prior
        )
        key = timing_key(artifact.schema)
        metrics["reused_timing"] = key in timings
        metrics["infer_ms_per_sample"] = timings.setdefault(key, metrics["infer_ms_per_sample"])
        metrics["config_snapshot"] = artifact.config_snapshot
        round_trace = [
            {
                "round": r.round_idx,
                "accepted": r.accepted,
                "reason": r.reason,
                "val_f1": round(r.val_f1, 4),
                "retries": r.retries_used,
                "crossover": r.crossover,
            }
            for r in runner.rounds
        ]
        print(
            f"[done] {name}: test_F1={metrics['test_f1']:.4f} AUROC={metrics['test_auroc']:.4f} "
            f"ECE={metrics['test_ece']:.4f} S2_calls={usage['calls']} S2_tok={usage['total_tokens']} "
            f"acc={len(artifact.accepted_rounds)}/{artifact.rounds_run} adapt_s={adapt_s:.1f} "
            f"trace={round_trace}",
            flush=True,
        )
        results.append(
            {
                "method": name,
                **metrics,
                "val_f1": round(artifact.val_f1, 4),
                "prod_tau": round(artifact.threshold, 4),
                "cascade_band": [round(x, 4) for x in artifact.cascade_band],
                "temp_alpha": round(artifact.temperature_alpha, 4),
                "adapt_time_s": round(adapt_s, 2),
                "s2_calls": usage["calls"],
                "s2_prompt_tokens": usage["prompt_tokens"],
                "s2_completion_tokens": usage["completion_tokens"],
                "s2_total_tokens": usage["total_tokens"],
                "accepted_rounds": len(artifact.accepted_rounds),
                "rounds_run": artifact.rounds_run,
                "round_trace": round_trace,
                "evolved_instruction": artifact.schema.task_instruction,
                "evolved_descriptions": dict(artifact.schema.option_descriptions),
            }
        )

    header = (
        f"{'method':<18} {'test_F1':>8} {'AUROC':>7} {'ECE':>7} {'Brier':>7} "
        f"{'adapt_s':>8} {'ms/imp':>7} {'S2_tok':>8} {'acc':>4}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for r in results:
        print(
            f"{r['method']:<18} {r['test_f1']:>8.4f} {r['test_auroc']:>7.4f} "
            f"{r['test_ece']:>7.4f} {r['test_brier']:>7.4f} {r['adapt_time_s']:>8.2f} "
            f"{r['infer_ms_per_sample']:>7.2f} {r['s2_total_tokens']:>8d} {r['accepted_rounds']:>4d}",
            flush=True,
        )

    split_id = split_fingerprint(splits)
    for row in results:
        row.update(backend=args.backend, reflection=args.reflection, seed=args.seed,
                   length_bucketing=args.length_bucketing, split_sha256=split_id)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
