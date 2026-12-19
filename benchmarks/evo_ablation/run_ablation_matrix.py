#!/usr/bin/env python3
"""Track 4: configurable ablation matrix (Chapter 3, 8 rows).

Runs the ``EvolutionRunner`` under progressively enriched configurations —
each row toggles exactly one enhancement on top of the previous one,
degenerating cleanly to the patent baseline (row 1). Data comes from a
domain pack + JevBench JSONL, or from a seeded synthetic generator when
``--synthetic`` is given (domain-agnostic vocabulary).

Output: per-row (rounds executed, accepted rounds, final val F1, mean fold
AUROC, archive size) as a fixed-width table + optional JSON.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "packages/flashdecide-protocol/src"))
sys.path.insert(0, str(REPO_ROOT / "packages/flashdecide-evo/src"))

from flashdecide_protocol import LabeledSample, TypedOptionSchema  # noqa: E402

from flashdecide_evo.backends.mock_backend import DeterministicMockDecisionBackend  # noqa: E402
from flashdecide_evo.backends.openai_reflection_backend import (  # noqa: E402
    DeterministicMockReflectionBackend,
)
from flashdecide_evo.config import EvolutionConfig  # noqa: E402
from flashdecide_evo.data.pool import StratifiedPoolManager  # noqa: E402
from flashdecide_evo.runner.cli import load_domain_pack  # noqa: E402
from flashdecide_evo.runner.engine import EvolutionRunner  # noqa: E402
from flashdecide_evo.runner.wal import JsonlWalStore  # noqa: E402


ABLATION_ROWS = [
    # (label, overrides vs patent baseline)
    ("1_patent_baseline", {}),
    ("2_+stubbornness_decay", {"stubborn_decay_lambda": 0.6}),
    ("3_+semantic_clusters", {"stubborn_decay_lambda": 0.6, "num_semantic_clusters": 4}),
    (
        "4_+dual_trust_region",
        {
            "stubborn_decay_lambda": 0.6,
            "num_semantic_clusters": 4,
            "max_edit_distance_ratio": 0.25,
            "max_anchor_kl": 0.15,
            "max_anchor_flip_rate": 0.10,
        },
    ),
    (
        "5_+pareto_archive",
        {
            "stubborn_decay_lambda": 0.6,
            "num_semantic_clusters": 4,
            "max_edit_distance_ratio": 0.25,
            "max_anchor_kl": 0.15,
            "max_anchor_flip_rate": 0.10,
            "enable_pareto_archive": True,
        },
    ),
    (
        "6_+complementary_crossover",
        {
            "stubborn_decay_lambda": 0.6,
            "num_semantic_clusters": 4,
            "max_edit_distance_ratio": 0.25,
            "max_anchor_kl": 0.15,
            "max_anchor_flip_rate": 0.10,
            "enable_pareto_archive": True,
            "enable_crossover": True,
        },
    ),
    (
        "7_+prior_shift_and_temp",
        {
            "stubborn_decay_lambda": 0.6,
            "num_semantic_clusters": 4,
            "max_edit_distance_ratio": 0.25,
            "max_anchor_kl": 0.15,
            "max_anchor_flip_rate": 0.10,
            "enable_pareto_archive": True,
            "enable_crossover": True,
            "prod_prior": 0.005,
            "enable_post_temp_recalibration": True,
        },
    ),
    (
        "8_full_thesis",
        {
            "stubborn_decay_lambda": 0.6,
            "num_semantic_clusters": 4,
            "max_edit_distance_ratio": 0.25,
            "max_anchor_kl": 0.15,
            "max_anchor_flip_rate": 0.10,
            "enable_pareto_archive": True,
            "enable_crossover": True,
            "prod_prior": 0.005,
            "enable_post_temp_recalibration": True,
            "system2_cascade_budget": 0.01,
        },
    ),
]


def _synthetic_dataset(n: int, seed: int):
    """Domain-agnostic synthetic pool with learnable keyword signal."""
    rng = random.Random(seed)
    pos_vocab = ["alpha", "beacon", "cascade", "delta", "ember", "flint"]
    neg_vocab = ["gale", "harbor", "indigo", "jade", "kelp", "lumen"]
    samples = []
    for i in range(n):
        positive = rng.random() < 0.5
        vocab = pos_vocab if positive else neg_vocab
        words = [rng.choice(vocab) for _ in range(rng.randint(6, 14))]
        if rng.random() < 0.15:  # label noise
            positive = not positive
        samples.append(
            LabeledSample(
                sample_id=f"syn-{i:04d}",
                text=" ".join(words),
                label="positive" if positive else "negative",
                is_positive=positive,
            )
        )
    schema = TypedOptionSchema.from_dict(
        {
            "schema_id": "synthetic_ablation",
            "version": 0,
            "task_instruction": "Classify the input by its dominant vocabulary family.",
            "option_keys": ["positive", "negative"],
            "option_weights": {"positive": 1.0, "negative": 0.0},
            "option_descriptions": {
                "positive": "alpha beacon cascade delta ember flint",
                "negative": "gale harbor indigo jade kelp lumen",
            },
            "readout": {"mode": "answer_code", "answer_codes": {"positive": "A", "negative": "B"}, "template_id": "chatml_decision_v1"},
        }
    )
    return samples, schema


def run_matrix(
    *,
    samples,
    schema: TypedOptionSchema,
    seed: int = 42,
    max_rounds: int = 6,
    pool_size: int = 120,
    anchor_size: int = 32,
    workdir: Path | None = None,
):
    workdir = workdir or Path(tempfile.mkdtemp(prefix="evo_ablation_"))
    rows = []
    for label, overrides in ABLATION_ROWS:
        base = EvolutionConfig.patent_baseline(seed=seed, max_rounds=max_rounds)
        config = type(base)(**{**base.__dict__, **overrides})
        manager = StratifiedPoolManager(seed=config.seed)
        splits = manager.split_dataset(
            samples,
            round_idx=0,
            pool_size=min(pool_size, max(8, len(samples) // 2)),
            anchor_size=anchor_size,
            num_val_folds=config.num_val_folds,
            test_fraction=0.2,
        )
        wal_path = workdir / f"{label}.wal"
        wal_path.unlink(missing_ok=True)
        runner = EvolutionRunner(
            config,
            splits=splits,
            initial_schema=schema,
            decision_backend=DeterministicMockDecisionBackend(),
            reflection_backend=DeterministicMockReflectionBackend(),
            wal=JsonlWalStore(wal_path),
            pool_manager=manager,
        )
        artifact = runner.run()
        rows.append(
            {
                "label": label,
                "rounds": artifact.rounds_run,
                "accepted": len(artifact.accepted_rounds),
                "val_f1": round(artifact.val_f1, 4),
                "mean_fold_auroc": round(sum(artifact.fold_aurocs) / max(1, len(artifact.fold_aurocs)), 4),
                "threshold": round(artifact.threshold, 4),
                "archive_size": len(runner.archive) if runner.archive else 0,
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", default=None, help="domain pack JSON (omit with --synthetic)")
    parser.add_argument("--data", default=None, help="JevBench JSONL")
    parser.add_argument("--synthetic", action="store_true", help="use the seeded synthetic dataset")
    parser.add_argument("--synthetic-size", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rounds", type=int, default=6)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    if args.synthetic or not (args.pack and args.data):
        samples, schema = _synthetic_dataset(args.synthetic_size, args.seed)
    else:
        from flashdecide_evo.data.domain_loader import JevBenchJsonlLoader, JevBenchTaskSpec

        pack = load_domain_pack(args.pack)
        loader = JevBenchJsonlLoader(
            JevBenchTaskSpec(
                positive_labels=tuple(pack.get("positive_labels", ())),
                state_fields=tuple(pack.get("state_fields", ())),
            )
        )
        samples, _ = loader.load_with_schema(args.data)
        schema = TypedOptionSchema.from_dict(pack["initial_schema"])

    rows = run_matrix(
        samples=samples, schema=schema, seed=args.seed, max_rounds=args.max_rounds
    )
    header = f"{'row':<28} {'rounds':>7} {'accept':>7} {'val_f1':>8} {'AUROC':>7} {'tau':>7} {'arch':>5}"
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['label']:<28} {row['rounds']:>7} {row['accepted']:>7} "
            f"{row['val_f1']:>8.4f} {row['mean_fold_auroc']:>7.4f} {row['threshold']:>7.4f} {row['archive_size']:>5}"
        )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rows, indent=2))
        print(f"\nWrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
