"""Track 4 acceptance tests — WAL recovery, evolution loop, domain packs, CLI.

- end-to-end 3-round patent embodiment simulation: Round 1 accepted,
  Round 2 over-length revision retries then rolls back as a no-op,
  Round 3 accepted;
- simulated interruption after the Step-4 WAL record resumes WITHOUT
  re-calling System 2 and produces a bit-identical ``DeploymentArtifact``;
- zero domain strings inside ``packages/flashdecide-evo``;
- all five domain packs parse, round-trip, and satisfy the schema contract
  (hatexplain is 3-class multi-positive);
- CLI smoke on a synthetic dataset; full-thesis mode engages the Pareto
  archive and crossover; the ablation matrix runner executes all rows.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from flashdecide_evo.backends.mock_backend import DeterministicMockDecisionBackend
from flashdecide_evo.config import EvolutionConfig
from flashdecide_evo.data.pool import StratifiedPoolManager
from flashdecide_evo.runner.cli import load_domain_pack, main as cli_main
from flashdecide_evo.runner.engine import EvolutionRunner
from flashdecide_evo.runner.wal import JsonlWalStore, RoundRecord
from flashdecide_protocol import (
    LabeledSample,
    ReadoutBinding,
    ReadoutMode,
    ReflectionBackend,
    RevisionProposal,
    TypedOptionSchema,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _schema() -> TypedOptionSchema:
    # Deliberately family-blind initial schema (no signal vocabulary) so
    # revisions have measurable headroom on the validation F1.
    return TypedOptionSchema(
        schema_id="runner_t",
        version=0,
        task_instruction="Classify the input family.",
        option_keys=("positive", "negative"),
        option_weights={"positive": 1.0, "negative": 0.0},
        option_descriptions={
            "positive": "notable items worth attention",
            "negative": "routine everyday material",
        },
        readout=ReadoutBinding(mode=ReadoutMode.ANSWER_CODE),
    )


# Revision scripts: A-family vocabulary first, B family completed later.
_R0_DESC = {"positive": "alpha beacon cascade delta content", "negative": "routine everyday material"}
_R3_DESC = {"positive": "alpha beacon cascade delta ember flint content", "negative": "routine everyday material"}


def _dataset(n: int = 160, seed: int = 5, noise: float = 0.05):
    """Two positive subfamilies: A (alpha/beacon/cascade/delta) and B
    (ember/flint); negatives form a third family. The revision script
    covers the A family first (B still indistinguishable from negatives)
and completes with the B family, giving strictly increasing validation F1
across accepted rounds."""
    rng = random.Random(seed)
    a_vocab = ["alpha", "beacon", "cascade", "delta"]
    b_vocab = ["ember", "flint"]
    neg_vocab = ["gale", "harbor", "indigo", "jade", "kelp", "lumen"]
    samples = []
    for i in range(n):
        y = rng.random() < 0.5
        if y:
            if rng.random() < 0.3:  # B subfamily
                words = [rng.choice(b_vocab) for _ in range(rng.randint(6, 12))]
            else:  # A subfamily
                words = [rng.choice(a_vocab) for _ in range(rng.randint(6, 12))]
        else:
            words = [rng.choice(neg_vocab) for _ in range(rng.randint(6, 12))]
        if rng.random() < noise:
            y = not y
        # Unique neutral prefix keeps normalized texts distinct (the leakage
        # detector demands it) without touching the vocabulary families.
        text = f"case{i:04d} " + " ".join(words)
        samples.append(
            LabeledSample(f"d{i:04d}", text, "positive" if y else "negative", y)
        )
    return samples


def _splits_and_manager(config: EvolutionConfig, samples):
    manager = StratifiedPoolManager(seed=config.seed)
    return manager.split_dataset(
        samples, round_idx=0, pool_size=80, anchor_size=24, num_val_folds=3, test_fraction=0.2
    ), manager


class _ScriptedReflectionBackend(ReflectionBackend):
    """Round-scripted revisions keyed by round index.

    Plan entries are either ``"overlong"`` (an over-length revision that
    stays over-length on the diagnostic retry, exhausting the constraint
    chain) or an explicit positive-description string.
    """

    def __init__(self, plan: list) -> None:
        self.plan = list(plan)
        self.calls = 0
        self.crossover_calls = 0

    def _next(self, schema: TypedOptionSchema, round_idx: int) -> TypedOptionSchema:
        step = self.plan[min(round_idx, len(self.plan) - 1)]
        if step == "overlong":
            return schema.with_revision(
                option_descriptions={"positive": "Z" * 400, "negative": schema.option_descriptions["negative"]}
            )
        return schema.with_revision(
            option_descriptions={"positive": step, "negative": schema.option_descriptions["negative"]}
        )

    def diagnose_and_revise(self, current_schema, violation_pairs, batch_stats, retry_feedback=None):
        self.calls += 1
        return RevisionProposal(
            diagnoses=(),
            revised_schema=self._next(current_schema, int(batch_stats.get("round", 0))),
            rationale_summary="",
        )

    def crossover(self, parent_a, parent_b, parent_a_scores, parent_b_scores, retry_feedback=None):
        self.crossover_calls += 1
        return RevisionProposal(
            diagnoses=(),
            revised_schema=parent_a.with_revision(
                option_descriptions={
                    "positive": _R3_DESC["positive"],
                    "negative": parent_b.option_descriptions["negative"],
                }
            ),
        )


def _make_runner(config, samples, reflection, wal_path) -> EvolutionRunner:
    splits, manager = _splits_and_manager(config, samples)
    return EvolutionRunner(
        config,
        splits=splits,
        initial_schema=_schema(),
        decision_backend=DeterministicMockDecisionBackend(),
        reflection_backend=reflection,
        wal=JsonlWalStore(wal_path),
        pool_manager=manager,
    )


class TestEvolutionLoop(unittest.TestCase):
    def test_three_round_patent_embodiment(self) -> None:
        config = EvolutionConfig.patent_baseline(seed=3, max_rounds=3)
        config = type(config)(**{**config.__dict__, "early_stop_patience": 5})
        samples = _dataset(seed=5, noise=0.05)
        reflection = _ScriptedReflectionBackend([_R0_DESC["positive"], "overlong", _R3_DESC["positive"]])
        with tempfile.TemporaryDirectory() as tmp:
            runner = _make_runner(config, samples, reflection, Path(tmp) / "evo.wal")
            artifact = runner.run()

        reports = runner.rounds
        self.assertEqual(len(reports), 3)
        self.assertTrue(reports[0].accepted, reports[0].reason)
        self.assertFalse(reports[1].accepted)
        self.assertEqual(reports[1].reason, "constraint_rejection_rollback")
        self.assertEqual(reports[1].retries_used, 1)  # over-length retried once
        self.assertTrue(reports[2].accepted, reports[2].reason)
        self.assertEqual(len(artifact.accepted_rounds), 2)
        self.assertIn(0, artifact.accepted_rounds)
        self.assertIn(2, artifact.accepted_rounds)
        # Schema unchanged by the rolled-back round.
        self.assertNotEqual(artifact.schema.option_descriptions["positive"], _schema().option_descriptions["positive"])

    def test_wal_records_stages(self) -> None:
        config = EvolutionConfig.patent_baseline(seed=3, max_rounds=1)
        samples = _dataset(seed=5, noise=0.05)
        reflection = _ScriptedReflectionBackend([_R0_DESC["positive"]])
        with tempfile.TemporaryDirectory() as tmp:
            wal_path = Path(tmp) / "evo.wal"
            _make_runner(config, samples, reflection, wal_path).run()
            records = JsonlWalStore(wal_path).load()
        stages = [r.stage for r in records]
        self.assertIn("step4_revision", stages)
        self.assertIn("outcome", stages)
        step4 = next(r for r in records if r.stage == "step4_revision")
        self.assertIn("base_schema", step4.payload)
        self.assertIn("candidate_schema", step4.payload)
        self.assertIn("batch_ids", step4.payload)
        outcome = next(r for r in records if r.stage == "outcome")
        self.assertIsNotNone(outcome.payload.get("chosen_threshold"))
        self.assertIn("val_f1", outcome.payload)

    def test_round0_rejects_degrading_candidate_and_tracks_active_stubbornness(self) -> None:
        config = EvolutionConfig.patent_baseline(seed=3, max_rounds=1)
        config = type(config)(**{**config.__dict__, "stubborn_decay_lambda": 0.6})
        samples = _dataset(seed=5, noise=0.05)
        strong_initial = _schema().with_revision(option_descriptions=dict(_R3_DESC))
        # Candidate injects negative vocabulary ("gale harbor indigo") into positive option -> degrades F1
        degrading = _ScriptedReflectionBackend(["gale harbor indigo jade content"])
        splits, manager = _splits_and_manager(config, samples)
        with tempfile.TemporaryDirectory() as tmp:
            runner = EvolutionRunner(
                config,
                splits=splits,
                initial_schema=strong_initial,
                decision_backend=DeterministicMockDecisionBackend(),
                reflection_backend=degrading,
                wal=JsonlWalStore(Path(tmp) / "deg.wal"),
                pool_manager=manager,
            )
            artifact = runner.run()
        self.assertEqual(len(runner.rounds), 1)
        self.assertFalse(runner.rounds[0].accepted)
        self.assertEqual(runner.rounds[0].reason, "no_val_improvement_rollback")
        self.assertEqual(artifact.schema.content_fingerprint(), strong_initial.content_fingerprint())
        # Stubbornness updated ONLY on active selected violation pairs (<= 2 * top_k_pairs samples),
        # never across the entire O(N_+ * N_-) raw grid.
        self.assertLessEqual(len(runner.stubbornness.snapshot()), 2 * config.top_k_pairs)


class TestCrashRecovery(unittest.TestCase):
    def test_resume_after_step4_without_recalling_system2(self) -> None:
        config = EvolutionConfig.patent_baseline(seed=3, max_rounds=2)
        config = type(config)(**{**config.__dict__, "early_stop_patience": 5})
        samples = _dataset(seed=5, noise=0.05)

        # Uninterrupted reference run.
        with tempfile.TemporaryDirectory() as tmp:
            reference = _make_runner(
                config, samples, _ScriptedReflectionBackend([_R0_DESC["positive"], _R3_DESC["positive"]]), Path(tmp) / "r.wal"
            ).run()

        # Interrupted run: round-2 (index 1) crashes after the Step-4 WAL append.
        with tempfile.TemporaryDirectory() as tmp:
            wal_path = Path(tmp) / "c.wal"
            reflection = _ScriptedReflectionBackend([_R0_DESC["positive"], _R3_DESC["positive"]])
            runner = _make_runner(config, samples, reflection, wal_path)

            original_step5 = runner._step5

            def crashing_step5(round_idx, base, candidate, retries_used, crossover, resumed=False):
                if round_idx == 1 and not resumed:
                    raise RuntimeError("simulated crash after Step 4")
                return original_step5(round_idx, base, candidate, retries_used, crossover, resumed)

            runner._step5 = crashing_step5
            with self.assertRaises(RuntimeError):
                runner.run()
            calls_after_crash = reflection.calls
            self.assertGreaterEqual(calls_after_crash, 2)

            # Resume: System 2 must NOT be re-invoked for the pending round.
            resumed_runner = _make_runner(config, samples, reflection, wal_path)
            artifact = resumed_runner.run()
            self.assertEqual(reflection.calls, calls_after_crash)
            self.assertEqual(artifact.to_dict(), reference.to_dict())


class TestDomainPacks(unittest.TestCase):
    PACKS = [
        "covert_ads_cn.json",
        "toxicity_cn.json",
        "offensive_language_cn.json",
        "hate_offensive_en.json",
        "support_escalation_routing.json",
    ]

    def test_all_packs_valid_and_roundtrip(self) -> None:
        for name in self.PACKS:
            with self.subTest(pack=name):
                pack = load_domain_pack(REPO_ROOT / "domain_packs" / name)
                schema = TypedOptionSchema.from_dict(pack["initial_schema"])
                self.assertGreaterEqual(len(schema.option_keys), 2)
                self.assertTrue(schema.positive_keys)
                # Round-trip fingerprint stability.
                self.assertEqual(
                    schema.content_fingerprint(),
                    TypedOptionSchema.from_dict(schema.to_dict()).content_fingerprint(),
                )
                # Positive labels align with positive option weights.
                positives = set(pack.get("positive_labels", ()))
                weighted = {k for k in schema.option_keys if schema.option_weights[k] > 0}
                self.assertEqual(positives, weighted)
                if name == "hate_offensive_en.json":
                    self.assertEqual(len(schema.option_keys), 3)
                    self.assertEqual(len(schema.positive_keys), 2)  # multi-positive

    def test_zero_domain_strings_in_evo_package(self) -> None:
        banned = ("隐性广告", "软广", "带货", "毒性言论", "攻击性言论", "仇恨言论", "hatespeech", "non_toxic", "organic")
        evo_root = REPO_ROOT / "packages/flashdecide-evo/src"
        violations = []
        for path in evo_root.rglob("*.py"):
            text = path.read_text(encoding="utf-8").lower()
            for marker in banned:
                if marker.lower() in text:
                    violations.append(f"{path}:{marker}")
        self.assertEqual(violations, [])


class TestCliAndAblation(unittest.TestCase):
    def _write_synthetic(self, path: Path, n: int = 120) -> None:
        rng = random.Random(9)
        pos_vocab = ["alpha", "beacon", "cascade", "delta", "ember", "flint"]
        neg_vocab = ["gale", "harbor", "indigo", "jade", "kelp", "lumen"]
        with open(path, "w", encoding="utf-8") as fh:
            for i in range(n):
                y = rng.random() < 0.5
                vocab = pos_vocab if y else neg_vocab
                text = " ".join(rng.choice(vocab) for _ in range(8))
                fh.write(
                    json.dumps(
                        {
                            "id": f"cli-{i:04d}",
                            "state": {"text": text},
                            "labels": ["positive", "negative"],
                            "expected": "positive" if y else "negative",
                            "question": {
                                "instructions": "Classify the input family.",
                                "criteria": {"positive": "P", "negative": "N"},
                            },
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    def test_cli_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data.jsonl"
            wal = Path(tmp) / "evo.wal"
            artifact_out = Path(tmp) / "artifact.json"
            self._write_synthetic(data)
            pack_path = Path(tmp) / "synthetic_pack.json"
            pack_path.write_text(
                json.dumps(
                    {
                        "pack_id": "cli_smoke_pack",
                        "description": "synthetic smoke pack",
                        "positive_labels": ["positive"],
                        "state_fields": ["text"],
                        "eval_prior": 0.5,
                        "prod_prior": 0.5,
                        "initial_schema": {
                            "schema_id": "cli_smoke",
                            "version": 0,
                            "task_instruction": "Classify the input family.",
                            "option_keys": ["positive", "negative"],
                            "option_weights": {"positive": 1.0, "negative": 0.0},
                            "option_descriptions": {
                                "positive": "alpha beacon cascade delta content",
                                "negative": "gale harbor indigo jade content",
                            },
                            "readout": {
                                "mode": "answer_code",
                                "answer_codes": {"positive": "A", "negative": "B"},
                                "template_id": "chatml_decision_v1",
                            },
                            "base_temperature": 1.0,
                            "temp_scale_factor": 1.0,
                        },
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            rc = cli_main(
                [
                    "--pack", str(pack_path),
                    "--data", str(data),
                    "--wal", str(wal),
                    "--config", "patent_baseline",
                    "--seed", "7",
                    "--max-rounds", "2",
                    "--artifact-out", str(artifact_out),
                ]
            )
            self.assertEqual(rc, 0)
            payload = json.loads(artifact_out.read_text(encoding="utf-8"))
            self.assertIn("threshold", payload)
            self.assertIn("cascade_band", payload)
            self.assertGreater(payload["rounds_run"], 0)

    def test_full_thesis_engages_archive_and_crossover(self) -> None:
        config = EvolutionConfig.full_thesis(seed=11)
        # The trust region is exercised by the Track-2 suite; here it would
        # reject the scripted vocabulary rewrite (edit distance >> 25% of the
        # family-blind initial description), so relax it to let the archive
        # and crossover machinery engage.
        config = type(config)(**{
            **config.__dict__,
            "max_rounds": 4,
            "crossover_interval": 2,
            "early_stop_patience": 5,
            "max_edit_distance_ratio": 2.0,
            "max_anchor_kl": 10.0,
            "max_anchor_flip_rate": 1.0,
        })
        samples = _dataset(seed=5, noise=0.05)
        reflection = _ScriptedReflectionBackend([_R0_DESC["positive"], _R3_DESC["positive"]] * 2)
        with tempfile.TemporaryDirectory() as tmp:
            runner = _make_runner(config, samples, reflection, Path(tmp) / "ft.wal")
            artifact = runner.run()
        self.assertIsNotNone(runner.archive)
        self.assertGreaterEqual(len(runner.archive), 1)
        self.assertIsNotNone(runner.archive.seed_candidate)
        self.assertGreaterEqual(reflection.crossover_calls, 1)
        self.assertIsNotNone(artifact.config_snapshot)

    def test_ablation_matrix_runs(self) -> None:
        script = REPO_ROOT / "benchmarks/evo_ablation/run_ablation_matrix.py"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "ablation.json"
            proc = subprocess.run(
                [sys.executable, str(script), "--synthetic", "--synthetic-size", "120", "--max-rounds", "2", "--json-out", str(out)],
                capture_output=True, text=True, timeout=600,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
            rows = json.loads(out.read_text())
        self.assertEqual(len(rows), 8)
        self.assertEqual(rows[0]["label"], "1_patent_baseline")
        self.assertEqual(rows[-1]["label"], "8_full_thesis")
        for row in rows:
            self.assertGreaterEqual(row["val_f1"], 0.0)


if __name__ == "__main__":
    unittest.main()
