"""Coverage for edit selection, leakage, calibration and repeated local inference."""
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from importlib.util import find_spec

from benchmarks.evo_ablation.run_paradigm_comparison import _platt, _select_best_evolved_schema
from benchmarks.evo_ablation.run_official_calibration import prepare
from benchmarks.evo_ablation.reliability import mean_score_ece, split_fingerprint
from flashdecide_evo.runner.search import SearchConfig, variants, choose_revision
from flashdecide_evo.runner.scheduled_d3 import ScheduledD3Backend
from flashdecide_evo.runner.wal import JsonlWalStore
from flashdecide_evo.backends.renderers import AnswerCodePromptRenderer
from flashdecide_protocol import LabeledSample
from .test_runner_and_wal import (
    _schema, _make_runner, _dataset, _ScriptedReflectionBackend, _R0_DESC, _R3_DESC
)


class TestThesisSearch(TestCase):
    def test_variant_contract(self):
        base = _schema()
        self.assertFalse(list(variants(base, base)))
        candidate = base.with_revision(task_instruction="Revised", option_descriptions={
            key: text + " new" for key, text in base.option_descriptions.items()
        }, temp_scale_factor=1.5)
        edits = list(variants(base, candidate))
        self.assertEqual(len(edits), 5)
        self.assertEqual(len(set(x.content_fingerprint() for x in edits)), 5)
        self.assertTrue(all(x.effective_temperature == base.effective_temperature for x in edits))
        self.assertEqual(edits[-1].option_descriptions, base.option_descriptions)

    def test_search_wal_replay(self):
        cfg = SearchConfig(seed=3, max_rounds=3, max_anchor_kl=100, max_anchor_flip_rate=1)
        data = _dataset(seed=5, noise=0.05)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "wal"
            ref = _ScriptedReflectionBackend([_R0_DESC["positive"], "overlong", _R3_DESC["positive"]])
            runner = _make_runner(cfg, data, ref, path)
            expected = runner.run()
            records = runner.wal.load()
            self.assertTrue(records[0].payload["search_trace"])
            self.assertTrue(any(r.payload.get("accepted") for r in records))
            for i, record in enumerate(records):
                if record.stage != "step4_revision":
                    continue
                partial = Path(tmp) / f"restart{i}"
                for r in records[:i + 1]:
                    JsonlWalStore(partial).append(r)
                other = _make_runner(cfg, data, ref, partial)
                self.assertEqual(expected.to_dict(), other.run().to_dict())

    def test_pool_only(self):
        with TemporaryDirectory() as tmp:
            runner = _make_runner(SearchConfig(), _dataset(seed=3), _ScriptedReflectionBackend([]),
                                  Path(tmp) / "log")
            base = runner.schema
            evaluate = runner.backend.evaluate_schema
            allowed = {s.sample_id for s in runner.splits.pool}

            def guarded(schema, samples):
                self.assertTrue({s.sample_id for s in samples} <= allowed)
                return evaluate(schema, samples)
            runner.backend.evaluate_schema = guarded
            choose_revision(runner, base, base.with_revision(option_descriptions=_R0_DESC),
                            runner._anchor_probs(base))
            self.assertNotEqual(split_fingerprint(runner.splits), split_fingerprint(
                replace(runner.splits, test=runner.splits.test[:-1])))

    def test_selection_ignores_test_f1(self):
        rows = [dict(method=k, val_f1=v, test_f1=1-v, split_sha256="same",
                     evolved_descriptions=_R0_DESC, evolved_instruction="keep me")
                for k, v in (("patent_baseline", 0.88), ("full_thesis", 0.77))]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "artifacts.json"
            path.write_text(json.dumps(rows))
            schema, src = _select_best_evolved_schema(_schema(), path, expected_split="same")
            self.assertEqual(src, "patent_baseline")
            self.assertEqual(schema.task_instruction, "keep me")
            with self.assertRaises(ValueError):
                _select_best_evolved_schema(_schema(), path, expected_split="wrong", allow_legacy=True)
            del rows[0]["val_f1"]
            path.write_text(json.dumps(rows))
            with self.assertRaises(ValueError):
                _select_best_evolved_schema(_schema(), path, expected_split="same")

    def test_official_reservation(self):
        train = _dataset(seed=3)
        test = [replace(train[0], text=" shared "), replace(train[1], sample_id="new", text="Shared")]
        _, unique, stats = prepare(train + [replace(train[2], text="SHARED")], test, 12, 2)
        self.assertEqual(len(unique), 1)
        self.assertEqual(stats["train_overlap_removed"], 2)
        self.assertEqual(stats["test"], 2)

    def test_ece_mean(self):
        self.assertAlmostEqual(mean_score_ece([0.01, 0.02, 1.0], [0, 0, 1]), 0.01)
        self.assertEqual(mean_score_ece([0, 1], [False, True]), 0)
        with self.assertRaises(ValueError):
            mean_score_ece([0.1], [])

    @skipUnless(find_spec("torch"), "optional torch for Platt")
    def test_platt(self):
        transform, a, _ = _platt([0, 0.2, 0.4, 1], [False, True, False, True])
        self.assertGreater(a, 0)
        for p in (0.0, 0.01, 0.2, 0.7, 1.0):
            self.assertEqual(p > 0.2, transform(p) > transform(0.2))
        with self.assertRaises(ValueError):
            _platt([0.2, 0.4], [False, False])

    def test_temperature_reuses_logits(self):
        class Fake(ScheduledD3Backend):
            def __init__(self):
                self.length_bucketing = True
                self._cache, self._texts_by_id = {}, {}
                self._uses_dedicated_readout = False
                self._checkpoint_temperature = 1.7
                self.renderer = AnswerCodePromptRenderer()
                self.calls = 0

            def _batch_raw_logits(self, texts, schemas):
                self.calls += 1
                return [{"positive": float(len(t)), "negative": 200.0} for t in texts]

        backend, schema = Fake(), _schema()
        samples = [LabeledSample("a", "longer", "positive", True), LabeledSample("b", "b", "negative", False)]
        ref = backend.evaluate_schema(schema, samples)
        other = schema.with_revision(temp_scale_factor=1.5)
        out = backend.evaluate_schema(other, samples, return_raw_logits=False)
        self.assertEqual(backend.calls, 1)
        self.assertEqual(list(out.per_sample), ["a", "b"])
        for key, result in out.per_sample.items():
            expected = backend._build_branch_result(ref.per_sample[key].raw_logits, other, key, False)
            self.assertEqual(result, expected)
        with self.assertRaises(ValueError):
            backend.evaluate_schema(schema, [replace(samples[0], text="changed")])

    def test_fpr_limit_blocks_high_scoring_edit(self):
        from unittest.mock import patch
        with self.assertRaises(ValueError):
            SearchConfig(max_pool_fpr=1.2)
        with TemporaryDirectory() as tmp:
            cfg = SearchConfig(max_pool_fpr=0.1, max_anchor_kl=100, max_anchor_flip_rate=1)
            runner = _make_runner(cfg, _dataset(seed=3), _ScriptedReflectionBackend([]),
                                  Path(tmp) / "log")
            base = runner.schema
            candidate = base.with_revision(option_descriptions=_R0_DESC)

            def rank(schema, *args):
                if schema == base:
                    return (0.6, 0.7, -20), 0.05
                return (0.8, 0.9, -30), 0.2

            with patch("flashdecide_evo.runner.search.pool_rank", side_effect=rank):
                selected, trace = choose_revision(runner, base, candidate, runner._anchor_probs(base))
            self.assertGreater(len(trace), 1)
            self.assertIsNone(selected)

    def test_rejected_proposal_stays_rejected_on_recovery(self):
        cfg, samples = SearchConfig(max_rounds=1), _dataset(seed=2)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "log"
            ref = _ScriptedReflectionBackend(["overlong"])
            runner = _make_runner(cfg, samples, ref, path)
            expected = runner.run()
            first = runner.wal.load()[0]
            self.assertEqual(first.payload["rejection"], "constraint_rejection_rollback")
            calls = ref.calls
            pending = Path(tmp) / "pending"
            JsonlWalStore(pending).append(first)
            recovered = _make_runner(cfg, samples, ref, pending)
            self.assertEqual(recovered.run().to_dict(), expected.to_dict())
            self.assertEqual(ref.calls, calls)
            self.assertFalse(recovered.rounds[0].accepted)

    def test_focus_and_retry_feedback(self):
        from unittest.mock import Mock
        from flashdecide_evo.runner.search import GuidedReflection
        model = Mock()
        guided = GuidedReflection(model)
        stats = dict(pool_positive=10, pool_total=30, pool_fp=10, pool_fn=1,
                     max_pool_fpr=1.0, previous_accepted=0)
        guided.diagnose_and_revise(_schema(), (), stats, retry_feedback="length limit")
        text = model.diagnose_and_revise.call_args.kwargs["retry_feedback"]
        self.assertIn("false alarms", text)
        self.assertIn("previous change", text)
        self.assertIn("length limit", text)
        guided.diagnose_and_revise(_schema(), (), dict(stats, pool_fp=0))
        self.assertIn("missed positives", model.diagnose_and_revise.call_args.kwargs["retry_feedback"])

    def test_train_prior_correction(self):
        from benchmarks.evo_ablation.run_official_calibration import adjust_prior
        self.assertAlmostEqual(adjust_prior(0.5, 0.5, 0.12), 0.12)
        self.assertAlmostEqual(adjust_prior(0.84, 0.3, 0.3), 0.84)
        self.assertEqual(adjust_prior(1.0, 0.5, 0.13), 1.0)
        with self.assertRaises(ValueError):
            adjust_prior(0.4, 0, 0.9)

    def test_cascade_replay_budget_cost_and_failure(self):
        from benchmarks.evo_ablation.run_paradigm_comparison import _cascade_replay
        reviews = [
            {"ok": True, "prob": 0.92, "tokens": 9, "latency_ms": 60},
            {"ok": False, "prob": 0.50, "tokens": 1, "latency_ms": 30},
            {"ok": True, "prob": 0.01, "tokens": 400, "latency_ms": 300},
        ]
        labels = [True, False, True]
        scores = [0.20, 0.19, 0.90]
        empty = _cascade_replay(scores, 0.20, labels, reviews, 0.05, 10)
        self.assertEqual((empty["escalated_n"], empty["tok_per_1k"]), (0, 0))
        row = _cascade_replay(scores, 0.20, labels, reviews, 0.70, 10)
        self.assertEqual((row["escalated_n"], row["review_failures"]), (2, 1))
        self.assertEqual(row["test_f1"], 1.0)
        self.assertEqual(row["infer_ms"], 40)
        self.assertEqual(row["tok_per_1k"], 3333)

    def test_original_class_macro_f1(self):
        from benchmarks.evo_ablation.run_multiclass import multiclass_metrics
        result = multiclass_metrics("abc", "aabc", "abbc")
        self.assertAlmostEqual(result["macro_f1"], (2/3 + 2/3 + 1) / 3)
        self.assertEqual(result["true_by_predicted"], [[1, 1, 0], [0, 1, 0], [0, 0, 1]])
        self.assertEqual(result["accuracy"], 0.75)
        self.assertAlmostEqual(multiclass_metrics("abc", "a", "a")["macro_f1"], 1/3)
        with self.assertRaises(ValueError):
            multiclass_metrics("abc", "a", "d")
        with self.assertRaises(ValueError):
            multiclass_metrics("abc", "ab", "a")

    def test_clause_evidence_and_rollback(self):
        from types import SimpleNamespace
        from flashdecide_evo.runner.clauses import ClauseReflection
        from flashdecide_evo.runner.wal import RoundRecord
        clauses = {"positive": [{"text": " First."}, {"text": " Second.", "terms": ["alpha"]}]}
        pair = SimpleNamespace(pos_sample=LabeledSample("a", "ALPHA private", "positive", True),
                               neg_sample=LabeledSample("b", "beta", "negative", False))
        base = _schema()
        with TemporaryDirectory() as tmp:
            wal = JsonlWalStore(Path(tmp) / "log")
            model = ClauseReflection(base, clauses, wal)
            revision = model.diagnose_and_revise(base, [pair], {}).revised_schema
            self.assertEqual(model.last_edits, {"positive": " Second."})
            self.assertNotIn("private", revision.canonical_editable_text())
            wal.append(RoundRecord(0, "step4_revision", {
                "clause_parent": base.content_fingerprint(), "clause_edits": model.last_edits
            }))
            model = ClauseReflection(base, clauses, wal)
            model.diagnose_and_revise(base, [pair], {})
            self.assertEqual(model.last_edits, {"positive": " First."})
            with self.assertRaises(ValueError):
                ClauseReflection(base, {"unknown": [{"text": " invalid"}]}, wal)

    def test_clause_integration(self):
        from flashdecide_evo.runner.clauses import ClauseReflection
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "log"
            cfg = SearchConfig(max_rounds=2, enable_crossover=False, max_constraint_retries=0)
            bank = {"positive": [{"text": " alpha beacon"}, {"text": " delta"}]}
            model = ClauseReflection(_schema(), bank, JsonlWalStore(path))
            runner = _make_runner(cfg, _dataset(), model, path)
            expected = runner.run()
            edits = [r.payload["clause_edits"] for r in runner.wal.load() if r.stage == "step4_revision"]
            self.assertEqual(edits, [{"positive": " alpha beacon"}, {"positive": " delta"}])
            resumed = _make_runner(cfg, _dataset(), model, path).run()
            self.assertEqual(expected.to_dict(), resumed.to_dict())

    def test_class_bias_matches_pool_and_preserves_reference(self):
        import math
        from benchmarks.evo_ablation.run_multiclass import fit_offsets
        probs = [{"a": 0.8, "b": 0.1, "c": 0.1}] * 3
        offsets, iterations = fit_offsets("abc", probs, ["a", "b", "c"])
        self.assertEqual(offsets["c"], 0)
        self.assertAlmostEqual(offsets["a"], -math.log(8))
        self.assertAlmostEqual(offsets["b"], 0.0)
        self.assertGreater(iterations, 1)
        with self.assertRaises(ValueError):
            fit_offsets("abc", probs, ["a", "b", "d"])
        with self.assertRaises(ValueError):
            fit_offsets("abc", [{"a": 1, "b": -0.1, "c": 0.1}], ["b"])

    def test_multiclass_calibration_pool_excludes_test(self):
        from benchmarks.evo_ablation.run_multiclass import calibration_pool
        test = [LabeledSample("test", "held out", "x", False)]
        train = [LabeledSample("train", " HEld  out", "y", True),
                 LabeledSample("test", "different", "x", False),
                 LabeledSample("ok", "unique", "y", True)]
        samples, count = calibration_pool(train, test, 1, 42)
        self.assertEqual(count, 1)
        self.assertEqual(samples, [train[-1]])
        with self.assertRaises(ValueError):
            calibration_pool(train, test, 2, 42)

    def test_clause_crossover(self):
        from flashdecide_evo.runner.clauses import ClauseReflection
        base = _schema()
        with TemporaryDirectory() as tmp:
            bank = {"positive": [{"text": " alpha"}, {"text": " beta"}]}
            backend = ClauseReflection(base, bank, JsonlWalStore(Path(tmp) / "log"))
            desc = dict(base.option_descriptions)
            desc["positive"] += " alpha beta"
            other = base.with_revision(option_descriptions=desc)
            revision = backend.crossover(base, other, (), ()).revised_schema
            self.assertEqual(revision.option_descriptions["positive"],
                             base.option_descriptions["positive"] + " alpha")
            self.assertEqual(backend.usage_summary(), {"calls": 1, "crossovers": 1, "total_tokens": 0})

    def test_clause_matrix_fixed_split(self):
        from benchmarks.evo_ablation.run_ablation_matrix import run_matrix
        with TemporaryDirectory() as tmp:
            rows = run_matrix(samples=_dataset(), schema=_schema(), seed=5, max_rounds=1,
                              workdir=Path(tmp), pool_size=60, anchor_size=12,
                              search_width=4, clauses={"positive": [{"text": " alpha"}]})
        self.assertEqual(len(rows), 9)
        self.assertEqual(len({r["split_sha256"] for r in rows}), 1)
        self.assertTrue(all(r["reflection"] == "ClauseReflection" for r in rows))
        self.assertEqual(rows[-1]["config"]["search_width"], 4)
