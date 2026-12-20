from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

from flashdecide_evo.runner.precision import select
from flashdecide_protocol import LabeledSample

from benchmarks.evo_ablation import run_sccd_budget as curve
from benchmarks.evo_ablation.sccd_budget import balanced, key_for

from .test_runner_and_wal import _schema


def dataset(n):
    return [
        LabeledSample(str(i), f"body {i}", "CB" if i % 2 else "Non-CB", bool(i % 2))
        for i in range(n)
    ]


class BudgetTests(TestCase):
    def test_balanced_and_nested(self):
        rows = dataset(5200)
        full = balanced(rows, 4000, 42)
        for n in curve.data.BUDGETS:
            a, b = n * 4 // 5, n // 5
            self.assertEqual(a + b, n)
            self.assertEqual(sum(curve.labels(full[:a])), a // 2)
            self.assertEqual(full[:a], balanced(rows, a, 42))
        with self.assertRaises(ValueError):
            balanced(rows, 5202, 42)

    def test_screening_preserves_hard_negatives(self):
        rows = balanced(dataset(500), 500, 42)
        scores = {r.sample_id: i / 500 for i, r in enumerate(rows)}
        selected = curve.screening_set(rows, scores)
        self.assertEqual(len(selected), 320)
        self.assertEqual(len({s.sample_id for s in selected}), 320)
        self.assertEqual(sum(curve.labels(selected)), 160)
        self.assertIn(rows[-1].sample_id, {s.sample_id for s in selected})
        self.assertEqual(curve.screening_set(rows[:80], scores), rows[:80])

    def test_single_false_positive_sensitivity(self):
        rows = dataset(20)
        scores = [float(s.is_positive) for s in rows]
        result = curve.operating_points(rows, scores, rows, scores)[0]["test"]
        self.assertEqual(result["tp_posts"], 10)
        self.assertEqual(result["fp_posts"], 0)
        self.assertAlmostEqual(result["ppv_one_more_fp"], 0.001 / (0.001 + 0.999 / 10))
        self.assertTrue(result["met"])

    def test_cache_identity(self):
        rows = dataset(10)
        base = _schema()
        key = key_for(base, rows, "rev", 32)
        self.assertNotEqual(key, key_for(base, rows[::-1], "rev", 32))
        self.assertNotEqual(key, key_for(base, rows, "rev", 16))
        self.assertNotEqual(key, key_for(base, rows, "rev2", 32))
        self.assertNotEqual(
            key, key_for(base.with_revision(task_instruction="edit"), rows, "rev", 32)
        )

    def test_cutoffs_fitted_only_on_calibration(self):
        cal, test = dataset(8), dataset(20)
        scores = [float(s.is_positive) for s in cal]
        with patch.object(curve, "select", wraps=select) as spy:
            good = curve.operating_points(
                cal, scores, test, [float(s.is_positive) for s in test]
            )
            bad = curve.operating_points(cal, scores, test, [1.0] * len(test))
        for call in spy.call_args_list:
            self.assertIs(call.args[0], scores)
        self.assertEqual(len(good), 4)
        self.assertEqual([r["threshold"] for r in good], [r["threshold"] for r in bad])
        self.assertTrue(all(r["test"]["qualified_recall"] == 1 for r in good))
        self.assertTrue(all(r["test"]["qualified_recall"] is None for r in bad))
        none = curve.operating_points(cal, [0.1] * 8, test, [0.2] * 20)
        self.assertTrue(all(r["threshold"] == 1 and not r["test"]["met"] for r in none))

    @skipUnless(find_spec("torch"), "requires PyTorch")
    def test_probe_and_readout_direction(self):
        import torch

        rows = dataset(20)
        x = torch.tensor([[1.0, 0.0] if s.is_positive else [0.0, 1.0] for s in rows])
        head = torch.eye(2)
        p = curve.use_features(x, head, 1.0)
        self.assertGreater(p[1], p[0])
        with torch.random.fork_rng(devices=[]):
            weights, path = curve.train_probe(x, rows, x, rows, head[0] - head[1])
        self.assertIn(weights[2], [t[0] for t in path])
        scores = curve.apply_probe(weights, x)
        self.assertGreater(scores[1], scores[0])

    @skipUnless(find_spec("numpy"), "requires NumPy")
    def test_post_resampling(self):
        import numpy as np

        from benchmarks.evo_ablation.sccd_budget_stability import bootstrap

        groups = np.array([0, 0, 1, 1])
        y = np.array([1, 0, 1, 0], dtype=bool)
        draws = np.array([[2, 0], [0, 2], [1, 1]])
        called = np.array([1, 0, 0, 1], dtype=bool)
        r, met = bootstrap(groups, y, called, 0.01, draws)
        np.testing.assert_allclose(r, [1, 0, 0.5])
        np.testing.assert_equal(met, [True, False, False])
        _, none = bootstrap(groups, y, called & False, 0.01, draws)
        self.assertFalse(none.any())
