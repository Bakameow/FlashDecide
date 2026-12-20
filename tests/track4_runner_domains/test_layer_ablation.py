from importlib.util import find_spec
from unittest import TestCase, skipUnless

from benchmarks.evo_ablation import run_sccd_layers as exp
from benchmarks.evo_ablation import sccd_layers as layers
from benchmarks.evo_ablation import sccd_tail as tail
from flashdecide_protocol import LabeledSample


@skipUnless(find_spec("numpy"), "requires NumPy")
class TailTests(TestCase):
    def test_ties_and_zero_fpr(self):
        x = [0.95, 0.8, 0.8, 0.5]
        y = [True, True, False, False]
        _, r, f = tail.ranked(x, y)
        self.assertEqual(r.tolist(), [0.5, 1.0, 1.0])
        self.assertEqual(f.tolist(), [0.0, 0.5, 1.0])
        self.assertTrue(0.8 <= tail.fpr_threshold(x, y, 0) < 0.95)
        self.assertEqual(tail.fpr_threshold([0.5] * 4, y, 0), 1.0)
        with self.assertRaises(ValueError):
            tail.ranked([float("nan")], [True])

    def test_prior_and_cutoff_isolation(self):
        rows = [
            LabeledSample(str(i), str(i), "A" if i % 2 else "B", bool(i % 2))
            for i in range(10)
        ]
        parts = {"cal": rows, "test": rows}
        x = [float(r.is_positive) for r in rows]
        good = tail.evaluate(parts, {"cal": x, "test": x})
        bad = tail.evaluate(parts, {"cal": x, "test": [0.8] * 10})
        self.assertEqual(good["ap"], 1.0)
        for a, b in zip(good["rates"], bad["rates"]):
            self.assertAlmostEqual(b["ap"], b["prior"])
            self.assertEqual(
                [p["tau"] for p in a["floors"]], [p["tau"] for p in b["floors"]]
            )
            self.assertTrue(all(p["qualified"] is None for p in b["floors"]))
        self.assertEqual(
            [p["tau"] for p in good["caps"]], [p["tau"] for p in bad["caps"]]
        )


@skipUnless(find_spec("torch"), "requires torch")
class RepresentationTests(TestCase):
    def test_masked_mean(self):
        import torch

        h = torch.tensor([[[99.0, 99.0], [2.0, 4.0], [4.0, 6.0]]])
        mask = torch.tensor([[[[False, True, True]]]])
        self.assertTrue(torch.equal(layers.pooled(h, mask), torch.tensor([[3.0, 5.0]])))

    def test_train_only_scaling(self):
        import torch

        x = {"train": torch.eye(3), "test": torch.ones(1, 3), "val": torch.eye(3)}
        a = exp.standardize(x)
        x["test"] = torch.zeros(4, 3)
        b = exp.standardize(x)
        self.assertTrue(torch.equal(a["val"], b["val"]))
        self.assertTrue(torch.isfinite(b["test"]).all())

    def test_low_fpr_validation(self):
        import torch

        y = torch.tensor([True, True, False, False])
        x = torch.tensor([1.0, 0.5, 0.5, 0.2])
        self.assertAlmostEqual(exp.rank_score(x, y), 0.75)
