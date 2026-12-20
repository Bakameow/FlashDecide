from importlib.util import find_spec
from unittest import TestCase, skipUnless

from benchmarks.evo_ablation import run_sccd_fields as run
from benchmarks.evo_ablation import sccd_fields as fields


class Alignment(TestCase):
    def test_repeated_text_and_empty_parent(self):
        labels = {"post": "P:", "parent": "R:"}
        c = "待审评论：abc"
        p = "P:abc\n"
        h = "R:abc\n"
        for parent in ("", h):
            total = p + parent + c
            a, b, z = fields.spans(c, p + c, parent + c, total, labels)
            self.assertEqual(total[slice(*a)], "abc")
            self.assertEqual(total[slice(*z)], "abc")
            self.assertNotEqual(a, z)
            if parent:
                self.assertEqual(total[slice(*b)], "abc")
                self.assertNotIn(b, [a, z])
            else:
                self.assertIsNone(b)
        with self.assertRaises(ValueError):
            fields.spans(c, p + c, c, h + c, labels)


@skipUnless(find_spec("torch"), "requires torch")
class Fields(TestCase):
    def test_segment_reduction_excludes_padding_and_template(self):
        import torch

        h = torch.tensor([[[100.0], [2.0], [4.0], [7.0], [90.0]]])
        mask = torch.tensor(
            [[[0, 1, 1, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 1, 0]]], dtype=torch.bool
        )
        self.assertEqual(
            fields.reduce_fields(h, mask).flatten().tolist(), [3.0, 0.0, 7.0]
        )

    def test_training_only_statistics_and_absent_slot(self):
        import torch

        train = torch.arange(1.0, 49.0).view(4, 3, 4)
        train[0, 1] = 0
        x = {"train": train, "test": train.clone()}
        last = {k: v[:, 0] for k, v in x.items()}
        a = run.normalized_fields(x, last)
        x["test"] = torch.ones_like(train)
        b = run.normalized_fields(x, last)
        self.assertTrue(torch.equal(a["train"], b["train"]))
        self.assertFalse(a["test"][0, 1].any())
        self.assertTrue(torch.equal(a["test"][:, 3], last["test"]))

    def test_gate_missing_parent_and_head_shapes(self):
        import torch

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            x = torch.randn(5, 4, 8)
            x[:, 1] = 0
            for kind in ("project", "interact", "gate"):
                model = run.make_head(kind, 8, True).eval()
                scores = model(x)
                self.assertEqual(tuple(scores.shape), (5, 1))
                self.assertTrue(torch.isfinite(scores).all())
                if kind == "gate":
                    with torch.no_grad():
                        model.gates[1].bias.fill_(100.0)
                    self.assertTrue(torch.equal(model(x), scores))
                small = run.make_head(kind, 8, False).eval()
                alt = x.clone()
                alt[:, 1] = 10
                self.assertTrue(torch.equal(small(x), small(alt)))

    def test_mean_readout_has_no_last_token(self):
        import torch

        features = {
            name: {"train": torch.eye(4), "test": torch.eye(4)} for name in run.ctx.KEYS
        }
        features["last32"]["test"] = torch.zeros(4, 4)
        values, _ = run.fixed_inputs(features)
        self.assertTrue(torch.equal(values["raw_mean_linear"]["test"], torch.eye(4)))
        self.assertEqual(values["raw_mean_mlp"]["test"].shape[1], 4)
        self.assertEqual(values["fusion"]["test"].shape[1], 16)
