from importlib.util import find_spec
from types import SimpleNamespace
from unittest import TestCase, skipUnless

from benchmarks.evo_ablation import d3_lora as lora
from benchmarks.evo_ablation import d3_readouts as exp
from benchmarks.evo_ablation import d3_transfer as transfer


@skipUnless(find_spec("torch"), "requires torch")
class AdaptTests(TestCase):
    def test_group_holdout(self):
        parts = {
            "train": [
                SimpleNamespace(metadata={"post": p}, sample_id=str(i))
                for i, p in enumerate(["a", "b", "a"])
            ]
        }
        f = exp.folds(parts)
        self.assertEqual(f[0], f[2])

    def test_stable_features(self):
        import torch

        groups = torch.arange(4).repeat_interleave(4)
        y = torch.tensor([True, False] * 8)
        v = y.float()
        x = torch.stack([v, (1 - v) * 0.5, v * (groups == 0) * 20], 1)
        self.assertEqual(exp.select_dimensions(x, y, groups, "fisher", 1).item(), 2)
        for k in ("stable", "tail"):
            self.assertEqual(exp.select_dimensions(x, y, groups, k, 1).item(), 0)
        with self.assertRaises(ValueError):
            exp.select_dimensions(x, y[:-1], groups, "tail")

    def test_adapt_residual(self):
        import torch

        x = torch.arange(42, dtype=torch.float32).reshape(7, 6)
        y = torch.arange(7, dtype=torch.float32)
        h = transfer.train(x, y)
        self.assertIs(transfer.adapt(h, x[:0], y[:0]), h)
        corrected = transfer.adapt(h, x, y)
        a = transfer.apply(corrected, x)
        b = transfer.apply(h, x)
        self.assertLessEqual((a - y).norm(), (b - y).norm())
        for m in [x, x.T]:
            target = y[: len(m)]
            expected = torch.linalg.solve(
                m.double().T @ m.double() + torch.eye(m.shape[1]),
                m.double().T @ target.double(),
            )
            torch.testing.assert_close(
                transfer.solve(m.double(), target.double()), expected
            )

    def test_low_rank_initialization_and_offset(self):
        import torch

        with torch.random.fork_rng(devices=[]):
            x = torch.randn(6, 8)
            net = lora.adapter(8, 4, 2)
            self.assertTrue(torch.equal(net(x), torch.zeros(6, 4)))
            net(x).sum().backward()
            self.assertGreater(net[1].weight.grad.norm().item(), 0)
            expected = x / torch.sqrt(x.square().mean(-1, keepdim=True) + 1e-6)
            torch.testing.assert_close(lora.rms(x, torch.zeros(8), 1e-6), expected)

    def test_normalization_uses_train_only(self):
        import torch

        x = {"last": {"train": torch.eye(6), "test": torch.ones(3, 6)}}
        z, s = exp.inputs(x)
        x["last"]["test"] *= 9
        z2, s2 = exp.inputs(x)
        self.assertTrue(torch.equal(z["last"]["train"], z2["last"]["train"]))
        for a, b in zip(s["last"], s2["last"], strict=True):
            self.assertTrue(torch.equal(a, b))
        torch.testing.assert_close(
            exp.transform({"last": x["last"]["test"]}, s, ("last",)), z2["last"]["test"]
        )

    def test_peer_exclusion(self):
        import torch
        from benchmarks.evo_ablation.d3_thread import group_features

        rows = [SimpleNamespace(metadata={"post": k}) for k in ("a", "a", "b")]
        x = torch.tensor([[2.0, 4.0], [1.0, 2.0], [3.0, 1.0]])
        self.assertTrue(
            torch.equal(
                group_features(x, rows),
                torch.tensor([[1.0, 2.0], [2.0, 4.0], [0.0, 0.0]]),
            )
        )

    def test_merge(self):
        import torch
        from benchmarks.evo_ablation.d3_thread import replay
        from torch import nn

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(29)
            x = torch.randn(40, 9)
            for make in (
                lambda: nn.Linear(9, 1),
                lambda: nn.Sequential(
                    nn.Linear(9, 4), nn.GELU(), nn.Dropout(0.2), nn.Linear(4, 1)
                ),
            ):
                nets = [make().eval() for _ in range(5)]
                expected = torch.stack([net(x) for net in nets]).mean(0).flatten()
                torch.testing.assert_close(
                    replay(x, [net.state_dict() for net in nets]), expected
                )

    def test_balanced_repeat(self):
        import torch
        from benchmarks.evo_ablation.d3_repeat import balanced

        y = torch.tensor([1, -1] * 100)
        a = balanced(y, 101)
        self.assertTrue(torch.equal(a, balanced(y, 101)))
        self.assertEqual(len(set(a.tolist())), len(a))
        self.assertEqual(int(y[a[:20]].sum()), 0)
        self.assertFalse(torch.equal(a, balanced(y, 102)))

    def test_gate_preserves_ties(self):
        from benchmarks.evo_ablation.d3_cascade import gate, routed

        s = [0.8, 0.8, 0.3, 0.1]
        y = [True, False, True, False]
        high = [0.9, 0.7, 0.2, 0.1]
        self.assertEqual(routed(s, high, gate(s, y, 0.25, 0.49), 0.0), [0.0] * 4)
        self.assertEqual(
            routed(s, high, gate(s, y, 0.25, 0.5), 0.0), [0.9, 0.7, 0.0, 0.0]
        )
        self.assertEqual(routed(s, high, gate(s, y, 0.25, 1.0), 0.0), high)
        with self.assertRaises(ValueError):
            gate(s, [1] * 4, 0.5, 1.0)

    def test_cascade_unconditional_denominator(self):
        from benchmarks.evo_ablation.d3_cascade import score

        scores = {k: [0.9, 0.3, 0.8, 0.1] for k in ("cal", "test")}
        y = {k: [True, True, False, False] for k in scores}
        info = score(scores, scores, y, 0.1, 0.05, 0.0, None)
        self.assertEqual(info["test"]["r"], 0.5)
        self.assertEqual(info["cal"]["share"], 0.05)
        self.assertEqual(info["test"]["fp"], 0)

    def test_diverse_ranking(self):
        import torch

        x = torch.tensor(
            [[1.0, -1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, 1.0], [-1.0, 1.0, -1.0]]
        )
        w = torch.tensor([1.0, 0.9, 0.8])
        self.assertEqual(exp.diversify(x, w, 2).tolist(), [0, 2])
        self.assertEqual(
            sorted(exp.diversify(x, torch.zeros(3), 4).tolist()), [0, 1, 2]
        )

    def test_anchored_residual_compensates_frozen_path_only(self):
        import torch

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            n = 8
            state = {
                "raw": torch.randn(n, 4).bfloat16(),
                "att_in": torch.randn(n, 5).bfloat16(),
                "resid": torch.randn(n, 4).bfloat16(),
                "down_in": torch.randn(n, 6).bfloat16(),
            }
            block = {
                "eps": 1e-6,
                "post": torch.zeros(4),
                "norm": torch.zeros(4),
                "down": torch.randn(4, 6).bfloat16(),
                "up": torch.randn(6, 4).bfloat16(),
                "gate": torch.randn(6, 4).bfloat16(),
            }
            h = lora.rms(state["raw"], block["norm"], 1e-6).bfloat16().float()
            state["last"] = h
            net, stats = lora.setup("both", state, 2)
            z = lora.forward(net, stats, block, state)
            x = (
                (torch.nn.functional.normalize(h, dim=1) - stats["mu"]) / stats["scale"]
            ).clamp(-8, 8)
            torch.testing.assert_close(z, net["head"](x).flatten(), rtol=0, atol=0)
            z.sum().backward()
            self.assertGreater(net["o"][1].weight.grad.norm().item(), 0.0)
            self.assertGreater(net["down"][1].weight.grad.norm().item(), 0.0)
