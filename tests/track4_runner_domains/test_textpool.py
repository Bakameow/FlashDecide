from importlib.util import find_spec
from types import SimpleNamespace
from unittest import TestCase

from benchmarks.evo_ablation import run_sccd_textpool as exp
from benchmarks.evo_ablation import sccd_textpool as pool


class Fake:
    def __init__(self):
        self.renderer = self
        self.tokenizer = self

    def render(self, s, schema):
        return SimpleNamespace(full_text="Header\n\nState:\n" + s + "\n\nOptions: B")

    def apply_chat_template(self, messages, **kwargs):
        return (
            "System "
            + messages[0]["content"]
            + " User "
            + messages[1]["content"]
            + " Assistant"
        )

    def __call__(self, prompt, **kwargs):
        return SimpleNamespace(
            input_ids=list(map(ord, prompt)),
            offset_mapping=[(i, i + 1) for i in range(len(prompt))],
        )

    def _encode_prompt(self, full):
        sys, user = full.split("\n\n", 1)
        return list(map(ord, "System " + sys + " User " + user + " Assistant"))


class PoolTests(TestCase):
    def test_overlapping_boundaries(self):
        mask, mixed = pool.overlap(
            [(0, 0), (0, 2), (2, 4), (4, 5), (4, 5), (5, 8), (8, 9)], 3, 6
        )
        self.assertEqual(mask, [False, False, True, True, True, True, False])
        self.assertEqual(mixed, 2)
        with self.assertRaises(ValueError):
            pool.overlap([(0, 0)], 1, 2)
        with self.assertRaises(ValueError):
            pool.overlap([(0, 1)], 0, 0)

    def test_only_body_even_when_repeated(self):
        backend = Fake()
        for body in ["B", "Header", "评论：😃\nOptions: B", "内容：：", "！"]:
            ids, masks, counts = pool.encode(
                backend, None, [SimpleNamespace(text="待审评论：" + body)]
            )
            self.assertEqual(
                "".join(chr(i) for i, keep in zip(ids[0], masks[0]) if keep), body
            )
            self.assertEqual(counts[0][1:], [len(body), 0])

    def test_token_drift_rejected(self):
        backend = Fake()
        backend._encode_prompt = lambda _: [0]
        with self.assertRaisesRegex(ValueError, "IDs"):
            pool.encode(backend, None, [SimpleNamespace(text="待审评论：B")])

    def test_pruning_dependencies(self):
        for tag, keys in exp.CONFIGS.items():
            self.assertIn("last32", keys)
            self.assertEqual("mean32" in keys, tag == "full_fusion")
        self.assertEqual(exp.CONFIGS["text24_last32"], ("text24", "last32"))
        self.assertEqual(
            len(exp.CONFIGS["text24_last32"]), len(exp.CONFIGS["mean24_last32"])
        )

    def test_pool_with_left_padding(self):
        if not find_spec("torch"):
            self.skipTest("requires torch")
        import torch

        h = torch.tensor(
            [[[10.0], [15.0], [20.0], [70.0]], [[50.0], [1.0], [5.0], [10.0]]]
        )
        mask = torch.tensor([[0, 0, 1, 0], [0, 1, 1, 0]], dtype=torch.bool)
        self.assertEqual(pool.pooled(h, mask).tolist(), [[20.0], [3.0]])
