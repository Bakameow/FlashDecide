from importlib.util import find_spec
from pathlib import Path
from unittest import TestCase, skipUnless
from unittest.mock import patch

from benchmarks.evo_ablation import run_sccd_context as exp
from benchmarks.evo_ablation import sccd_context as ctx
from flashdecide_protocol import LabeledSample


def comment(cid, ref="", time="2", post="p", text="comment"):
    return {
        "comment_id": cid,
        "to_id": ref,
        "comment_time": time,
        "post_id": post,
        "comment_content": text,
        "label": "hidden_label",
        "user_id": "hidden_id",
    }


class ContextTests(TestCase):
    def test_blend_falls_back_without_parent(self):
        a = {"cal": [0.2, 0.8], "test": [0.4, 0.2]}
        b = {"cal": [0.8, 0.2], "test": [0.6, 0.8]}
        flags = {"cal": ["none", "used"], "test": ["used", "unresolved"]}
        self.assertEqual(
            exp.blend(a, b, flags, True), {"cal": [0.2, 0.5], "test": [0.5, 0.2]}
        )
        self.assertEqual(
            exp.blend(a, b, flags, False), {"cal": [0.5, 0.5], "test": [0.5, 0.5]}
        )

    def test_relation_flags_require_valid_links(self):
        index = {"x": [comment("x", "y")], "y": [comment("y", time="1")]}
        self.assertEqual(
            ctx.author_flags(index, "x", "hidden_id", "used"),
            ("owner", "parent_owner", "self_reply"),
        )
        self.assertEqual(
            ctx.author_flags(index, "x", "hidden_id", "not_earlier"), ("owner",)
        )
        index["x"][0]["user_id"] = ""
        self.assertEqual(ctx.author_flags(index, "x", "", "used"), ())

    def test_relations_never_include_identifiers(self):
        posts = [{"post_id": "p", "post_content": "source", "user_id": "hidden_id"}]
        rows = [comment("1", "x"), comment("x", time="1", text="original")]
        parts = {
            "test": (
                LabeledSample("1", "待审评论：response", "CB", True, {"post": "p"}),
            )
        }
        with patch.object(ctx, "read_csv", side_effect=[posts, rows]):
            views, _ = ctx.augment(parts, Path("."))
        r = views["roles"]["test"][0]
        self.assertEqual(ctx.changed(views, "roles", "test"), [0])
        self.assertNotIn("hidden_id", r.text)
        self.assertNotIn("hidden_label", r.text)
        self.assertEqual(r.metadata["roles"], ("owner", "parent_owner", "self_reply"))

    def test_direct_earlier_same_post_only(self):
        index = {
            "c": [comment("c", "p1")],
            "p1": [comment("p1", "p2", "1", text="earlier")],
            "p2": [comment("p2", time="0")],
        }
        self.assertEqual(ctx.parent_for(index, "c", "p"), ("used", "earlier"))
        for changes in (
            {"comment_time": "2"},
            {"comment_time": "3"},
            {"comment_time": "?"},
            {"comment_time": "-1"},
            {"post_id": "other"},
            {"comment_content": " "},
        ):
            altered = {**index, "p1": [{**index["p1"][0], **changes}]}
            self.assertIsNone(ctx.parent_for(altered, "c", "p")[1])
        self.assertIsNone(ctx.parent_for({"c": index["c"]}, "c", "p")[1])
        self.assertIsNone(ctx.parent_for({**index, "p1": index["p1"] * 2}, "c", "p")[1])
        self.assertIsNone(ctx.parent_for({**index, "c": index["c"] * 2}, "c", "p")[1])

    def test_fallback_text_and_metadata(self):
        posts = [{"post_id": "p", "post_content": "a" * 200}]
        rows = [
            comment("1", "x"),
            comment("2", "missing"),
            comment("x", time="1", text="b" * 200),
        ]
        samples = tuple(
            LabeledSample(cid, "待审评论：test" + cid, "CB", True, {"post": "p"})
            for cid in ("1", "2")
        )
        with patch.object(ctx, "read_csv", side_effect=[posts, rows]):
            v, status = ctx.augment({"train": samples}, Path("."))
        self.assertEqual(status["train"], ["used", "unresolved"])
        self.assertEqual(v["both"]["train"][1].text, v["post"]["train"][1].text)
        self.assertEqual(v["parent"]["train"][1].text, samples[1].text)
        self.assertEqual(ctx.changed(v, "parent", "train"), [0])
        self.assertEqual(ctx.changed(v, "both", "train"), [0])
        self.assertEqual(ctx.changed(v, "post", "train"), [0, 1])
        text = v["both"]["train"][0].text
        self.assertIn("a" * 180, text)
        self.assertIn("b" * 120, text)
        self.assertNotIn("a" * 181, text)
        self.assertNotIn("b" * 121, text)
        self.assertTrue(text.endswith(samples[0].text))
        self.assertNotIn("hidden", text)
        for part in v.values():
            self.assertEqual(
                [(r.sample_id, r.label) for r in part["train"]],
                [("1", "CB"), ("2", "CB")],
            )

    def test_block_other_split_parent_text(self):
        posts = [{"post_id": i, "post_content": "post"} for i in ("p", "q")]
        rows = [
            comment("1", "x"),
            comment("x", time="1", text="ab cd"),
            comment("2", post="q"),
        ]
        parts = {
            k: (LabeledSample(cid, "待审评论：" + text, "CB", True, {"post": pid}),)
            for k, cid, text, pid in (
                ("train", "1", "test", "p"),
                ("test", "2", "ABCD", "q"),
            )
        }
        with patch.object(ctx, "read_csv", side_effect=[posts, rows]):
            v, status = ctx.augment(parts, Path("."))
        self.assertEqual(status["train"], ["cross_split_duplicate"])
        self.assertEqual(ctx.changed(v, "parent", "train"), [])

    @skipUnless(find_spec("numpy"), "requires NumPy")
    def test_slice_counts_use_same_predictions(self):
        import numpy as np

        stats = exp.point_stats(
            *[
                np.array(v, dtype=bool)
                for v in ([1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0], [1, 1, 0, 0])
            ]
        )
        self.assertEqual(
            stats,
            {
                "tp": 2,
                "fp": 1,
                "linked_tp": 1,
                "linked_fp": 1,
                "implicit_tp": 1,
                "linked_implicit_tp": 1,
            },
        )
