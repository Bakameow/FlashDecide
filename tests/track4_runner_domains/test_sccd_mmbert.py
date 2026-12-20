from types import SimpleNamespace
from unittest import TestCase

from benchmarks.evo_ablation import sccd_mmbert as mm
from benchmarks.evo_ablation.verify_sccd_mmbert import winner


class MmbertTests(TestCase):
    def test_boundary_and_priority(self):
        row = [[3, 4], [5, 6], [7, 8]]
        self.assertEqual(mm.pack(row, 2, 1), [2, 3, 4, 1, 5, 6, 1, 7, 8, 1])
        self.assertEqual(mm.pack(row, 2, 1, 8), [2, 5, 6, 1, 7, 8, 1])
        self.assertEqual(mm.pack(row, 2, 1, 6), [2, 5, 1, 7, 8, 1])
        self.assertEqual(mm.pack(row, 2, 1, 3), [2, 7, 1])
        with self.assertRaises(ValueError):
            mm.pack([[7], []], 2, 1)

    def test_raw_fields(self):
        target = "评论：a：b\nc"
        labels = {"post": "P", "parent": "R"}
        views = {
            m: {"test": [SimpleNamespace(text=p + target)]}
            for m, p in (("comment", ""), ("post", "Pfoo\n"), ("parent", "Rbar\n"))
        }

        def raw(mode):
            return mm.fields(views, mode, "test", 0, labels)

        self.assertEqual(raw("comment"), ["a：b\nc"])
        self.assertEqual(raw("post"), ["foo", "a：b\nc"])
        self.assertEqual(raw("both"), ["foo", "bar", "a：b\nc"])
        views["parent"] = views["comment"]
        self.assertEqual(raw("both"), raw("post"))

    def test_selection_ignores_test(self):
        runs = [
            {"seed": seed, "rank": int(seed in (43, 44)), "ap": seed}
            for seed in mm.SEEDS
        ]
        self.assertEqual(winner(runs)["seed"], 43)
        with self.assertRaises(ValueError):
            winner(runs[:-1])
