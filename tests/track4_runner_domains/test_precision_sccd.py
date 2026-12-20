import csv
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from benchmarks.evo_ablation.run_sccd import ByPost, evaluate
from benchmarks.evo_ablation.sccd import load_sccd
from benchmarks.evo_ablation.run_sccd_pair import pair_report
from flashdecide_evo.runner.precision import measure, select
from flashdecide_evo.runner.search import SearchConfig
from .test_runner_and_wal import _make_runner, _dataset, _ScriptedReflectionBackend, _R0_DESC


class PrecisionTests(TestCase):
    def test_nonmonotone_precision_ties_and_abstention(self):
        # Four positives behind one higher-scoring negative reach exactly P80.
        scores = [.95, .9, .8, .7, .6, .5]
        labels = [0, 1, 1, 1, 1, 0]
        tau = select(scores, labels)
        self.assertEqual(measure(scores, labels, tau)["qualified_recall"], 1.0)
        self.assertEqual(select([.7, .7], [1, 0]), 1.0)
        self.assertEqual(select([.7, .6], [0, 0]), 1.0)
        self.assertIsNone(measure([.7], [1], 1.0)["precision"])
        self.assertIsNone(measure([.7, .6], [1, 0], 0.0)["qualified_recall"])
        self.assertEqual(select([.7], [1], z=1.28), 1.0)
        self.assertEqual(select([0], [1]), 1.0)

    def test_exhaustive_reference(self):
        rng = random.Random(3)
        for _ in range(100):
            scores = [rng.randrange(11)/10 for _ in range(30)]
            labels = [rng.randrange(2) for _ in scores]
            for floor in (.5, .8, 1.0):
                actual = measure(scores, labels, select(scores, labels, floor), floor)
                rows = [measure(scores, labels, t, floor) for t in set(scores) | {0., 1.}]
                expected = max([(r["tp"], r["precision"]) for r in rows if r["met"]] or [(0, None)])
                self.assertEqual((actual["tp"], actual["precision"]), expected)

    def test_objective_and_recovery(self):
        with TemporaryDirectory() as tmp:
            wal = Path(tmp)/"wal"
            cfg = SearchConfig(max_rounds=1, precision_floor=.8, enable_pareto_archive=False)
            data = _dataset(seed=4)
            def runner(config):
                return _make_runner(config, data, _ScriptedReflectionBackend([_R0_DESC["positive"]]), wal)
            first = runner(cfg).run()
            self.assertEqual(first.config_snapshot["threshold_strategy"], "recall_at_precision")
            self.assertIn("qualified_recall", first.config_snapshot["validation"])
            self.assertEqual(runner(cfg).run().to_dict(), first.to_dict())
            with self.assertRaises(ValueError):
                runner(SearchConfig(precision_floor=.9)).run()

    def test_rare_violations_are_positive(self):
        scores = [.99, .9, .8, .7, .1, .1, .1, .1]
        labels = [1, 1, 0, 1, 0, 0, 0, 0]
        row = measure(scores, labels, .5, .8, target=.01)
        self.assertEqual(row["precision"], .75)
        self.assertAlmostEqual(row["projected_precision"], .01 / (.01 + .99 / 5))
        self.assertFalse(row["met"])
        tau = select(scores, labels, .8, target=.01)
        self.assertEqual(measure(scores, labels, tau, target=.01)["tp"], 2)
        self.assertEqual(select([.8,.7], [1,1], target=.01), 1.)
        for invalid in [0, 1, -1, float("nan")]:
            with self.assertRaises(ValueError):
                SearchConfig(precision_floor=.8, target_prevalence=invalid)

    def test_invalid_input(self):
        for floor in (-.1, 0., 1.1):
            with self.assertRaises(ValueError):
                SearchConfig(precision_floor=floor)
        with self.assertRaises(ValueError):
            select([float("nan")], [1])
        with self.assertRaises(ValueError):
            select([], [])


class SCCDTests(TestCase):
    def test_grouped_matched_inputs_and_frozen_threshold(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (root/"posts.csv").open("w") as f:
                w = csv.writer(f)
                w.writerow(["post_id", "post_content", "label"])
                w.writerows([(pid, "background", "secret") for pid in range(100)])
            with (root/"comments.csv").open("w") as f:
                w = csv.writer(f)
                w.writerow(["comment_id", "post_id", "comment_content", "label", "expression", "sarcasm"])
                w.writerows([(i, i//5, f"body {i}", "CB" if i%3 else "Non-CB", "Implicit", "Yes")
                             for i in range(500)])
                w.writerow([501, 999, "missing", "CB", "Implicit", "Yes"])
                w.writerow([502, 1, " BODy  12 ", "CB", "Implicit", "Yes"])
            a, stats = load_sccd(root, sizes=(60, 20, 30))
            b, _ = load_sccd(root, sizes=(60, 20, 30), context=True)
            self.assertEqual(stats["excluded"], {"missing_post": 1, "duplicate": 1, "empty": 0})
            for left, right in zip(a.all_splits(), b.all_splits()):
                self.assertEqual([x.sample_id for x in left], [x.sample_id for x in right])
                self.assertTrue(all("background" in x.text and "secret" not in x.text for x in right))
            folds = ByPost().stratified_val_folds(a.pool, num_folds=3)
            for i, fold in enumerate(folds):
                ids = {x.metadata["post"] for x in fold}
                for other in folds[i+1:]:
                    self.assertTrue(ids.isdisjoint(x.metadata["post"] for x in other))
            scores = {name: [float(s.is_positive) for s in getattr(a, name)] for name in ("pool","val","test")}
            baseline = evaluate(a, scores, .8)["empirical"]
            paired = pair_report([a, b], [scores, scores], .8)["results"]["empirical"]
            self.assertEqual(paired["test"], baseline["test"])
            with self.assertRaises(ValueError):
                pair_report([a, b], [scores, dict(scores, test=[])], .8)
            scores["test"] = [0.] * 30
            other = evaluate(a, scores, .8)["empirical"]
            self.assertEqual(baseline["threshold"], other["threshold"])
            self.assertFalse(other["test"]["met"])
            self.assertIsNone(other["post_bootstrap_95"]["precision"])
