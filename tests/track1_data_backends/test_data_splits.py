"""Track 1 acceptance tests — data hygiene & loaders.

- leakage detector raises ValueError on duplicate ids / normalized texts
  across (or inside) pool / val / test;
- same (seed, round_idx) reproduces identical batch order; different
  round_idx re-orders the pool deterministically;
- stratified anchor & M-fold val; 1:1 pool balance with tolerance;
- JevBench loader derives generic schemas from real-format records.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from flashdecide_evo.data import (
    DatasetSplits,
    JevBenchJsonlLoader,
    JevBenchTaskSpec,
    StratifiedPoolManager,
    assert_zero_leakage,
    normalized_text_hash,
)
from flashdecide_protocol import LabeledSample


def _mk(i: int, positive: bool, text: str | None = None) -> LabeledSample:
    key = "pos" if positive else "neg"
    return LabeledSample(
        sample_id=f"s{i:03d}",
        text=text if text is not None else f"{key} sample number {i} with content {i % 7}",
        label="A" if positive else "B",
        is_positive=positive,
    )


def _dataset(n: int = 120, seed: int = 0):
    import random as _random

    rng = _random.Random(seed)
    return [_mk(i, rng.random() < 0.5) for i in range(n)]


class TestSplits(unittest.TestCase):
    def test_basic_split_hygiene(self) -> None:
        samples = _dataset()
        mgr = StratifiedPoolManager(seed=7)
        splits = mgr.split_dataset(
            samples, round_idx=0, pool_size=40, anchor_size=10, num_val_folds=3,
            test_fraction=0.2,
        )
        splits.assert_hygiene()
        total = len(splits.pool) + len(splits.val) + len(splits.test)
        self.assertEqual(total, len(samples))
        self.assertLessEqual(len(splits.anchor), len(splits.pool))
        self.assertTrue(
            {s.sample_id for s in splits.anchor} <= {s.sample_id for s in splits.pool}
        )
        # Stratified folds: every fold carries both classes.
        for fold in splits.val_folds:
            labels = {s.is_positive for s in fold}
            self.assertEqual(labels, {True, False})

    def test_leakage_detector_raises(self) -> None:
        a = [_mk(1, True, "shared text body")]
        b = [_mk(2, False, "Shared   TEXT body")]  # normalized duplicate of a
        with self.assertRaises(ValueError):
            assert_zero_leakage(a, b, [])
        with self.assertRaises(ValueError):
            assert_zero_leakage([_mk(3, True)], [_mk(3, True, "other")], [])
        # Same text inside one split also trips the detector.
        with self.assertRaises(ValueError):
            assert_zero_leakage([_mk(4, True, "dup"), _mk(5, False, "dup")], [], [])
        # split_dataset deduplicates normalized text automatically before carving splits.
        with_dups = _dataset(n=40, seed=2) + [_mk(999, True, _dataset(n=40, seed=2)[0].text)]
        dedup_splits = StratifiedPoolManager(seed=7).split_dataset(
            with_dups, round_idx=0, pool_size=12, anchor_size=4, num_val_folds=2, test_fraction=0.2
        )
        dedup_splits.assert_hygiene()
        self.assertEqual(
            len(dedup_splits.pool) + len(dedup_splits.val) + len(dedup_splits.test), 40
        )

    def test_normalized_hash_stability(self) -> None:
        self.assertEqual(
            normalized_text_hash("Hello  World"), normalized_text_hash("hello world")
        )
        self.assertNotEqual(
            normalized_text_hash("hello world"), normalized_text_hash("hello worlds")
        )

    def test_pool_balance_and_tolerance(self) -> None:
        samples = _dataset(n=100, seed=3)
        mgr = StratifiedPoolManager(seed=11)
        pool = mgr.build_pool(samples, round_idx=1, pool_size=30)
        pos = sum(1 for s in pool if s.is_positive)
        self.assertEqual(len(pool), 30)
        self.assertEqual(pos, 15)  # exact 1:1 with ample supply
        loose = mgr.build_pool(samples, round_idx=1, pool_size=31, balance_tolerance=0.1)
        pos_loose = sum(1 for s in loose if s.is_positive)
        self.assertTrue(13 <= pos_loose <= 18)

    def test_deterministic_batch_order(self) -> None:
        samples = _dataset(n=60, seed=5)
        mgr = StratifiedPoolManager(seed=99)
        pool = mgr.build_pool(samples, round_idx=2, pool_size=24)
        b1 = mgr.pool_batches(pool, batch_size=8, round_idx=2)
        b2 = mgr.pool_batches(pool, batch_size=8, round_idx=2)
        self.assertEqual([s.sample_id for b in b1 for s in b], [s.sample_id for b in b2 for s in b])
        b3 = mgr.pool_batches(pool, batch_size=8, round_idx=3)
        self.assertNotEqual(
            [s.sample_id for b in b1 for s in b], [s.sample_id for b in b3 for s in b]
        )
        self.assertEqual({s.sample_id for b in b3 for s in b}, {s.sample_id for s in pool})


class TestJevBenchLoader(unittest.TestCase):
    def _write(self, records: list[dict]) -> Path:
        tmp = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8")
        for r in records:
            tmp.write(json.dumps(r, ensure_ascii=False) + "\n")
        tmp.close()
        self.addCleanup(Path(tmp.name).unlink)
        return Path(tmp.name)

    def test_generic_binary_and_multiclass(self) -> None:
        # One label vocabulary per file (JevBench convention); binary file first.
        binary = [
            {
                "id": "t-1",
                "state": {"text": "alpha beta gamma"},
                "labels": ["yes", "no"],
                "expected": "yes",
                "question": {
                    "instructions": "Classify the item.",
                    "criteria": {"yes": "It is yes-like.", "no": "It is no-like."},
                },
            },
            {
                "id": "t-2",
                "state": {"title": "T", "description": "delta", "image_count": 3},
                "labels": ["yes", "no"],
                "expected": "no",
                "question": {"instructions": "Classify the item.", "criteria": {}},
            },
        ]
        loader = JevBenchJsonlLoader(JevBenchTaskSpec(positive_labels=("yes",)))
        samples, schema = loader.load_with_schema(self._write(binary))
        self.assertEqual(len(samples), 2)
        by_id = {s.sample_id: s for s in samples}
        self.assertTrue(by_id["t-1"].is_positive)
        self.assertFalse(by_id["t-2"].is_positive)
        self.assertIn("T", by_id["t-2"].text)  # non-string state fields skipped
        self.assertNotIn("3", by_id["t-2"].text)
        self.assertEqual(schema.option_keys, ("yes", "no"))
        self.assertEqual(schema.option_descriptions["no"], "It is no-like.")

        three_way = [
            {
                "id": "u-1",
                "state": {"text": "epsilon zeta"},
                "labels": ["x", "y", "z"],
                "expected": "y",
                "question": {
                    "instructions": "Three-way task.",
                    "criteria": {"x": "X desc", "y": "Y desc", "z": "Z desc"},
                },
            }
        ]
        loader3 = JevBenchJsonlLoader(JevBenchTaskSpec(positive_labels=("x", "y")))
        _, schema3 = loader3.load_with_schema(self._write(three_way))
        self.assertEqual(schema3.option_keys, ("x", "y", "z"))
        self.assertEqual(schema3.option_weights, {"x": 1.0, "y": 1.0, "z": 0.0})
        self.assertEqual(schema3.option_descriptions["x"], "X desc")

    def test_duplicate_ids_rejected(self) -> None:
        records = [
            {"id": "dup", "state": {"text": "a"}, "labels": ["p", "n"], "expected": "p"},
            {"id": "dup", "state": {"text": "b"}, "labels": ["p", "n"], "expected": "n"},
        ]
        loader = JevBenchJsonlLoader(JevBenchTaskSpec(positive_labels=("p",)))
        with self.assertRaises(ValueError):
            loader.load(self._write(records))

    def test_real_jevbench_file_if_present(self) -> None:
        path = Path("/data1/uburst/ylm/jev/data/cold/cold_test.jsonl")
        if not path.exists():
            self.skipTest("local JevBench data unavailable")
        # Caller-declared positives (no hardcoding inside the package).
        loader = JevBenchJsonlLoader(JevBenchTaskSpec(positive_labels=("offensive",)))
        samples, schema = loader.load_with_schema(path)
        self.assertGreater(len(samples), 100)
        self.assertEqual(schema.option_keys, ("offensive", "safe"))
        self.assertEqual(schema.positive_keys, ("offensive",))
        self.assertTrue(any(s.is_positive for s in samples))
        self.assertTrue(any(not s.is_positive for s in samples))


if __name__ == "__main__":
    unittest.main()
