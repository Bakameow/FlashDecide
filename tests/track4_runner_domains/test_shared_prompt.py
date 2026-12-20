from importlib.util import find_spec
from pathlib import Path
from unittest import TestCase, skipUnless

from benchmarks.evo_ablation import run_sccd_shared as shared
from flashdecide_protocol import LabeledSample


class SharedTests(TestCase):
    def test_domain_neutral_schema(self):
        pack = (
            Path(__file__).resolve().parents[2]
            / "domain_packs"
            / "shared_moderation_cn.json"
        )
        schema = shared.load_schema(pack)
        self.assertEqual(tuple(schema.option_keys), ("Risk", "Safe"))
        self.assertEqual(schema.option_weights["Risk"], 1)
        for term in ("CB", "攻击", "欺凌", "Explicit", "Implicit"):
            self.assertNotIn(term, str(schema.to_dict()))

    def test_subtype_labels_keep_input_and_order(self):
        rows = [
            LabeledSample(
                str(i), str(i), "CB" if s else "Non-CB", bool(s), {"expression": s}
            )
            for i, s in enumerate(("Explicit", "Implicit", ""))
        ]
        for kind, expected in (
            ("Explicit", [True, False, False]),
            ("Implicit", [False, True, False]),
        ):
            mapped = shared.subtype(rows, kind)
            self.assertEqual(shared.curve.labels(mapped), expected)
            self.assertEqual(
                [(s.sample_id, s.text) for s in mapped],
                [(s.sample_id, s.text) for s in rows],
            )
        self.assertEqual(shared.curve.labels(rows), [True, True, False])
        with self.assertRaises(ValueError):
            shared.subtype(rows, "Other")

    @skipUnless(find_spec("torch"), "requires PyTorch")
    def test_joint_readout(self):
        import torch

        x = torch.tensor([[1.0, 2.0], [3.0, 4.0], [0.0, 0.0]])
        heads = [
            (torch.tensor([[1.0, -1.0]]), torch.tensor([0.5]), 20),
            (torch.tensor([[2.0, 1.0]]), torch.tensor([-0.5]), 50),
        ]
        self.assertEqual(
            shared.fused_scores(heads, x),
            [shared.curve.apply_probe(w, x) for w in heads],
        )

    @skipUnless(find_spec("numpy"), "requires NumPy")
    def test_paired_identity(self):
        import numpy as np

        rows = [
            LabeledSample(str(i), str(i), "CB" if i % 2 else "Non-CB", bool(i % 2))
            for i in range(4)
        ]
        scores = [0.0, 0.9, 0.1, 0.8]
        points = shared.curve.operating_points(rows, scores, rows, scores)
        side = (scores, points)
        results = shared.paired(
            rows, side, side, np.array([[2, 0], [0, 2], [1, 1]]), np.array([0, 0, 1, 1])
        )
        for row in results:
            self.assertEqual(row["raw_recall_shared_minus_specific"], [0, 0])
            self.assertEqual(row["common_tp"], 2)
            self.assertEqual(row["both_met"], 1.0)
