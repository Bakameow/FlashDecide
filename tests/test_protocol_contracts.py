"""Baseline contract smoke tests verifying frozen protocol, config, and accel invariants."""

from __future__ import annotations

import unittest

from flashdecide_accel import TreeBranchLayout
from flashdecide_evo import EvolutionConfig
from flashdecide_protocol import ReadoutBinding, ReadoutMode, TypedOptionSchema


class TestFrozenContracts(unittest.TestCase):
    def test_typed_option_schema_multi_class_weighted_aggregation(self) -> None:
        schema = TypedOptionSchema(
            schema_id="generic_multi_tier_v1",
            version=1,
            task_instruction="Classify the input into severity tiers.",
            option_keys=("critical", "moderate", "benign"),
            option_weights={"critical": 1.0, "moderate": 1.0, "benign": 0.0},
            option_descriptions={
                "critical": "Direct severe policy or safety violation.",
                "moderate": "Borderline or indirect policy violation.",
                "benign": "Standard benign user communication.",
            },
            readout=ReadoutBinding(
                mode=ReadoutMode.ANSWER_CODE,
                answer_codes={"critical": "A", "moderate": "B", "benign": "C"},
            ),
            base_temperature=1.25,
        )
        self.assertEqual(schema.positive_keys, ("critical", "moderate"))
        agg = schema.aggregate_target_prob({"critical": 0.2, "moderate": 0.35, "benign": 0.45})
        self.assertAlmostEqual(agg, 0.55, places=7)

        # Round-trip serialization must preserve exact content fingerprint
        reconstructed = TypedOptionSchema.from_dict(schema.to_dict())
        self.assertEqual(schema.content_fingerprint(), reconstructed.content_fingerprint())

    def test_typed_option_schema_rejects_key_mutation_on_revision(self) -> None:
        schema = TypedOptionSchema(
            schema_id="routing_task",
            version=0,
            task_instruction="Route the support ticket.",
            option_keys=("escalate", "standard"),
            option_weights={"escalate": 1.0, "standard": 0.0},
            option_descriptions={"escalate": "Urgent outage.", "standard": "Routine inquiry."},
        )
        with self.assertRaises(ValueError):
            schema.with_revision(option_descriptions={"escalate": "Urgent.", "mutated_key": "Bad."})

    def test_patent_baseline_degeneration_switches(self) -> None:
        baseline = EvolutionConfig.patent_baseline()
        self.assertEqual(baseline.stubborn_decay_lambda, 1.0)
        self.assertEqual(baseline.num_semantic_clusters, 1)
        self.assertFalse(baseline.enable_pareto_archive)
        self.assertFalse(baseline.enable_crossover)
        self.assertEqual(baseline.max_anchor_kl, float("inf"))

        full_cfg = EvolutionConfig.full_thesis()
        self.assertLess(full_cfg.stubborn_decay_lambda, 1.0)
        self.assertGreater(full_cfg.num_semantic_clusters, 1)
        self.assertTrue(full_cfg.enable_pareto_archive)

    def test_tree_branch_logical_rope_reset_invariance(self) -> None:
        # Trunk length = 5; Branch 1 len = 3 ([5, 8)); Branch 2 len = 4 ([8, 12))
        layout = TreeBranchLayout(
            request_id="req-1",
            trunk_phys_start=0,
            trunk_len=5,
            branch_phys_ranges=((5, 8), (8, 12)),
            branch_readout_phys_indices=(7, 11),
        )
        self.assertEqual(
            layout.logical_rope_positions(),
            [0, 1, 2, 3, 4, 5, 6, 7, 5, 6, 7, 8],
        )


if __name__ == "__main__":
    unittest.main()
