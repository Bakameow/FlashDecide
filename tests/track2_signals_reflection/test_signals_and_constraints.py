"""Track 2 acceptance tests — signals, constraints, diagnose-then-revise.

- under 15% synthetic flipped-label noise, stubbornness decay (lambda=0.6)
  demotes noisy pairs out of Top-K within 3 rounds while lambda=1.0 keeps
  selecting them;
- shared-sample merge matches Patent Eq. (5) exactly on a handcrafted grid;
- a single-character negation flip (tiny edit distance) passes the edit
  constraint but is caught and rejected by the anchor KL trust region;
- farthest-first seeded k-means determinism & semantic separation.
"""

from __future__ import annotations

import unittest

from flashdecide_evo.reflection import (
    AdaptiveEditDistanceConstraint,
    AnchorKLTrustRegionConstraint,
    ConstraintChain,
    DiagnoseThenReviseCoordinator,
    SchemaStructureConstraint,
    levenshtein_distance,
)
from flashdecide_evo.signals import (
    StubbornnessTracker,
    ViolationPairExtractor,
    seeded_kmeans,
)
from flashdecide_protocol import (
    BatchEvaluationResult,
    BranchDecisionResult,
    ConstraintContext,
    LabeledSample,
    ReadoutBinding,
    ReadoutMode,
    ReflectionBackend,
    RevisionProposal,
    TypedOptionSchema,
    ViolationPair,
)


def _schema() -> TypedOptionSchema:
    return TypedOptionSchema(
        schema_id="t",
        version=0,
        task_instruction="Grade the input.",
        option_keys=("pos", "neg"),
        option_weights={"pos": 1.0, "neg": 0.0},
        option_descriptions={"pos": "Positive-leaning content.", "neg": "Everything else."},
        readout=ReadoutBinding(mode=ReadoutMode.ANSWER_CODE),
    )


def _sample(i: int, positive: bool, text: str) -> LabeledSample:
    return LabeledSample(f"s{i:03d}", text, "pos" if positive else "neg", positive)


def _evaluation(probs: dict[str, float]) -> BatchEvaluationResult:
    per_sample = {
        sid: BranchDecisionResult(
            branch_id=sid,
            probs={"pos": p, "neg": 1.0 - p},
            target_prob=p,
        )
        for sid, p in probs.items()
    }
    return BatchEvaluationResult(schema_fingerprint="fp", per_sample=per_sample)


def _simulate_noise(decay_lambda: float, rounds: int = 3, top_k: int = 3):
    """15% flipped labels among positives; a good model scores TRUE content.

    - labeled-negative / truly-negative samples: q = 0.9 (fixable — a good
      revision drops the false trigger to 0.3);
    - labeled-positive / truly-positive samples: q = 0.4;
    - labeled-positive but truly-negative (flipped, 15%): q = 0.1 — pairs
      involving them carry the largest margins (0.8) but can NEVER improve
      because the label itself is wrong (stubborn).
    """
    n_neg, n_pos = 20, 20
    flipped_pos = {f"s{2000 + i:03d}" for i in range(3)}  # 3/20 = 15%
    negatives = [_sample(1000 + i, False, f"neg text group {i % 4} body {i}") for i in range(n_neg)]
    positives = [_sample(2000 + i, True, f"pos text group {i % 4} body {i}") for i in range(n_pos)]
    q = {s.sample_id: 0.9 for s in negatives}
    for s in positives:
        q[s.sample_id] = 0.1 if s.sample_id in flipped_pos else 0.4

    schema = _schema()
    tracker = StubbornnessTracker(decay_lambda=decay_lambda, min_margin=0.01)
    extractor = ViolationPairExtractor(top_k=top_k, num_clusters=1, stubbornness=tracker)
    all_samples = negatives + positives

    selected_per_round: list[list[str]] = []
    for _ in range(rounds):
        evaluation = _evaluation(q)
        raw = extractor._raw_pairs(schema, all_samples, evaluation)
        margins = {(p.neg_id, p.pos_id): p.raw_margin for p in raw}
        pairs = extractor.extract(schema, all_samples, evaluation)
        selected_per_round.append([f"{p.neg_sample.sample_id}->{p.pos_sample.sample_id}" for p in pairs])
        for pair in pairs:
            neg_id, pos_id = pair.neg_sample.sample_id, pair.pos_sample.sample_id
            noisy = pos_id in flipped_pos
            if noisy:  # never improves
                tracker.observe_pair(neg_id, pos_id, margins[(neg_id, pos_id)], margins[(neg_id, pos_id)])
            else:  # revision fixes the false trigger
                q[neg_id] = 0.3
                tracker.observe_pair(neg_id, pos_id, margins[(neg_id, pos_id)], margins[(neg_id, pos_id)] - 0.6)
    return selected_per_round, flipped_pos


class TestStubbornnessNoiseDecay(unittest.TestCase):
    def test_decay_demotes_noisy_pairs_within_3_rounds(self) -> None:
        selected, flipped = _simulate_noise(decay_lambda=0.6)
        for round_pairs in selected[1:]:  # after round 1 the decay kicks in
            noisy_hits = [p for p in round_pairs if p.split("->")[1] in flipped]
            self.assertEqual(noisy_hits, [], f"round {selected.index(round_pairs)+1}: {round_pairs}")

    def test_lambda_one_keeps_selecting_noisy_pairs(self) -> None:
        selected, flipped = _simulate_noise(decay_lambda=1.0)
        hits = [p for round_pairs in selected for p in round_pairs if p.split("->")[1] in flipped]
        self.assertTrue(hits, "baseline lambda=1.0 should keep selecting noisy pairs")

    def test_observe_pair_margin_shrinkage_and_snapshot(self) -> None:
        tracker = StubbornnessTracker(decay_lambda=0.6, min_margin=0.05)
        # Stagnant or worsening violation margin -> not improved -> count increments
        self.assertFalse(tracker.observe_pair("n1", "p1", 0.50, 0.50))
        self.assertEqual(tracker.count("n1"), 1)
        self.assertEqual(tracker.count("p1"), 1)
        self.assertFalse(tracker.observe_pair("n1", "p1", 0.50, 0.70))
        self.assertEqual(tracker.count("n1"), 2)
        # Violation margin shrinks from 0.70 to 0.20 (delta = +0.50 >= 0.05) -> improved!
        self.assertTrue(tracker.observe_pair("n1", "p1", 0.70, 0.20))
        self.assertEqual(tracker.count("n1"), 1)
        self.assertEqual(tracker.count("p1"), 1)
        snap = tracker.snapshot()
        restored = StubbornnessTracker(decay_lambda=0.6, min_margin=0.05)
        restored.load_snapshot(snap)
        self.assertEqual(restored.snapshot(), snap)


class TestSharedSampleMerge(unittest.TestCase):
    def test_matches_patent_eq5(self) -> None:
        # neg ids s100x, pos ids s200y; margins per (neg, pos).
        margins = {
            ("s1001", "s2001"): 0.10,
            ("s1001", "s2002"): 0.30,  # argmax over G(s1001) and G(s2002)
            ("s1001", "s2003"): 0.20,  # argmax over G(s2003)
            ("s1002", "s2001"): 0.25,  # argmax over G(s1002) and G(s2001)
            ("s1002", "s2002"): 0.15,  # dominated on both sides
            ("s1002", "s2003"): 0.05,  # dominated on both sides
        }
        from flashdecide_evo.signals.violation_pairs import _ScoredPair

        by_id = {
            "s1001": _sample(1001, False, "n1"),
            "s1002": _sample(1002, False, "n2"),
            "s2001": _sample(2001, True, "p1"),
            "s2002": _sample(2002, True, "p2"),
            "s2003": _sample(2003, True, "p3"),
        }
        pairs = [
            _ScoredPair(neg, pos, m, m, 0, by_id[neg], by_id[pos])
            for (neg, pos), m in margins.items()
        ]
        kept = ViolationPairExtractor._shared_sample_merge(pairs)
        kept_keys = {(p.neg_id, p.pos_id) for p in kept}
        # Eq. (5): keep iff argmax over G(neg) OR over G(pos).
        self.assertEqual(
            kept_keys,
            {("s1001", "s2002"), ("s1001", "s2003"), ("s1002", "s2001")},
        )
        self.assertNotIn(("s1001", "s2001"), kept_keys)
        self.assertNotIn(("s1002", "s2002"), kept_keys)
        self.assertNotIn(("s1002", "s2003"), kept_keys)


class TestConstraints(unittest.TestCase):
    def test_structure_constraint(self) -> None:
        schema = _schema()
        constraint = SchemaStructureConstraint()
        ok = schema.with_revision(option_descriptions={"pos": "Fine.", "neg": "Also fine."})
        self.assertTrue(constraint.validate(schema, ok).passed)
        object.__setattr__(
            ok, "option_keys", ("pos", "other")
        )  # simulate an illegal key mutation
        self.assertFalse(constraint.validate(schema, ok).passed)
        placeholder = schema.with_revision(option_descriptions={"pos": "Uses TODO marker.", "neg": "Y."})
        self.assertFalse(constraint.validate(schema, placeholder).passed)

    def test_edit_distance_bounds(self) -> None:
        schema = _schema()
        constraint = AdaptiveEditDistanceConstraint(max_abs=80, ratio=0.25)
        tiny = schema.with_revision(option_descriptions={"pos": "xxx", "neg": "yyy"})
        self.assertTrue(constraint.validate(schema, tiny).passed)
        long_schema = TypedOptionSchema(
            schema_id="t2", version=0, task_instruction="I" * 400,
            option_keys=("pos", "neg"), option_weights={"pos": 1.0, "neg": 0.0},
            option_descriptions={"pos": "P" * 400, "neg": "N" * 400},
        )
        revised = long_schema.with_revision(option_descriptions={"pos": "Q" * 400, "neg": "R" * 400})
        self.assertFalse(constraint.validate(long_schema, revised).passed)
        self.assertEqual(levenshtein_distance("kitten", "sitting"), 3)

    def test_single_char_negation_flip_caught_by_kl(self) -> None:
        schema = _schema()
        edit = AdaptiveEditDistanceConstraint(max_abs=80, ratio=0.0)
        kl = AnchorKLTrustRegionConstraint(max_kl=0.15, max_flip_rate=0.10)
        negated = schema.with_revision(
            option_descriptions={"pos": "Positive-leaning content, not.", "neg": "Everything else."}
        )
        self.assertTrue(edit.validate(schema, negated).passed)  # tiny edit distance

        anchor_old = {
            "a1": {"pos": 0.95, "neg": 0.05},
            "a2": {"pos": 0.60, "neg": 0.40},
            "a3": {"pos": 0.92, "neg": 0.08},
        }
        anchor_new = {
            "a1": {"pos": 0.10, "neg": 0.90},
            "a2": {"pos": 0.35, "neg": 0.65},
            "a3": {"pos": 0.20, "neg": 0.80},
        }
        post = kl.validate(schema, negated, ConstraintContext(anchor_old_probs=anchor_old, anchor_new_probs=anchor_new))
        self.assertFalse(post.passed)
        self.assertTrue(post.shifted_sample_ids)

    def test_kl_accepts_small_shift(self) -> None:
        kl = AnchorKLTrustRegionConstraint(max_kl=0.15, max_flip_rate=0.10)
        old = {"a1": {"pos": 0.60, "neg": 0.40}}
        new = {"a1": {"pos": 0.62, "neg": 0.38}}
        self.assertTrue(kl.validate(_schema(), _schema(), ConstraintContext(anchor_old_probs=old, anchor_new_probs=new)).passed)


class _RetryThenAcceptBackend(ReflectionBackend):
    """First revision is over-long (edit violation); retry is minimal."""

    def __init__(self) -> None:
        self.calls = 0

    def diagnose_and_revise(self, current_schema, violation_pairs, batch_stats, retry_feedback=None):
        self.calls += 1
        if retry_feedback is None:
            revised = current_schema.with_revision(
                option_descriptions={"pos": "Z" * 300, "neg": "Everything else."}
            )
        else:
            revised = current_schema.with_revision(
                option_descriptions={"pos": "Narrower.", "neg": "Everything else."}
            )
        return RevisionProposal(diagnoses=(), revised_schema=revised, rationale_summary="")

    def crossover(self, parent_a, parent_b, parent_a_scores, parent_b_scores, retry_feedback=None):
        raise NotImplementedError


class TestCoordinator(unittest.TestCase):
    def test_overlong_revision_retries_then_accepts(self) -> None:
        schema = _schema()
        chain = ConstraintChain(
            [
                SchemaStructureConstraint(),
                AdaptiveEditDistanceConstraint(max_abs=80, ratio=0.0),
                AnchorKLTrustRegionConstraint(max_kl=0.15, max_flip_rate=0.10),
            ]
        )
        coordinator = DiagnoseThenReviseCoordinator(_RetryThenAcceptBackend(), chain, max_constraint_retries=1)
        outcome = coordinator.revise(
            schema,
            [],
            {"n_pairs": 0},
            anchor_old_probs={"a1": {"pos": 0.6, "neg": 0.4}},
            evaluate_anchor=lambda candidate: {"a1": {"pos": 0.61, "neg": 0.39}},
        )
        self.assertTrue(outcome.accepted)
        self.assertEqual(outcome.retries_used, 1)
        self.assertEqual(outcome.schema.option_descriptions["pos"], "Narrower.")

    def test_final_rejection_returns_current_schema(self) -> None:
        schema = _schema()

        class AlwaysBad(ReflectionBackend):
            def diagnose_and_revise(self, current_schema, violation_pairs, batch_stats, retry_feedback=None):
                return RevisionProposal(
                    diagnoses=(),
                    revised_schema=current_schema.with_revision(
                        option_descriptions={"pos": "TODO fix", "neg": "Everything else."}
                    ),
                )

            def crossover(self, *args, **kwargs):
                raise NotImplementedError

        coordinator = DiagnoseThenReviseCoordinator(
            AlwaysBad(), ConstraintChain([SchemaStructureConstraint()]), max_constraint_retries=1
        )
        outcome = coordinator.revise(schema, [], {}, anchor_old_probs={}, evaluate_anchor=lambda s: {})
        self.assertFalse(outcome.accepted)
        self.assertEqual(outcome.schema, schema)


class TestClustering(unittest.TestCase):
    def test_kmeans_deterministic_and_separates(self) -> None:
        from flashdecide_evo.signals.clustering import hashed_ngram_vector

        texts = (
            ["apple banana cherry fruit salad smoothie"] * 4
            + ["quantum physics relativity energy particle"] * 4
        )
        vectors = [hashed_ngram_vector(t) for t in texts]
        labels = seeded_kmeans(vectors, num_clusters=2, seed=3)
        self.assertEqual(labels, seeded_kmeans(vectors, num_clusters=2, seed=3))
        self.assertEqual(len(set(labels)), 2)
        # Farthest-first init separates the two semantic families.
        self.assertEqual(len(set(labels[:4])), 1)
        self.assertEqual(len(set(labels[4:])), 1)
        self.assertNotEqual(labels[0], labels[4])


if __name__ == "__main__":
    unittest.main()
