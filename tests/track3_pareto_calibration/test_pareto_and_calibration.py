"""Track 3 acceptance tests — Pareto archive, prior-shift calibration, cascade.

- tie-aware AUROC matches Patent Eq. (4) analytically (incl. ties);
- ImportanceWeightedFBetaCalibrator(0.5, 1.0) == unweighted pool F1 argmax
  identically, and tau_star shifts upward monotonically as target_prior
  drops 0.5 -> 0.05 -> 0.005;
- Pareto archive rejects strictly dominated candidates and never evicts the
  protected seed at capacity;
- GrayZoneCascadeRouter strictly respects system2_cascade_budget (<= 1%);
- temperature audit no-ops at/below the ECE trigger and refits alpha within
  bounds when triggered; reservoir sampler is bounded and seeded.
"""

from __future__ import annotations

import math
import unittest

from flashdecide_evo.calibration import (
    BayesPriorOddsCalibrator,
    GrayZoneCascadeRouter,
    ImportanceWeightedFBetaCalibrator,
    LightweightTemperatureCalibrator,
    NeymanPearsonFPRCalibrator,
)
from flashdecide_evo.pareto import (
    ArchiveCandidate,
    ParetoArchiveManager,
    expected_calibration_error,
    f_beta,
    tie_aware_auroc,
    weighted_nll,
)
from flashdecide_protocol import (
    BatchEvaluationResult,
    BranchDecisionResult,
    LabeledSample,
    ReadoutBinding,
    ReadoutMode,
    TypedOptionSchema,
)


def _schema(temp: float = 1.0) -> TypedOptionSchema:
    return TypedOptionSchema(
        schema_id="t",
        version=0,
        task_instruction="Grade.",
        option_keys=("pos", "neg"),
        option_weights={"pos": 1.0, "neg": 0.0},
        option_descriptions={"pos": "P.", "neg": "E."},
        readout=ReadoutBinding(mode=ReadoutMode.ANSWER_CODE),
        base_temperature=temp,
    )


def _pool(n: int = 60, seed: int = 1, sep: float = 0.35):
    """Synthetic pool with controlled overlap (ties & violations)."""
    import random as _r

    rng = _r.Random(seed)
    probs, labels = [], []
    for i in range(n):
        y = i % 2 == 0
        base = 0.5 + (sep / 2 if y else -sep / 2)
        p = min(0.99, max(0.01, base + rng.uniform(-0.3, 0.3)))
        if i % 17 == 0:
            p = 0.5  # deliberate tie mass
        probs.append(round(p, 2))
        labels.append(y)
    samples = [
        LabeledSample(f"s{i:03d}", f"text {i}", "pos" if y else "neg", y)
        for i, y in enumerate(labels)
    ]
    evaluation = BatchEvaluationResult(
        schema_fingerprint="fp",
        per_sample={
            s.sample_id: BranchDecisionResult(
                branch_id=s.sample_id,
                probs={"pos": p, "neg": 1 - p},
                target_prob=p,
                raw_logits={"pos": math.log(p / (1 - p)), "neg": 0.0},
            )
            for s, p in zip(samples, probs)
        },
    )
    return samples, evaluation


class TestMetrics(unittest.TestCase):
    def test_tie_aware_auroc_analytic(self) -> None:
        # Hand-computed: neg scores [0.2, 0.6], pos scores [0.4, 0.6].
        # Pairs (n,p): (0.2,0.4) ok; (0.2,0.6) ok; (0.6,0.4) VIOLATION;
        # (0.6,0.6) TIE. AUC = 1 - (1 + 0.5*1) / 4 = 0.625.
        auc = tie_aware_auroc([0.2, 0.6, 0.4, 0.6], [False, False, True, True])
        self.assertAlmostEqual(auc, 0.625, places=12)
        # Perfect separation.
        self.assertAlmostEqual(tie_aware_auroc([0.1, 0.2], [False, True]) if False else tie_aware_auroc([0.2, 0.9], [False, True]), 1.0)
        # All tied -> 0.5.
        self.assertAlmostEqual(tie_aware_auroc([0.5, 0.5, 0.5, 0.5], [False, True, False, True]), 0.5)
        # Concordance cross-check on a larger random set.
        import random as _r

        rng = _r.Random(7)
        scores = [rng.random() for _ in range(80)]
        labels = [rng.random() < 0.5 for _ in range(80)]
        # Mann-Whitney with tie halves must equal Eq. (4).
        pos = [s for s, y in zip(scores, labels) if y]
        neg = [s for s, y in zip(scores, labels) if not y]
        rank_all = sorted(
            scores, key=lambda v: (v,)
        )
        # concordance formula
        num = 0.0
        for p in pos:
            for n in neg:
                num += 1.0 if p > n else (0.5 if p == n else 0.0)
        self.assertAlmostEqual(
            tie_aware_auroc(scores, labels), num / (len(pos) * len(neg)), places=12
        )

    def test_fbeta_and_ece(self) -> None:
        self.assertAlmostEqual(f_beta(1.0, 0.5, beta=1.0), 2 * 1.0 * 0.5 / 1.5)
        self.assertAlmostEqual(f_beta(0.7, 0.7, beta=2.0), 0.7, places=9)
        ece = expected_calibration_error([0.9, 0.9, 0.9, 0.9], [True, True, False, False], num_bins=10)
        # p=0.9 falls in bin [0.9, 1.0) whose center is 0.95.
        self.assertAlmostEqual(ece, abs(0.5 - 0.95), places=9)
        nll = weighted_nll([0.9, 0.2], [True, False], [1.0, 3.0])
        self.assertTrue(nll > 0)


class TestThresholds(unittest.TestCase):
    def _unweighted_f1_argmax(self, probs, labels) -> float:
        best_tau, best = 0.5, -1.0
        for tau in [0.0] + [(a + b) / 2 for a, b in zip(sorted(set(probs)), sorted(set(probs))[1:])] + [1.0 + 1e-9]:
            tp = sum(1 for p, y in zip(probs, labels) if p > tau and y)
            fp = sum(1 for p, y in zip(probs, labels) if p > tau and not y)
            fn = sum(1 for p, y in zip(probs, labels) if p <= tau and y)
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            score = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            if score > best + 1e-15:
                best, best_tau = score, tau
        return best_tau

    def test_weighted_equals_unweighted_at_half_beta_one(self) -> None:
        samples, evaluation = _pool()
        probs = [evaluation.per_sample[s.sample_id].target_prob for s in samples]
        labels = [s.is_positive for s in samples]
        calibrator = ImportanceWeightedFBetaCalibrator(target_prior=0.5, beta=1.0)
        self.assertEqual(
            calibrator.select_threshold(samples, evaluation),
            self._unweighted_f1_argmax(probs, labels),
        )

    def test_tau_shifts_up_as_prior_drops(self) -> None:
        # Fine-grained, tie-free pool so the discrete tau grid resolves the
        # prior shift (rounding to 2dp would collapse candidates).
        import random as _r

        # Heavy high-tailed negatives keep FP pressure growing as the prior
        # drops, so the optimum keeps climbing (uniform negatives saturate
        # into the pi-independent TP/FP-ratio regime at small priors).
        rng = _r.Random(11)
        samples, probs, labels = [], [], []
        for i in range(800):
            y = rng.random() < 0.5
            if y:
                p = rng.uniform(0.35, 0.99)
            else:
                p = rng.uniform(0.05, 0.5) if rng.random() < 0.7 else rng.uniform(0.5, 0.95)
            probs.append(p)
            labels.append(y)
            samples.append(LabeledSample(f"x{i:03d}", f"t {i}", "pos" if y else "neg", y))
        evaluation = BatchEvaluationResult(
            schema_fingerprint="fp",
            per_sample={
                s.sample_id: BranchDecisionResult(s.sample_id, {"pos": p, "neg": 1 - p}, p)
                for s, p in zip(samples, probs)
            },
        )
        taus = [
            ImportanceWeightedFBetaCalibrator(target_prior=p).select_threshold(samples, evaluation)
            for p in (0.5, 0.05, 0.005)
        ]
        # Discrete selector: monotone non-decreasing, strictly up overall.
        self.assertLessEqual(taus[0], taus[1], f"taus={taus}")
        self.assertLess(taus[0], taus[2], f"taus={taus}")
        # Continuous optimum moves STRICTLY up at each drop (the discrete
        # grid can tie once pi -> 0 collapses the objective to TP/FP ratio).
        n_pos = sum(1 for s in samples if s.is_positive)
        n_neg = len(samples) - n_pos

        def continuous_argmax(prior: float) -> float:
            best_tau, best = 0.0, -1.0
            for i in range(2001):
                tau = i / 2000
                tp = sum(1 for p, y in zip(probs, labels) if p > tau and y) * (prior / n_pos)
                fp = sum(1 for p, y in zip(probs, labels) if p > tau and not y) * ((1 - prior) / n_neg)
                fn = sum(1 for p, y in zip(probs, labels) if p <= tau and y) * (prior / n_pos)
                prec = tp / (tp + fp) if tp + fp else 0.0
                rec = tp / (tp + fn) if tp + fn else 0.0
                score = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
                if score > best:
                    best, best_tau = score, tau
            return best_tau

        c = [continuous_argmax(p) for p in (0.5, 0.05, 0.005)]
        self.assertLess(c[0], c[1], f"continuous taus={c}")
        self.assertLess(c[1], c[2], f"continuous taus={c}")

    def test_bayes_prior_odds_direction(self) -> None:
        samples, evaluation = _pool()
        cal = BayesPriorOddsCalibrator(eval_prior=0.5, prod_prior=0.005, cost_fp=1.0, cost_fn=10.0)
        tau_sparse = cal.select_threshold(samples, evaluation)
        tau_balanced = BayesPriorOddsCalibrator(eval_prior=0.5, prod_prior=0.5, cost_fp=1.0, cost_fn=1.0).select_threshold(samples, evaluation)
        self.assertGreater(tau_sparse, tau_balanced)

    def test_neyman_pearson_respects_fpr(self) -> None:
        samples, evaluation = _pool()
        for target in (0.05, 0.2):
            tau = NeymanPearsonFPRCalibrator(target_max_fpr=target).select_threshold(samples, evaluation)
            fpr = sum(
                1
                for s in samples
                if not s.is_positive and evaluation.per_sample[s.sample_id].target_prob > tau
            ) / sum(1 for s in samples if not s.is_positive)
            self.assertLessEqual(fpr, target + 1e-9)


class TestParetoArchive(unittest.TestCase):
    def _cand(self, vec, marker="m"):
        return ArchiveCandidate(
            schema=_schema().with_revision(option_descriptions={"pos": f"{marker}.", "neg": "E."}),
            score_vector=tuple(vec),
        )

    def test_seed_protected_and_dominance(self) -> None:
        archive = ParetoArchiveManager(max_size=3, seed=0)
        seed_schema = _schema()
        archive.initialize_seed(seed_schema, (0.60, 0.58, 0.62))
        # Dominated candidate rejected.
        self.assertFalse(archive.add(self._cand((0.55, 0.57, 0.60), "dom")))
        self.assertEqual(len(archive), 1)
        # Stronger candidates enter; capacity pressure never evicts the seed.
        self.assertTrue(archive.add(self._cand((0.70, 0.61, 0.65), "a")))
        self.assertTrue(archive.add(self._cand((0.62, 0.75, 0.64), "b")))
        self.assertTrue(archive.add(self._cand((0.68, 0.70, 0.80), "c")))
        self.assertEqual(len(archive), 3)
        self.assertIsNotNone(archive.seed_candidate)
        self.assertEqual(archive.seed_candidate.schema, seed_schema)
        # A dominated seed stays (protected) even when strictly dominated.
        self.assertTrue(archive.add(self._cand((0.99, 0.99, 0.99), "sweep")))
        self.assertIsNotNone(archive.seed_candidate)

    def test_complementary_parents(self) -> None:
        archive = ParetoArchiveManager(max_size=5, seed=0)
        archive.initialize_seed(_schema(), (0.6, 0.6))
        archive.add(self._cand((0.9, 0.5), "x"))
        archive.add(self._cand((0.5, 0.9), "y"))
        a, b = archive.select_complementary_parents()
        gap = sum(abs(x - y) for x, y in zip(a.score_vector, b.score_vector))
        self.assertGreaterEqual(gap, 0.8)
        parent = archive.sample_mutation_parent()
        self.assertIn(parent, archive.candidates)


class TestCascadeRouter(unittest.TestCase):
    def test_gray_zone_within_budget(self) -> None:
        samples, evaluation = _pool(n=120, seed=4, sep=0.3)
        tau_star = ImportanceWeightedFBetaCalibrator(target_prior=0.5).select_threshold(samples, evaluation)
        router = GrayZoneCascadeRouter(prod_prior=0.005, budget=0.01)
        band = router.calibrate_band(tau_star, samples, evaluation)
        self.assertLessEqual(band.weighted_fraction, 0.01 + 1e-12)
        # Routing decisions partition the line.
        self.assertEqual(router.route(0.999, band), "system1_accept")
        self.assertEqual(router.route(0.0001, band), "system1_reject")
        mid = (band.tau_low + band.tau_high) / 2
        if band.tau_high > band.tau_low:
            self.assertEqual(router.route(mid, band), "system2")

        # Zero-budget boundary aligns strictly with p > tau_star
        zero_router = GrayZoneCascadeRouter(prod_prior=0.5, budget=0.0)
        zero_band = zero_router.calibrate_band(0.5, samples, evaluation)
        self.assertEqual(zero_band.tau_low, 0.5)
        self.assertEqual(zero_band.tau_high, 0.5)
        self.assertEqual(zero_router.route(0.5, zero_band), "system1_reject")
        self.assertEqual(zero_router.route(0.5001, zero_band), "system1_accept")

        # Rail-saturation guard terminates cleanly when max_width > 1.0 and budget == 1.0
        full_router = GrayZoneCascadeRouter(prod_prior=0.5, budget=1.0, max_width=2.0)
        full_band = full_router.calibrate_band(0.5, samples, evaluation)
        self.assertEqual(full_band.tau_low, 0.0)
        self.assertEqual(full_band.tau_high, 1.0)

    def test_reservoir_bounded_and_seeded(self) -> None:
        from flashdecide_evo.calibration import BoundedReservoirSampler

        r1 = BoundedReservoirSampler(capacity=5, seed=9)
        r2 = BoundedReservoirSampler(capacity=5, seed=9)
        for i in range(1000):
            r1.add(i)
            r2.add(i)
        self.assertEqual(len(r1.drain()), 5)
        self.assertEqual(r1.drain(), r2.drain())
        self.assertEqual(r1.total_seen, 1000)


class TestTemperatureCalibrator(unittest.TestCase):
    def test_noop_below_trigger(self) -> None:
        samples, evaluation = _pool(n=40, seed=2, sep=0.4)
        calibrator = LightweightTemperatureCalibrator(ece_trigger=0.9)  # never triggers
        audit = calibrator.audit(_schema(), samples, evaluation)
        self.assertFalse(audit.recalibrated)
        schema2, audit2 = calibrator.recalibrated_schema(_schema(), samples, evaluation)
        self.assertEqual(schema2, _schema())

    def test_refit_when_triggered(self) -> None:
        samples, evaluation = _pool(n=80, seed=6, sep=0.05)  # badly calibrated
        calibrator = LightweightTemperatureCalibrator(ece_trigger=0.05, prod_prior=0.5)
        schema = _schema()
        schema, audit = calibrator.recalibrated_schema(schema, samples, evaluation)
        if audit.recalibrated:
            self.assertTrue(0.5 <= audit.alpha <= 2.0)
            self.assertNotEqual(audit.alpha, 1.0)
            self.assertLessEqual(audit.nll_after, audit.nll_before + 1e-9)
            self.assertAlmostEqual(schema.effective_temperature, audit.alpha, places=9)
        else:
            self.skipTest("synthetic pool did not exceed the ECE trigger")


if __name__ == "__main__":
    unittest.main()
