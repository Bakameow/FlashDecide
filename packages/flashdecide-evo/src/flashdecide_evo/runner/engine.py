"""Track 4: idempotent ``EvolutionRunner`` — the end-to-end evolution loop.

Round pipeline (patent embodiment):

1. deterministic round batch from the pool (``SHA256(seed, round)`` order);
2. evaluate the current schema, extract violation pairs, update
   stubbornness counters with the previous round's margins;
3. System 2 diagnose-and-revise under the dual trust region
   (``DiagnoseThenReviseCoordinator``);
4. WAL-persist the Step-4 revision (schema dicts + batch ids + previous
   target probs — everything Step 5 needs to resume without System 2);
5. pool threshold calibration + validation scoring; monotonic acceptance
   with ``accept_tolerance_eps`` (rollback = no-op round), WAL outcome.

``EvolutionConfig.full_thesis`` additionally keeps the M-fold Pareto
archive, complementary crossover every ``crossover_interval`` rounds, the
prior-shift production threshold, the zero-cost temperature audit and the
gray-zone cascade band — all exported in the ``DeploymentArtifact``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from flashdecide_protocol import (
    BatchEvaluationResult,
    DecisionBackend,
    LayoutOrder,
    LabeledSample,
    ReflectionBackend,
    TypedOptionSchema,
)

from ..calibration.cascade_router import GrayZoneCascadeRouter
from ..calibration.temperature import LightweightTemperatureCalibrator
from ..calibration.thresholds import (
    BayesPriorOddsCalibrator,
    ImportanceWeightedFBetaCalibrator,
    NeymanPearsonFPRCalibrator,
)
from ..config import EvolutionConfig, ThresholdStrategyKind
from ..data.pool import StratifiedPoolManager
from ..data.splits import DatasetSplits
from ..pareto.archive import ArchiveCandidate, ParetoArchiveManager
from ..pareto.metrics import f_beta, precision_recall_fpr, tie_aware_auroc
from ..reflection.constraints import (
    AdaptiveEditDistanceConstraint,
    AnchorKLTrustRegionConstraint,
    ConstraintChain,
    SchemaStructureConstraint,
)
from ..reflection.engine import DiagnoseThenReviseCoordinator
from ..signals.stubbornness import StubbornnessTracker
from ..signals.violation_pairs import ViolationPairExtractor
from .wal import JsonlWalStore, RoundRecord

__all__ = ["EvolutionRunner", "DeploymentArtifact", "RoundReport"]


@dataclass(frozen=True)
class DeploymentArtifact:
    """Production bundle exported after evolution."""

    schema: TypedOptionSchema
    threshold: float
    cascade_band: Tuple[float, float]
    temperature_alpha: float
    val_f1: float
    fold_aurocs: Tuple[float, ...]
    rounds_run: int
    accepted_rounds: Tuple[int, ...]
    config_snapshot: Dict[str, object]

    def to_dict(self) -> Dict[str, object]:
        return {
            "schema": self.schema.to_dict(),
            "threshold": self.threshold,
            "cascade_band": list(self.cascade_band),
            "temperature_alpha": self.temperature_alpha,
            "val_f1": self.val_f1,
            "fold_aurocs": list(self.fold_aurocs),
            "rounds_run": self.rounds_run,
            "accepted_rounds": list(self.accepted_rounds),
            "config_snapshot": dict(self.config_snapshot),
        }


@dataclass
class RoundReport:
    round_idx: int
    accepted: bool
    reason: str
    n_pairs: int
    val_f1: float = 0.0
    retries_used: int = 0
    crossover: bool = False


def _f1_at_threshold(
    evaluation: BatchEvaluationResult, samples: Sequence[LabeledSample], tau: float
) -> float:
    labels, preds = [], []
    for s in samples:
        res = evaluation.per_sample.get(s.sample_id)
        if res is None:
            continue
        labels.append(s.is_positive)
        preds.append(float(res.target_prob) > tau)
    precision, recall, _ = precision_recall_fpr(labels, preds)
    return f_beta(precision, recall, beta=1.0)


def _fold_aurocs(
    backend: DecisionBackend,
    schema: TypedOptionSchema,
    folds: Sequence[Sequence[LabeledSample]],
) -> Tuple[float, ...]:
    out = []
    for fold in folds:
        evaluation = backend.evaluate_schema(schema, fold)
        scores, labels = [], []
        for s in fold:
            if s.sample_id in evaluation.per_sample:
                scores.append(evaluation.per_sample[s.sample_id].target_prob)
                labels.append(s.is_positive)
        out.append(tie_aware_auroc(scores, labels) if all([any(labels), any(not b for b in labels)]) else 0.5)
    return tuple(out)


class EvolutionRunner:
    """Idempotent evolution loop over a frozen data split."""

    def __init__(
        self,
        config: EvolutionConfig,
        *,
        splits: DatasetSplits,
        initial_schema: TypedOptionSchema,
        decision_backend: DecisionBackend,
        reflection_backend: ReflectionBackend,
        wal: JsonlWalStore,
        pool_manager: StratifiedPoolManager | None = None,
    ) -> None:
        self.config = config
        self.splits = splits
        self.schema = initial_schema
        self.backend = decision_backend
        self.reflection = reflection_backend
        self.wal = wal
        self.pool_manager = pool_manager or StratifiedPoolManager(seed=config.seed)

        self.stubbornness = StubbornnessTracker(
            decay_lambda=config.stubborn_decay_lambda, min_margin=config.stubborn_min_margin
        )
        self.extractor = ViolationPairExtractor(
            top_k=config.top_k_pairs,
            num_clusters=config.num_semantic_clusters,
            stubbornness=self.stubbornness,
            enable_shared_sample_merge=config.enable_shared_sample_merge,
            cluster_seed=config.seed,
        )
        self.chain = ConstraintChain(
            [
                SchemaStructureConstraint(),
                AdaptiveEditDistanceConstraint(
                    max_abs=config.max_edit_distance_abs, ratio=config.max_edit_distance_ratio
                ),
                AnchorKLTrustRegionConstraint(
                    max_kl=config.max_anchor_kl, max_flip_rate=config.max_anchor_flip_rate
                ),
            ]
        )
        self.coordinator = DiagnoseThenReviseCoordinator(
            reflection_backend, self.chain, max_constraint_retries=config.max_constraint_retries
        )
        self.archive = (
            ParetoArchiveManager(max_size=config.pareto_max_size, seed=config.seed)
            if config.enable_pareto_archive
            else None
        )
        if self.archive is not None:
            seed_aurocs = _fold_aurocs(self.backend, self.schema, self.splits.val_folds)
            self.archive.initialize_seed(self.schema, seed_aurocs)

        if config.threshold_strategy == ThresholdStrategyKind.IMPORTANCE_WEIGHTED_FBETA:
            self.calibrator = ImportanceWeightedFBetaCalibrator(
                target_prior=config.prod_prior, beta=config.f_beta
            )
        elif config.threshold_strategy == ThresholdStrategyKind.BAYES_PRIOR_ODDS:
            self.calibrator = BayesPriorOddsCalibrator(
                eval_prior=config.eval_prior,
                prod_prior=config.prod_prior,
                cost_fp=config.cost_fp,
                cost_fn=config.cost_fn,
            )
        else:
            self.calibrator = NeymanPearsonFPRCalibrator(target_max_fpr=config.target_max_fpr)

        self.temperature_calibrator = LightweightTemperatureCalibrator(
            eval_prior=config.eval_prior,
            prod_prior=config.prod_prior,
            ece_trigger=config.ece_recalibration_trigger,
        )
        self.cascade = GrayZoneCascadeRouter(
            prod_prior=config.prod_prior, budget=config.system2_cascade_budget, seed=config.seed
        )
        self.rounds: List[RoundReport] = []
        self._prev_target_probs: Dict[str, float] = {}
        self._best_val_f1 = -1.0

    # ------------------------------------------------------------------ #
    def _anchor_probs(self, schema: TypedOptionSchema) -> Dict[str, Dict[str, float]]:
        evaluation = self.backend.evaluate_schema(schema, self.splits.anchor)
        return {
            sid: dict(res.probs) for sid, res in evaluation.per_sample.items()
        }

    def _batch_for_round(self, round_idx: int) -> Tuple[LabeledSample, ...]:
        batches = self.pool_manager.pool_batches(
            self.splits.pool, batch_size=self.config.batch_size, round_idx=round_idx
        )
        if not batches:
            return tuple(self.splits.pool)
        return batches[round_idx % len(batches)]

    # ------------------------------------------------------------------ #
    def run(self, *, max_rounds: Optional[int] = None) -> DeploymentArtifact:
        rounds = self.config.max_rounds if max_rounds is None else int(max_rounds)
        records = self.wal.load()
        finalized = {r.round_idx for r in records if r.stage == "outcome"}
        start_round = (max(finalized) + 1) if finalized else 0
        pending = self.wal.pending_revision()
        # Replay finalized outcomes to restore in-memory evolution state
        # (accepted schemas + best validation score) before resuming.
        step4_by_round = {
            r.round_idx: r for r in records if r.stage == "step4_revision"
        }
        for record in sorted(records, key=lambda r: r.round_idx):
            if record.stage != "outcome" or not record.payload.get("accepted"):
                continue
            step4 = step4_by_round.get(record.round_idx)
            if step4 is not None:
                self.schema = TypedOptionSchema.from_dict(step4.payload["candidate_schema"])
                self._best_val_f1 = max(self._best_val_f1, float(record.payload.get("val_f1") or 0.0))

        no_improvement = 0
        for round_idx in range(start_round, rounds):
            if pending is not None and pending.round_idx == round_idx:
                report = self._resume_step5(pending)
                pending = None
            else:
                report = self._run_round(round_idx)
            self.rounds.append(report)
            if report.accepted:
                no_improvement = 0
            else:
                no_improvement += 1
            if no_improvement >= self.config.early_stop_patience:
                break
        return self._export_artifact(rounds_executed=len(self.rounds) + len(finalized))

    # ------------------------------------------------------------------ #
    def _run_round(self, round_idx: int) -> RoundReport:
        batch = self._batch_for_round(round_idx)
        evaluation = self.backend.evaluate_schema(self.schema, batch)
        for sid, res in evaluation.per_sample.items():
            self._prev_target_probs.setdefault(sid, float(res.target_prob))

        # Signals: stubbornness updated against the previous margins.
        raw = self.extractor._raw_pairs(self.schema, batch, evaluation)
        prev_q = self._prev_target_probs
        for pair in raw:
            old = (prev_q.get(pair.neg_id, pair.raw_margin + 1.0) - prev_q.get(pair.pos_id, 0.0))
            self.stubbornness.observe_pair(
                pair.neg_id, pair.pos_id, old, pair.raw_margin
            )
        pairs = self.extractor.extract(self.schema, batch, evaluation)
        for sid, res in evaluation.per_sample.items():
            self._prev_target_probs[sid] = float(res.target_prob)

        use_crossover = (
            self.config.enable_crossover
            and self.archive is not None
            and len(self.archive) >= 2
            and round_idx > 0
            and round_idx % self.config.crossover_interval == 0
        )
        anchor_old = self._anchor_probs(self.schema)
        if use_crossover:
            parent_a, parent_b = self.archive.select_complementary_parents()
            outcome = self.coordinator.crossover_revise(
                parent_a.schema,
                parent_b.schema,
                list(parent_a.score_vector),
                list(parent_b.score_vector),
                anchor_old_probs=anchor_old,
                evaluate_anchor=self._anchor_probs,
                reference_schema=self.schema,
            )
        else:
            outcome = self.coordinator.revise(
                self.schema,
                pairs,
                {"n_pairs": len(pairs), "round": round_idx},
                anchor_old_probs=anchor_old,
                evaluate_anchor=self._anchor_probs,
            )

        self.wal.append(
            RoundRecord(
                round_idx=round_idx,
                stage="step4_revision",
                payload={
                    "base_schema": self.schema.to_dict(),
                    "candidate_schema": outcome.schema.to_dict(),
                    "batch_ids": [s.sample_id for s in batch],
                    "pair_ids": [[p.neg_sample.sample_id, p.pos_sample.sample_id] for p in pairs],
                    "prev_target_probs": {
                        sid: self._prev_target_probs.get(sid, 0.0) for s in batch for sid in [s.sample_id]
                    },
                    "crossover": use_crossover,
                    "retries_used": outcome.retries_used,
                },
            )
        )
        if not outcome.accepted:
            # Trust-region / structure rejection after retries: no-op rollback.
            self.wal.append(
                RoundRecord(
                    round_idx=round_idx,
                    stage="outcome",
                    payload={
                        "accepted": False,
                        "reason": "constraint_rejection_rollback",
                        "n_pairs": len(pairs),
                        "chosen_threshold": None,
                        "val_f1": None,
                        "fold_aurocs": [],
                        "crossover": use_crossover,
                        "retries_used": outcome.retries_used,
                        "resumed": False,
                    },
                )
            )
            return RoundReport(
                round_idx=round_idx,
                accepted=False,
                reason="constraint_rejection_rollback",
                n_pairs=len(pairs),
                retries_used=outcome.retries_used,
                crossover=use_crossover,
            )
        return self._step5(round_idx, self.schema, outcome.schema, outcome.retries_used, use_crossover)

    # ------------------------------------------------------------------ #
    def _resume_step5(self, record: RoundRecord) -> RoundReport:
        """Crash recovery: jump to Step 5 with the persisted candidate."""
        base = TypedOptionSchema.from_dict(record.payload["base_schema"])
        candidate = TypedOptionSchema.from_dict(record.payload["candidate_schema"])
        crossover = bool(record.payload.get("crossover", False))
        retries = int(record.payload.get("retries_used", 0))
        self._prev_target_probs.update(
            {k: float(v) for k, v in record.payload.get("prev_target_probs", {}).items()}
        )
        return self._step5(record.round_idx, base, candidate, retries, crossover, resumed=True)

    def _step5(
        self,
        round_idx: int,
        base: TypedOptionSchema,
        candidate: TypedOptionSchema,
        retries_used: int,
        crossover: bool,
        resumed: bool = False,
    ) -> RoundReport:
        # Constraint verdict for the candidate (trust region re-check when
        # resumed — System 2 is NOT re-invoked).
        if resumed:
            anchor_old = self._anchor_probs(base)
            anchor_new = self._anchor_probs(candidate)
            from flashdecide_protocol import ConstraintContext

            ok_post, checks = self.chain.validate_post_inference(
                base, candidate,
                ConstraintContext(anchor_old_probs=anchor_old, anchor_new_probs=anchor_new),
            )
            accepted_by_constraints = ok_post
        else:
            ok_post = True  # coordinator already gated acceptance
            accepted_by_constraints = True

        pool_eval = self.backend.evaluate_schema(candidate, self.splits.pool)
        tau = self.calibrator.select_threshold(self.splits.pool, pool_eval)
        val_eval = self.backend.evaluate_schema(candidate, self.splits.val)
        val_f1 = _f1_at_threshold(val_eval, self.splits.val, tau)
        fold_aurocs = _fold_aurocs(self.backend, candidate, self.splits.val_folds)

        accepted = False
        reason = "constraint_rejection_rollback"
        if accepted_by_constraints:
            if self.archive is not None:
                self.archive.add(
                    ArchiveCandidate(schema=candidate, score_vector=fold_aurocs)
                )
            if val_f1 > self._best_val_f1 + self.config.accept_tolerance_eps:
                accepted = True
                reason = "monotonic_improvement"
                self.schema = candidate
                self._best_val_f1 = val_f1
            else:
                reason = "no_val_improvement_rollback"

        self.wal.append(
            RoundRecord(
                round_idx=round_idx,
                stage="outcome",
                payload={
                    "accepted": accepted,
                    "reason": reason,
                    "n_pairs": 0 if resumed else None,
                    "chosen_threshold": tau,
                    "val_f1": val_f1,
                    "fold_aurocs": list(fold_aurocs),
                    "crossover": crossover,
                    "retries_used": retries_used,
                    "resumed": resumed,
                },
            )
        )
        return RoundReport(
            round_idx=round_idx,
            accepted=accepted,
            reason=reason,
            n_pairs=0,
            val_f1=val_f1,
            retries_used=retries_used,
            crossover=crossover,
        )

    # ------------------------------------------------------------------ #
    def _export_artifact(self, *, rounds_executed: int) -> DeploymentArtifact:
        schema = self.schema
        pool_eval = self.backend.evaluate_schema(schema, self.splits.pool)
        tau = self.calibrator.select_threshold(self.splits.pool, pool_eval)

        temperature_alpha = 1.0
        if self.config.enable_post_temp_recalibration:
            schema, audit = self.temperature_calibrator.recalibrated_schema(
                schema, self.splits.pool, pool_eval
            )
            temperature_alpha = audit.alpha
            pool_eval = self.backend.evaluate_schema(schema, self.splits.pool)
            tau = self.calibrator.select_threshold(self.splits.pool, pool_eval)

        band = self.cascade.calibrate_band(tau, self.splits.pool, pool_eval)
        fold_aurocs = _fold_aurocs(self.backend, schema, self.splits.val_folds)
        val_eval = self.backend.evaluate_schema(schema, self.splits.val)
        # Accepted rounds come from the WAL (survives crash-restart sessions).
        accepted_rounds = sorted(
            {
                r.round_idx
                for r in self.wal.load()
                if r.stage == "outcome" and r.payload.get("accepted")
            }
            | {r.round_idx for r in self.rounds if r.accepted}
        )
        return DeploymentArtifact(
            schema=schema,
            threshold=tau,
            cascade_band=(band.tau_low, band.tau_high),
            temperature_alpha=temperature_alpha,
            val_f1=_f1_at_threshold(val_eval, self.splits.val, tau),
            fold_aurocs=fold_aurocs,
            rounds_run=rounds_executed,
            accepted_rounds=tuple(accepted_rounds),
            config_snapshot={
                "seed": self.config.seed,
                "mode": "full_thesis" if self.config.enable_pareto_archive else "patent_baseline",
                "threshold_strategy": self.config.threshold_strategy.value,
                "prod_prior": self.config.prod_prior,
            },
        )
