"""Track 4: idempotent ``EvolutionRunner`` — the end-to-end evolution loop.

Round pipeline (patent embodiment + thesis extensions):

0. baseline initialization on ``initial_schema`` (``m^(0)``): calibrate
   validation threshold on ``pool`` under ``eval_prior`` and establish
   initial ``_best_val_f1`` on ``val``;
1. deterministic round batch from the pool (``SHA256(seed, round)`` order);
2. evaluate the parent schema (``self.schema`` in baseline mode, or a sampled
   Pareto archive parent in ``full_thesis`` mode) and extract active violation
   pairs ``V_t^*``;
3. System 2 diagnose-and-revise (or complementary crossover) under the dual
   trust region (``DiagnoseThenReviseCoordinator``);
4. WAL-persist the Step-4 revision (parent/candidate schemas, batch & pair ids,
   old violation margins — everything Step 5 needs to resume without System 2);
5. evaluate candidate on ``pool`` + ``val``, update ``StubbornnessTracker`` on
   the active violation pairs ``V_t^*`` comparing parent vs candidate margins,
   apply Patent Eq. (8) monotonic acceptance
   ``val_f1 >= _best_val_f1 - accept_tolerance_eps`` with ``early_stop_min_delta``
   stagnation tracking, update Pareto archive, and persist WAL outcome.

At export, ``DeploymentArtifact`` calibrates the production ``threshold`` and
``cascade_band`` under ``prod_prior`` (plus optional zero-cost temperature
recalibration on cached logits) while reporting ``val_f1`` under ``eval_prior``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from flashdecide_protocol import (
    BatchEvaluationResult,
    ConstraintContext,
    DecisionBackend,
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
from .clauses import ClauseReflection
from .precision import RecallAtPrecision
from .search import GuidedReflection, SearchConfig, choose_revision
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
    significant_gain: bool = False


def _f1_at_threshold(
    evaluation: BatchEvaluationResult,
    samples: Sequence[LabeledSample],
    tau: float,
    *,
    beta: float = 1.0,
) -> float:
    labels, preds = [], []
    for s in samples:
        res = evaluation.per_sample.get(s.sample_id)
        if res is None:
            continue
        labels.append(s.is_positive)
        preds.append(float(res.target_prob) > tau)
    precision, recall, _ = precision_recall_fpr(labels, preds)
    return f_beta(precision, recall, beta=beta)


def _fold_aurocs(
    backend: DecisionBackend,
    schema: TypedOptionSchema,
    folds: Sequence[Sequence[LabeledSample]],
    *,
    val_eval: BatchEvaluationResult | None = None,
) -> Tuple[float, ...]:
    out = []
    for fold in folds:
        evaluation = (
            val_eval
            if (val_eval is not None and all(s.sample_id in val_eval.per_sample for s in fold))
            else backend.evaluate_schema(schema, fold)
        )
        scores, labels = [], []
        for s in fold:
            if s.sample_id in evaluation.per_sample:
                scores.append(evaluation.per_sample[s.sample_id].target_prob)
                labels.append(s.is_positive)
        has_both = any(labels) and any(not b for b in labels)
        out.append(tie_aware_auroc(scores, labels) if has_both else 0.5)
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
        self.initial_schema = initial_schema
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
        self.extractor.fit_pool_clusters(self.splits.pool)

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
            GuidedReflection(reflection_backend) if isinstance(config, SearchConfig) else reflection_backend,
            self.chain, max_constraint_retries=config.max_constraint_retries
        )
        self.archive = (
            ParetoArchiveManager(max_size=config.pareto_max_size, seed=config.seed)
            if config.enable_pareto_archive
            else None
        )
        if self.archive is not None:
            seed_aurocs = _fold_aurocs(self.backend, self.schema, self.splits.val_folds)
            self.archive.initialize_seed(self.schema, seed_aurocs)

        # Validation acceptance calibrates at eval_prior (matching splits.val),
        # while deployment bundle export calibrates at prod_prior.
        self.eval_calibrator = ImportanceWeightedFBetaCalibrator(
            target_prior=config.eval_prior, beta=config.f_beta
        )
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

        self.precision_policy = None
        if isinstance(config, SearchConfig) and config.precision_floor is not None:
            self.precision_policy = RecallAtPrecision(config.precision_floor, config.target_prevalence)
            self.eval_calibrator = self.calibrator = self.precision_policy
        self.temperature_calibrator = LightweightTemperatureCalibrator(
            eval_prior=config.eval_prior,
            prod_prior=config.prod_prior,
            ece_trigger=config.ece_recalibration_trigger,
        )
        self.cascade = GrayZoneCascadeRouter(
            prod_prior=config.prod_prior, budget=config.system2_cascade_budget, seed=config.seed
        )
        self.rounds: List[RoundReport] = []
        self._last_active_pairs: List[Tuple[str, str, float]] = []
        self._last_n_pairs: int = 0
        self._best_val_f1 = -1.0
        self._best_selection = -1.0
        self._best_schema = initial_schema
        self._previous_search = {}

    # ------------------------------------------------------------------ #
    def _ensure_baseline_initialized(self) -> None:
        if self._best_val_f1 >= 0.0:
            return
        pool_eval = self.backend.evaluate_schema(self.initial_schema, self.splits.pool)
        val_tau = self.eval_calibrator.select_threshold(self.splits.pool, pool_eval)
        val_eval = self.backend.evaluate_schema(self.initial_schema, self.splits.val)
        self._best_val_f1 = _f1_at_threshold(
            val_eval, self.splits.val, val_tau, beta=self.config.f_beta
        )

        self._best_selection = self._selection_score(val_eval, val_tau, self._best_val_f1)

    def _selection_score(self, evaluation, tau, f1):
        if self.precision_policy is None:
            return f1
        return self.precision_policy.metrics(self.splits.val, evaluation, tau)["qualified_recall"] or 0.0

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
        self._ensure_baseline_initialized()
        rounds = self.config.max_rounds if max_rounds is None else int(max_rounds)
        records = self.wal.load()
        requested_floor = getattr(self.config, "precision_floor", None)
        if any(r.payload.get("precision_floor") != requested_floor
               or r.payload.get("target_prevalence") != getattr(self.config, "target_prevalence", None)
               for r in records if r.stage == "step4_revision"):
            raise ValueError("Incompatible precision objective in WAL. Start a fresh run.")
        finalized = {r.round_idx for r in records if r.stage == "outcome"}
        start_round = (max(finalized) + 1) if finalized else 0
        pending = self.wal.pending_revision()

        # Replay finalized outcomes to restore in-memory evolution state
        # (accepted schemas, stubbornness, Pareto archive & RNG, early-stop counter).
        step4_by_round = {
            r.round_idx: r for r in records if r.stage == "step4_revision"
        }
        outcome_by_round = {
            r.round_idx: r for r in records if r.stage == "outcome"
        }
        no_improvement = 0
        for r_idx in sorted(finalized):
            record = outcome_by_round[r_idx]
            step4 = step4_by_round.get(r_idx)
            if step4 is not None and self.archive is not None:
                if not step4.payload.get("crossover", False):
                    self.archive.sample_mutation_parent()
                fold_aurocs = record.payload.get("fold_aurocs") or []
                if (
                    record.payload.get("reason") != "constraint_rejection_rollback"
                    and fold_aurocs
                ):
                    cand_schema = TypedOptionSchema.from_dict(step4.payload["candidate_schema"])
                    self.archive.add(
                        ArchiveCandidate(
                            schema=cand_schema,
                            score_vector=tuple(float(x) for x in fold_aurocs),
                        )
                    )
            snap = record.payload.get("stubbornness")
            if isinstance(snap, dict):
                self.stubbornness.load_snapshot(snap)
            if record.payload.get("accepted") and step4 is not None:
                self.schema = TypedOptionSchema.from_dict(step4.payload["candidate_schema"])
                val_score = float(record.payload.get("val_f1") or 0.0)
                score = record.payload["selection_score"] if self.precision_policy else val_score
                if score > self._best_selection:
                    self._best_selection = score
                    self._best_val_f1 = val_score
                    self._best_schema = self.schema
            self._previous_search = {
                "previous_accepted": int(bool(record.payload.get("accepted"))),
                "previous_failed_pool_screen": int(record.payload.get("reason") == "no_pool_improvement"),
            }
            if record.payload.get("significant_gain", bool(record.payload.get("accepted"))):
                no_improvement = 0
            else:
                no_improvement += 1

        for round_idx in range(start_round, rounds):
            if no_improvement >= self.config.early_stop_patience:
                break
            if pending is not None and pending.round_idx == round_idx:
                report = self._resume_step5(pending)
                pending = None
            else:
                report = self._run_round(round_idx)
            self.rounds.append(report)
            self._previous_search = {
                "previous_accepted": int(report.accepted),
                "previous_failed_pool_screen": int(report.reason == "no_pool_improvement"),
            }
            if report.significant_gain:
                no_improvement = 0
            else:
                no_improvement += 1
            if no_improvement >= self.config.early_stop_patience:
                break
        return self._export_artifact(rounds_executed=len(self.rounds) + len(finalized))

    # ------------------------------------------------------------------ #
    def _run_round(self, round_idx: int) -> RoundReport:
        batch = self._batch_for_round(round_idx)
        use_crossover = (
            self.config.enable_crossover
            and self.archive is not None
            and len(self.archive) >= 2
            and round_idx > 0
            and round_idx % self.config.crossover_interval == 0
        )

        if use_crossover:
            parent_a, parent_b = self.archive.select_complementary_parents()
            base_schema = parent_a.schema
        elif self.archive is not None:
            base_schema = self.archive.sample_mutation_parent().schema
        else:
            base_schema = self.schema

        stats = {"round": round_idx}
        if isinstance(self.config, SearchConfig):
            # Mine pairs across the pool, not just a small batch. The extractor
            # bounds the prompt by top_k_pairs and limits repeated noisy cases.
            batch = self.splits.pool
        evaluation = self.backend.evaluate_schema(base_schema, batch)
        if isinstance(self.config, SearchConfig):
            tau = self.eval_calibrator.select_threshold(batch, evaluation)
            y = [s.is_positive for s in batch]
            pred = [evaluation.per_sample[s.sample_id].target_prob > tau for s in batch]
            stats.update(self._previous_search)
            if self.precision_policy is not None:
                stats["precision_floor"] = self.precision_policy.floor
                if self.precision_policy.target is not None:
                    stats["target_prevalence"] = self.precision_policy.target
            stats.update(pool_fp=sum(p and not t for p, t in zip(pred, y)),
                         pool_fn=sum(t and not p for p, t in zip(pred, y)),
                         pool_positive=sum(y), pool_total=len(y), max_pool_fpr=self.config.max_pool_fpr)
        pairs = self.extractor.extract(base_schema, batch, evaluation)
        stats["n_pairs"] = len(pairs)
        active_pairs = [
            (p.neg_sample.sample_id, p.pos_sample.sample_id, float(p.raw_margin))
            for p in pairs
        ]
        self._last_active_pairs = active_pairs
        self._last_n_pairs = len(pairs)

        anchor_old = self._anchor_probs(base_schema)
        if use_crossover:
            outcome = self.coordinator.crossover_revise(
                parent_a.schema,
                parent_b.schema,
                list(parent_a.score_vector),
                list(parent_b.score_vector),
                anchor_old_probs=anchor_old,
                evaluate_anchor=self._anchor_probs,
                reference_schema=base_schema,
            )
        else:
            outcome = self.coordinator.revise(
                base_schema,
                pairs,
                stats,
                anchor_old_probs=anchor_old,
                evaluate_anchor=self._anchor_probs,
            )

        search_trace = []
        rejection = "constraint_rejection_rollback"
        if isinstance(self.config, SearchConfig) and outcome.proposal is not None:
            selected, search_trace = choose_revision(
                self, base_schema, outcome.proposal.revised_schema, anchor_old
            )
            outcome.accepted = selected is not None
            outcome.schema = selected if selected is not None else base_schema
            if len(search_trace) > 1:
                rejection = "no_pool_improvement"

        self.wal.append(
            RoundRecord(
                round_idx=round_idx,
                stage="step4_revision",
                payload={
                    "base_schema": base_schema.to_dict(),
                    "search_trace": search_trace,
                    "precision_floor": getattr(self.config, "precision_floor", None),
                    "target_prevalence": getattr(self.config, "target_prevalence", None),
                    **({"clause_parent": base_schema.content_fingerprint(),
                        "clause_edits": self.reflection.last_edits}
                       if isinstance(self.reflection, ClauseReflection) else {}),
                    "rejection": None if outcome.accepted else rejection,
                    "candidate_schema": outcome.schema.to_dict(),
                    "batch_ids": [s.sample_id for s in batch],
                    "pair_ids": [[p.neg_sample.sample_id, p.pos_sample.sample_id] for p in pairs],
                    "active_pairs": [[n_id, p_id, m] for n_id, p_id, m in active_pairs],
                    "crossover": use_crossover,
                    "retries_used": outcome.retries_used,
                },
            )
        )
        if not outcome.accepted:
            return self._reject(round_idx, rejection, outcome.retries_used, use_crossover)
        return self._step5(
            round_idx, base_schema, outcome.schema, outcome.retries_used, use_crossover
        )

    def _reject(self, round_idx, reason, retries, crossover, resumed=False):
        self.wal.append(RoundRecord(round_idx=round_idx, stage="outcome", payload={
            "accepted": False, "significant_gain": False, "reason": reason,
            "n_pairs": self._last_n_pairs, "chosen_threshold": None,
            "val_f1": None, "fold_aurocs": [], "crossover": crossover,
            "retries_used": retries, "stubbornness": self.stubbornness.snapshot(),
            "resumed": resumed,
        }))
        return RoundReport(round_idx=round_idx, accepted=False, reason=reason,
                           n_pairs=self._last_n_pairs, retries_used=retries, crossover=crossover)

    def _resume_step5(self, record: RoundRecord) -> RoundReport:
        """Crash recovery: jump to Step 5 with the persisted candidate."""
        base = TypedOptionSchema.from_dict(record.payload["base_schema"])
        candidate = TypedOptionSchema.from_dict(record.payload["candidate_schema"])
        crossover = bool(record.payload.get("crossover", False))
        retries = int(record.payload.get("retries_used", 0))
        if self.archive is not None and not crossover:
            self.archive.sample_mutation_parent()
        raw_active = record.payload.get("active_pairs") or []
        self._last_active_pairs = [
            (str(item[0]), str(item[1]), float(item[2])) for item in raw_active
        ]
        self._last_n_pairs = len(record.payload.get("pair_ids") or self._last_active_pairs)
        if record.payload.get("rejection"):
            return self._reject(record.round_idx, record.payload["rejection"], retries, crossover, True)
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
        if resumed:
            ok_pre, _ = self.chain.validate_pre_inference(base, candidate)
            if ok_pre:
                anchor_old = self._anchor_probs(base)
                anchor_new = self._anchor_probs(candidate)
                ok_post, _ = self.chain.validate_post_inference(
                    base,
                    candidate,
                    ConstraintContext(anchor_old_probs=anchor_old, anchor_new_probs=anchor_new),
                )
                accepted_by_constraints = ok_post
            else:
                accepted_by_constraints = False
        else:
            accepted_by_constraints = True

        pool_eval = self.backend.evaluate_schema(candidate, self.splits.pool)
        if accepted_by_constraints:
            for neg_id, pos_id, old_margin in self._last_active_pairs:
                neg_res = pool_eval.per_sample.get(neg_id)
                pos_res = pool_eval.per_sample.get(pos_id)
                if neg_res is not None and pos_res is not None:
                    new_margin = float(neg_res.target_prob) - float(pos_res.target_prob)
                    self.stubbornness.observe_pair(neg_id, pos_id, old_margin, new_margin)

        val_tau = self.eval_calibrator.select_threshold(self.splits.pool, pool_eval)
        val_eval = self.backend.evaluate_schema(candidate, self.splits.val)
        val_f1 = _f1_at_threshold(
            val_eval, self.splits.val, val_tau, beta=self.config.f_beta
        )
        fold_aurocs = _fold_aurocs(
            self.backend, candidate, self.splits.val_folds, val_eval=val_eval
        )

        accepted = False
        significant_gain = False
        reason = "constraint_rejection_rollback"
        score = self._selection_score(val_eval, val_tau, val_f1)
        prev_best = self._best_selection
        if accepted_by_constraints:
            if self.archive is not None:
                self.archive.add(
                    ArchiveCandidate(schema=candidate, score_vector=fold_aurocs)
                )
            # Use the configured objective and never accept a precision violation.
            if self.precision_policy and score == 0:
                reason = "precision_floor_missed"
            elif score >= prev_best - self.config.accept_tolerance_eps:
                accepted = True
                significant_gain = (score - prev_best) >= self.config.early_stop_min_delta
                reason = "monotonic_improvement"
                self.schema = candidate
                if score > self._best_selection:
                    self._best_selection = score
                    self._best_val_f1 = val_f1
                    self._best_schema = candidate
            else:
                reason = "no_val_improvement_rollback"

        n_pairs = self._last_n_pairs
        self.wal.append(
            RoundRecord(
                round_idx=round_idx,
                stage="outcome",
                payload={
                    "accepted": accepted,
                    "significant_gain": significant_gain,
                    "reason": reason,
                    "n_pairs": n_pairs,
                    "chosen_threshold": val_tau,
                    "val_f1": val_f1,
                    "selection_score": score,
                    **({"precision_metrics": self.precision_policy.metrics(self.splits.val, val_eval, val_tau)}
                       if self.precision_policy else {}),
                    "fold_aurocs": list(fold_aurocs),
                    "crossover": crossover,
                    "retries_used": retries_used,
                    "stubbornness": self.stubbornness.snapshot(),
                    "resumed": resumed,
                },
            )
        )
        return RoundReport(
            round_idx=round_idx,
            accepted=accepted,
            reason=reason,
            n_pairs=n_pairs,
            val_f1=val_f1,
            retries_used=retries_used,
            crossover=crossover,
            significant_gain=significant_gain,
        )

    # ------------------------------------------------------------------ #
    def _export_artifact(self, *, rounds_executed: int) -> DeploymentArtifact:
        schema = self._best_schema if isinstance(self.config, SearchConfig) else self.schema
        pool_eval = self.backend.evaluate_schema(schema, self.splits.pool)

        temperature_alpha = 1.0
        if self.config.enable_post_temp_recalibration:
            schema, audit = self.temperature_calibrator.recalibrated_schema(
                schema, self.splits.pool, pool_eval
            )
            temperature_alpha = audit.alpha
            if audit.recalibrated:
                pool_eval = self.backend.evaluate_schema(schema, self.splits.pool)

        prod_tau = self.calibrator.select_threshold(self.splits.pool, pool_eval)
        val_tau = self.eval_calibrator.select_threshold(self.splits.pool, pool_eval)
        band = self.cascade.calibrate_band(prod_tau, self.splits.pool, pool_eval)
        val_eval = self.backend.evaluate_schema(schema, self.splits.val)
        fold_aurocs = _fold_aurocs(
            self.backend, schema, self.splits.val_folds, val_eval=val_eval
        )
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
            threshold=prod_tau,
            cascade_band=(band.tau_low, band.tau_high),
            temperature_alpha=temperature_alpha,
            val_f1=_f1_at_threshold(
                val_eval, self.splits.val, val_tau, beta=self.config.f_beta
            ),
            fold_aurocs=fold_aurocs,
            rounds_run=rounds_executed,
            accepted_rounds=tuple(accepted_rounds),
            config_snapshot={
                "seed": self.config.seed,
                "mode": ("search_thesis" if isinstance(self.config, SearchConfig)
                         else "full_thesis" if self.config.enable_pareto_archive else "patent_baseline"),
                **({"search_width": self.config.search_width, "max_pool_fpr": self.config.max_pool_fpr}
                   if isinstance(self.config, SearchConfig) else {}),
                "threshold_strategy": ("recall_at_precision" if self.precision_policy
                                       else self.config.threshold_strategy.value),
                **({"precision_floor": self.precision_policy.floor,
                    "target_prevalence": self.precision_policy.target,
                    "validation": self.precision_policy.metrics(self.splits.val, val_eval, val_tau)}
                   if self.precision_policy else {}),
                "eval_prior": self.config.eval_prior,
                "prod_prior": self.config.prod_prior,
            },
        )
