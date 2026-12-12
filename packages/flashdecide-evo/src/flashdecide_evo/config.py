"""Unified orthogonal configuration & ablation switches for flashdecide-evo.

FROZEN CONTRACT FILE: All enhancements must be controllable via EvolutionConfig
without hardcoded branches, supporting 1-click degeneration to the patent baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ThresholdStrategyKind(str, Enum):
    IMPORTANCE_WEIGHTED_FBETA = "importance_weighted_fbeta"
    BAYES_PRIOR_ODDS = "bayes_prior_odds"
    NEYMAN_PEARSON_FPR = "neyman_pearson_fpr"


@dataclass(frozen=True)
class EvolutionConfig:
    """Orthogonal configuration governing offline evolution, calibration, and cascade routing."""

    seed: int = 42
    pool_size: int = 200
    anchor_size: int = 64
    batch_size: int = 20
    top_k_pairs: int = 6
    max_rounds: int = 15
    early_stop_patience: int = 3
    early_stop_min_delta: float = 0.002
    accept_tolerance_eps: float = 0.0

    # Enhancement 1: Stubbornness noise decay + semantic clustering coverage
    stubborn_decay_lambda: float = 0.6      # 1.0 degenerates to patent baseline
    stubborn_min_margin: float = 0.01
    num_semantic_clusters: int = 4          # 1 degenerates to pure global Top-K
    enable_shared_sample_merge: bool = True

    # Enhancement 2: Dual trust-region constraints (edit distance + anchor KL)
    max_edit_distance_abs: int = 80
    max_edit_distance_ratio: float = 0.25   # 0.0 degenerates to fixed L_max=80
    max_anchor_kl: float = 0.15             # float('inf') disables KL trust region
    max_anchor_flip_rate: float = 0.10      # 1.0 disables high-confidence flip guard
    max_constraint_retries: int = 1

    # Pareto archive & complementary crossover
    enable_pareto_archive: bool = True
    num_val_folds: int = 3
    pareto_max_size: int = 5
    enable_crossover: bool = True
    crossover_interval: int = 3

    # Enhancement 3: Prior-shift threshold mapping, temperature audit & cascade router
    threshold_strategy: ThresholdStrategyKind = ThresholdStrategyKind.IMPORTANCE_WEIGHTED_FBETA
    f_beta: float = 1.0
    eval_prior: float = 0.5
    prod_prior: float = 0.005
    cost_fp: float = 1.0
    cost_fn: float = 10.0
    target_max_fpr: float = 0.005
    enable_post_temp_recalibration: bool = True
    ece_recalibration_trigger: float = 0.08
    system2_cascade_budget: float = 0.01

    @classmethod
    def patent_baseline(cls, *, seed: int = 42, max_rounds: int = 15) -> EvolutionConfig:
        """Exact configuration degenerating to the baseline patent embodiment."""
        return cls(
            seed=seed,
            max_rounds=max_rounds,
            stubborn_decay_lambda=1.0,
            num_semantic_clusters=1,
            enable_shared_sample_merge=True,
            max_edit_distance_abs=80,
            max_edit_distance_ratio=0.0,
            max_anchor_kl=float("inf"),
            max_anchor_flip_rate=1.0,
            enable_pareto_archive=False,
            enable_crossover=False,
            eval_prior=0.5,
            prod_prior=0.5,
            enable_post_temp_recalibration=False,
            system2_cascade_budget=0.0,
        )

    @classmethod
    def full_thesis(cls, *, seed: int = 42, prod_prior: float = 0.005) -> EvolutionConfig:
        """Full thesis configuration with all three academic enhancements active."""
        return cls(seed=seed, prod_prior=prod_prior)
