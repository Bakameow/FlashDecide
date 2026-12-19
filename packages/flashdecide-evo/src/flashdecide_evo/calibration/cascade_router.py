"""Track 3: online gray-zone cascade router + bounded hard-case reservoir.

Calibrates an asymmetric band ``[tau_low, tau_high]`` around ``tau_star``
such that the PRIOR-WEIGHTED gray-zone traffic fraction (samples whose
target probability falls strictly inside the band) stays within
``system2_cascade_budget`` (e.g. <= 1%): System 1 decides outside the band,
hard cases inside the band escalate to System 2. A bounded reservoir
sampler (explicit ``random.Random(seed)`` — never the global RNG) collects
gray-zone feedback cases for offline evolution.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence, Tuple

from flashdecide_protocol import (
    BatchEvaluationResult,
    LabeledSample,
)

__all__ = ["GrayZoneCascadeRouter", "BoundedReservoirSampler"]


@dataclass
class CascadeBand:
    tau_low: float
    tau_high: float
    weighted_fraction: float


class BoundedReservoirSampler:
    """Seeded reservoir over a stream with a hard capacity cap."""

    def __init__(self, *, capacity: int, seed: int = 0) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1.")
        self.capacity = int(capacity)
        self.rng = random.Random(int(seed))
        self._items: list = []
        self._seen = 0

    def add(self, item) -> None:
        self._seen += 1
        if len(self._items) < self.capacity:
            self._items.append(item)
            return
        idx = self.rng.randrange(self._seen)
        if idx < self.capacity:
            self._items[idx] = item

    def drain(self) -> list:
        return list(self._items)

    @property
    def total_seen(self) -> int:
        return self._seen


class GrayZoneCascadeRouter:
    def __init__(
        self,
        *,
        prod_prior: float = 0.005,
        budget: float = 0.01,
        max_width: float = 0.5,
        seed: int = 0,
    ) -> None:
        if not (0.0 <= budget <= 1.0):
            raise ValueError("budget must be in [0, 1].")
        self.prod_prior = float(prod_prior)
        self.budget = float(budget)
        self.max_width = float(max_width)
        self.rng = random.Random(int(seed))
        self.sampler = BoundedReservoirSampler(capacity=256, seed=int(seed) + 1)

    # ------------------------------------------------------------------ #
    def weighted_gray_fraction(
        self,
        samples: Sequence[LabeledSample],
        evaluation: BatchEvaluationResult,
        tau_low: float,
        tau_high: float,
    ) -> float:
        n_pos = sum(1 for s in samples if s.is_positive)
        n_neg = len(samples) - n_pos
        if n_pos == 0 or n_neg == 0:
            raise ValueError("Gray-zone calibration needs both classes.")
        w_pos = self.prod_prior / n_pos
        w_neg = (1.0 - self.prod_prior) / n_neg
        total_w = self.prod_prior + (1.0 - self.prod_prior)
        gray_w = 0.0
        for s in samples:
            res = evaluation.per_sample.get(s.sample_id)
            if res is None:
                continue
            q = float(res.target_prob)
            if tau_low < q < tau_high:
                gray_w += w_pos if s.is_positive else w_neg
        return gray_w / total_w

    # ------------------------------------------------------------------ #
    def calibrate_band(
        self,
        tau_star: float,
        samples: Sequence[LabeledSample],
        evaluation: BatchEvaluationResult,
    ) -> CascadeBand:
        """Asymmetric expansion around tau_star under the traffic budget."""
        if self.budget <= 0.0:
            return CascadeBand(tau_star, tau_star, 0.0)
        tau_low = tau_high = tau_star
        fraction = self.weighted_gray_fraction(samples, evaluation, tau_low, tau_high)
        if fraction > self.budget + 1e-12:
            return CascadeBand(tau_star, tau_star, fraction)  # zero-width band
        step = 0.005
        while (tau_high - tau_low) < self.max_width:
            # Asymmetric growth: widen the cheaper side first (the side that
            # adds less weighted mass), alternating.
            up = min(1.0, tau_high + step)
            down = max(0.0, tau_low - step)
            if up == tau_high and down == tau_low:
                break  # saturated at both ends — no progress possible
            f_up = self.weighted_gray_fraction(samples, evaluation, tau_low, up)
            f_down = self.weighted_gray_fraction(samples, evaluation, down, tau_high)
            if f_up <= self.budget and (f_up <= f_down or f_down > self.budget) and up > tau_high:
                tau_high = up
                fraction = f_up
            elif f_down <= self.budget and down < tau_low:
                tau_low = down
                fraction = f_down
            else:
                break
        return CascadeBand(tau_low, tau_high, fraction)

    # ------------------------------------------------------------------ #
    def route(self, q: float, band: CascadeBand) -> str:
        """``system1_accept`` / ``system1_reject`` / ``system2`` (consistent with ``p > tau``)."""
        if q > band.tau_high:
            return "system1_accept"
        if q <= band.tau_low:
            return "system1_reject"
        return "system2"

    def collect_feedback(self, sample: LabeledSample, q: float, band: CascadeBand) -> None:
        if band.tau_low < q < band.tau_high:
            self.sampler.add((sample.sample_id, q))
