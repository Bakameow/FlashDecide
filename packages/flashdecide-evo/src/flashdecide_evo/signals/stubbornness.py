"""Track 2: ``StubbornnessTracker`` — per-sample failure counters.

``u_s >= 0`` increments when an active violation-pair sample fails to
improve by ``stubborn_min_margin`` (``gamma_0``), and decays by one on
improvement. Persistently-noisy samples (flipped labels) therefore
accumulate ``u`` and their pairs' scores decay as
``lambda ** (u_i + u_j)`` (``lambda = 1.0`` degenerates to the patent
baseline with no decay).
"""

from __future__ import annotations

from typing import Dict, Mapping, Tuple

__all__ = ["StubbornnessTracker"]


class StubbornnessTracker:
    def __init__(self, *, decay_lambda: float = 0.6, min_margin: float = 0.01) -> None:
        if not (0.0 < decay_lambda <= 1.0):
            raise ValueError(f"decay_lambda must be in (0, 1], got {decay_lambda}.")
        self.decay_lambda = float(decay_lambda)
        self.min_margin = float(min_margin)
        self._counts: Dict[str, int] = {}

    # ------------------------------------------------------------------ #
    def count(self, sample_id: str) -> int:
        return self._counts.get(sample_id, 0)

    def observe_pair(
        self, neg_sample_id: str, pos_sample_id: str, old_margin: float, new_margin: float
    ) -> bool:
        """Update both samples of one pair; returns whether violation margin shrank by >= min_margin."""
        improved = (old_margin - new_margin) >= self.min_margin
        for sample_id in (neg_sample_id, pos_sample_id):
            if improved:
                self._counts[sample_id] = max(0, self.count(sample_id) - 1)
            else:
                self._counts[sample_id] = self.count(sample_id) + 1
        return improved

    # ------------------------------------------------------------------ #
    def decay_factor(self, neg_sample_id: str, pos_sample_id: str) -> float:
        exponent = self.count(neg_sample_id) + self.count(pos_sample_id)
        return self.decay_lambda ** exponent

    def snapshot(self) -> Dict[str, int]:
        return dict(self._counts)

    def load_snapshot(self, counts: Mapping[str, int]) -> None:
        self._counts = {str(k): max(0, int(v)) for k, v in counts.items()}
