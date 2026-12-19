"""Track 3: multi-subset Pareto archive with protected seed & complementary parents.

Candidates carry an ``M``-fold score vector ``s(m) = (AUROC_1, ..., AUROC_M)``.
Dominance is strict on all folds; the initial seed ``m^(0)`` can never be
evicted (patent monotonicity guarantee), and capacity pressure evicts the
lowest-mean-score non-seed candidate. ``select_complementary_parents`` picks
``(m_a, m_b)`` maximizing L1 complementarity ``sum_r |s_r(m_a) - s_r(m_b)|``
for crossover rounds; mutation rounds use seeded uniform sampling.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

from flashdecide_protocol import TypedOptionSchema

__all__ = ["ArchiveCandidate", "ParetoArchiveManager"]


@dataclass
class ArchiveCandidate:
    schema: TypedOptionSchema
    score_vector: Tuple[float, ...]
    seed_flag: bool = False
    metadata: dict = field(default_factory=dict)

    @property
    def mean_score(self) -> float:
        return sum(self.score_vector) / max(1, len(self.score_vector))


def _dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    if len(a) != len(b):
        raise ValueError("Score vectors must share dimensionality.")
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


class ParetoArchiveManager:
    def __init__(self, *, max_size: int = 5, seed: int = 0) -> None:
        if max_size < 1:
            raise ValueError("max_size must be >= 1.")
        self.max_size = int(max_size)
        self.rng = random.Random(int(seed))
        self.candidates: list[ArchiveCandidate] = []
        self.rejected_count = 0
        self.evicted_count = 0

    # ------------------------------------------------------------------ #
    @property
    def seed_candidate(self) -> Optional[ArchiveCandidate]:
        for c in self.candidates:
            if c.seed_flag:
                return c
        return None

    def add(self, candidate: ArchiveCandidate) -> bool:
        """Add if non-dominated; evict dominated + capacity overflow. Returns acceptance."""
        if any(_dominates(existing.score_vector, candidate.score_vector) for existing in self.candidates):
            self.rejected_count += 1
            return False
        # Evict strictly dominated incumbents (never the protected seed).
        kept = []
        for existing in self.candidates:
            if _dominates(candidate.score_vector, existing.score_vector) and not existing.seed_flag:
                self.evicted_count += 1
            elif _dominates(candidate.score_vector, existing.score_vector) and existing.seed_flag:
                kept.append(existing)  # seed stays even when dominated
            else:
                kept.append(existing)
        self.candidates = kept
        self.candidates.append(candidate)

        while len(self.candidates) > self.max_size:
            victims = [c for c in self.candidates if not c.seed_flag]
            if not victims:
                break  # only seeds remain; archive is seed-only
            victim = min(victims, key=lambda c: (c.mean_score, str(c.schema.content_fingerprint())))
            self.candidates.remove(victim)
            self.evicted_count += 1
        return True

    def initialize_seed(self, schema: TypedOptionSchema, score_vector: Sequence[float]) -> None:
        self.candidates = [
            ArchiveCandidate(schema=schema, score_vector=tuple(float(x) for x in score_vector), seed_flag=True)
        ]

    # ------------------------------------------------------------------ #
    def select_complementary_parents(self) -> Tuple[ArchiveCandidate, ArchiveCandidate]:
        """Maximize L1 complementarity (deterministic argmax over the archive)."""
        if len(self.candidates) < 2:
            raise ValueError("Complementary selection needs >= 2 candidates.")
        best_pair: Tuple[ArchiveCandidate, ArchiveCandidate] | None = None
        best_gap = -1.0
        for i in range(len(self.candidates)):
            for j in range(i + 1, len(self.candidates)):
                gap = sum(
                    abs(x - y) for x, y in zip(self.candidates[i].score_vector, self.candidates[j].score_vector)
                )
                if gap > best_gap:
                    best_gap = gap
                    best_pair = (self.candidates[i], self.candidates[j])
        return best_pair  # type: ignore[return-value]

    def sample_mutation_parent(self) -> ArchiveCandidate:
        """Seeded uniform sampling for mutation rounds."""
        if not self.candidates:
            raise ValueError("Archive is empty.")
        return self.candidates[self.rng.randrange(len(self.candidates))]

    def best(self) -> ArchiveCandidate:
        return max(self.candidates, key=lambda c: c.mean_score)

    def __len__(self) -> int:
        return len(self.candidates)
