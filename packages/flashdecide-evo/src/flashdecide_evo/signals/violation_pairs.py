"""Track 2: threshold-free violation-pair extraction with noise resilience.

Pipeline (docs/AGENT_TASKS.md Track 2):

1. raw threshold-free pairs ``V = {(i, j) | y_i = -, y_j = +, q(+|x_i) > q(+|x_j)}``
   computed from ``BatchEvaluationResult.target_prob`` (works for binary AND
   multi-positive aggregation);
2. stubbornness-decayed score ``tilde_Delta_ij = Delta_ij * lambda ** (u_i + u_j)``;
3. round-robin Top-K across ``G`` semantic clusters (``G = 1`` -> global Top-K);
4. Patent Eq. (5) shared-sample max-margin dedup: keep pair ``v = (i, j)``
   iff it is the argmax of ``tilde_Delta`` among all pairs sharing ``i``
   OR among all pairs sharing ``j``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple

from flashdecide_protocol import (
    BatchEvaluationResult,
    LabeledSample,
    TypedOptionSchema,
    ViolationPair,
)

from .clustering import LightweightNGramEmbeddingProvider, seeded_kmeans
from .stubbornness import StubbornnessTracker

__all__ = ["ViolationPairExtractor"]


@dataclass(frozen=True)
class _ScoredPair:
    neg_id: str
    pos_id: str
    raw_margin: float
    effective_margin: float
    cluster_id: int
    neg_sample: LabeledSample
    pos_sample: LabeledSample


class ViolationPairExtractor:
    def __init__(
        self,
        *,
        top_k: int = 6,
        num_clusters: int = 4,
        stubbornness: StubbornnessTracker | None = None,
        embedding_provider: LightweightNGramEmbeddingProvider | None = None,
        enable_shared_sample_merge: bool = True,
        cluster_seed: int = 0,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")
        if num_clusters < 1:
            raise ValueError("num_clusters must be >= 1.")
        self.top_k = int(top_k)
        self.num_clusters = int(num_clusters)
        self.stubbornness = stubbornness or StubbornnessTracker(decay_lambda=1.0)
        self.embedding_provider = embedding_provider or LightweightNGramEmbeddingProvider()
        self.enable_shared_sample_merge = bool(enable_shared_sample_merge)
        self.cluster_seed = int(cluster_seed)
        self._cached_clusters: Dict[str, int] = {}

    def fit_pool_clusters(self, pool_samples: Sequence[LabeledSample]) -> Dict[str, int]:
        """Pre-fit stable semantic cluster IDs across the entire candidate pool."""
        if not pool_samples or self.num_clusters <= 1:
            self._cached_clusters = {s.sample_id: 0 for s in pool_samples}
            return dict(self._cached_clusters)
        vectors = self.embedding_provider.embed_texts([s.text for s in pool_samples])
        labels = seeded_kmeans(vectors, num_clusters=self.num_clusters, seed=self.cluster_seed)
        self._cached_clusters = {s.sample_id: int(lbl) for s, lbl in zip(pool_samples, labels)}
        return dict(self._cached_clusters)

    # ------------------------------------------------------------------ #
    def extract(
        self,
        schema: TypedOptionSchema,
        samples: Sequence[LabeledSample],
        evaluation: BatchEvaluationResult,
    ) -> List[ViolationPair]:
        """Extract the selected Top-K violation pairs for one round."""
        scored = self._raw_pairs(schema, samples, evaluation)
        if not scored:
            return []
        cluster_of = self._cluster_assignments(samples)
        for idx, pair in enumerate(scored):
            scored[idx] = _ScoredPair(
                neg_id=pair.neg_id,
                pos_id=pair.pos_id,
                raw_margin=pair.raw_margin,
                effective_margin=pair.raw_margin
                * self.stubbornness.decay_factor(pair.neg_id, pair.pos_id),
                cluster_id=cluster_of.get(pair.neg_id, 0),
                neg_sample=pair.neg_sample,
                pos_sample=pair.pos_sample,
            )
        selected = self._round_robin_top_k(scored)
        if self.enable_shared_sample_merge:
            selected = self._shared_sample_merge(selected)
        return [
            ViolationPair(
                neg_sample=p.neg_sample,
                pos_sample=p.pos_sample,
                neg_target_prob=self._target(evaluation, p.neg_id),
                pos_target_prob=self._target(evaluation, p.pos_id),
                raw_margin=p.raw_margin,
                effective_margin=p.effective_margin,
                cluster_id=p.cluster_id,
            )
            for p in selected
        ]

    # ------------------------------------------------------------------ #
    @staticmethod
    def _target(evaluation: BatchEvaluationResult, sample_id: str) -> float:
        return float(evaluation.per_sample[sample_id].target_prob)

    def _raw_pairs(
        self,
        schema: TypedOptionSchema,
        samples: Sequence[LabeledSample],
        evaluation: BatchEvaluationResult,
    ) -> List[_ScoredPair]:
        by_id = {s.sample_id: s for s in samples}
        negatives, positives = [], []
        for s in samples:
            if s.sample_id not in evaluation.per_sample:
                continue
            (positives if s.is_positive else negatives).append(s)
        pairs: List[_ScoredPair] = []
        for neg in negatives:
            q_neg = self._target(evaluation, neg.sample_id)
            for pos in positives:
                q_pos = self._target(evaluation, pos.sample_id)
                if q_neg > q_pos:
                    pairs.append(
                        _ScoredPair(
                            neg_id=neg.sample_id,
                            pos_id=pos.sample_id,
                            raw_margin=q_neg - q_pos,
                            effective_margin=q_neg - q_pos,
                            cluster_id=0,
                            neg_sample=by_id[neg.sample_id],
                            pos_sample=by_id[pos.sample_id],
                        )
                    )
        return pairs

    def _cluster_assignments(self, samples: Sequence[LabeledSample]) -> Dict[str, int]:
        if self.num_clusters <= 1:
            return {s.sample_id: 0 for s in samples}
        if self._cached_clusters and all(s.sample_id in self._cached_clusters for s in samples):
            return {s.sample_id: self._cached_clusters[s.sample_id] for s in samples}
        vectors = self.embedding_provider.embed_texts([s.text for s in samples])
        labels = seeded_kmeans(vectors, num_clusters=self.num_clusters, seed=self.cluster_seed)
        return {s.sample_id: int(lbl) for s, lbl in zip(samples, labels)}

    def _round_robin_top_k(self, pairs: Sequence[_ScoredPair]) -> List[_ScoredPair]:
        """Global Top-K for G=1; otherwise rotate across clusters by score."""
        ordered = sorted(pairs, key=lambda p: (-p.effective_margin, p.neg_id, p.pos_id))
        if self.num_clusters <= 1:
            return list(ordered[: self.top_k])
        buckets: Dict[int, List[_ScoredPair]] = {}
        for pair in ordered:
            buckets.setdefault(pair.cluster_id, []).append(pair)
        rotation = sorted(buckets.keys())
        selected: List[_ScoredPair] = []
        cursors = {c: 0 for c in rotation}
        while len(selected) < self.top_k:
            progressed = False
            for c in rotation:
                bucket = buckets[c]
                if cursors[c] < len(bucket):
                    selected.append(bucket[cursors[c]])
                    cursors[c] += 1
                    progressed = True
                    if len(selected) >= self.top_k:
                        break
            if not progressed:
                break
        return selected

    @staticmethod
    def _shared_sample_merge(pairs: Sequence[_ScoredPair]) -> List[_ScoredPair]:
        """Patent Eq. (5): keep v iff it is the argmax over G(i) or over G(j)."""
        best_by_sample: Dict[str, _ScoredPair] = {}
        for pair in pairs:
            for sample_id in (pair.neg_id, pair.pos_id):
                current = best_by_sample.get(sample_id)
                if current is None or (
                    pair.effective_margin, pair.neg_id, pair.pos_id
                ) > (
                    current.effective_margin, current.neg_id, current.pos_id
                ):
                    best_by_sample[sample_id] = pair
        keep = {id(pair) for pair in best_by_sample.values()}
        return [p for p in pairs if id(p) in keep]
