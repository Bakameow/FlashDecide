"""Track 2: ``LightweightNGramEmbeddingProvider`` + seeded k-means.

Zero-external-model semantic coverage: character 3-gram + word unigram
features hashed into a fixed-width signed L2 vector (SHA-256 buckets, pure
stdlib), clustered by a fully seeded Lloyd's k-means (``G = 1`` degenerates
to the patent baseline of a single global cluster).
"""

from __future__ import annotations

import hashlib
import math
import random
from typing import List, Sequence, Tuple

from flashdecide_protocol import EmbeddingProvider

__all__ = ["LightweightNGramEmbeddingProvider", "seeded_kmeans"]

_DIM = 256


def _bucket(token: str, salt: str) -> Tuple[int, float]:
    digest = hashlib.sha256(f"{salt}|{token}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") % _DIM, (1.0 if digest[4] & 1 else -1.0)


def hashed_ngram_vector(text: str, *, salt: str = "embed") -> List[float]:
    vec = [0.0] * _DIM
    normalized = " ".join((text or "").lower().split())
    words = normalized.split()
    for tok in words + [normalized[i : i + 3] for i in range(max(0, len(normalized) - 2))]:
        bucket, sign = _bucket(tok, salt)
        vec[bucket] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class LightweightNGramEmbeddingProvider(EmbeddingProvider):
    """Pluggable frozen embedding provider (hashed n-grams, deterministic)."""

    def __init__(self, *, salt: str = "embed") -> None:
        self.salt = salt

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return [hashed_ngram_vector(t, salt=self.salt) for t in texts]


def _distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def seeded_kmeans(
    vectors: Sequence[Sequence[float]],
    *,
    num_clusters: int,
    seed: int,
    iterations: int = 25,
) -> List[int]:
    """Deterministic Lloyd's k-means returning a cluster id per vector."""
    n = len(vectors)
    if n == 0:
        return []
    g = max(1, min(num_clusters, n))
    if g == 1:
        return [0] * n

    # Farthest-first traversal (deterministic; seed picks the anchor point).
    rng = random.Random(int(seed))
    first = rng.randrange(n)
    centers_idx = [first]
    while len(centers_idx) < g:
        best_i, best_d = -1, -1.0
        for i in range(n):
            if i in centers_idx:
                continue
            d_min = min(_distance(vectors[i], vectors[c]) for c in centers_idx)
            if d_min > best_d + 1e-12:
                best_i, best_d = i, d_min
        centers_idx.append(best_i)
    centers = [list(vectors[i]) for i in centers_idx]

    labels = [0] * n
    for _ in range(max(1, iterations)):
        changed = False
        for i, vec in enumerate(vectors):
            best, best_d = 0, float("inf")
            for c, center in enumerate(centers):
                d = _distance(vec, center)
                if d < best_d - 1e-12:
                    best, best_d = c, d
            if labels[i] != best:
                labels[i] = best
                changed = True
        for c in range(g):
            members = [vectors[i] for i in range(n) if labels[i] == c]
            if members:
                dim = len(members[0])
                centers[c] = [
                    sum(m[d] for m in members) / len(members) for d in range(dim)
                ]
        if not changed:
            break
    return labels
