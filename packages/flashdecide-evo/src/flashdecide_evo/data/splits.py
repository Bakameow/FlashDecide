"""Track 1: Four-split data hygiene — pool / anchor / stratified val / test.

Every split assignment is derived from ``SHA256(seed, scope, sample_id)`` so
two runs with the same seed produce bit-identical splits and batch orders
(AGENTS.md redline 5: no unseeded global RNG).

The leakage detector enforces redline 4: ``pool`` (including its ``anchor``
subset), the ``M`` stratified validation folds, and ``test`` must share
neither a ``sample_id`` nor a normalized-text SHA-256.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence, Tuple

from flashdecide_protocol import LabeledSample

__all__ = [
    "DatasetSplits",
    "normalized_text_hash",
    "deduplicate_by_normalized_text",
    "assert_zero_leakage",
    "deterministic_order",
]


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalized_text_hash(text: str) -> str:
    """Order- and whitespace-insensitive text fingerprint."""
    collapsed = re.sub(r"\s+", " ", text or "").strip().lower()
    return _sha256(collapsed)


def deduplicate_by_normalized_text(
    samples: Iterable[LabeledSample],
) -> Tuple[LabeledSample, ...]:
    """Keep the first occurrence of each ``sample_id`` and ``normalized_text_hash``."""
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    unique: list[LabeledSample] = []
    for s in samples:
        if s.sample_id in seen_ids:
            continue
        h = normalized_text_hash(s.text)
        if h in seen_hashes:
            continue
        seen_ids.add(s.sample_id)
        seen_hashes.add(h)
        unique.append(s)
    return tuple(unique)


def deterministic_order(
    samples: Iterable[LabeledSample], seed: int, scope: str
) -> list[LabeledSample]:
    """Stable pseudo-shuffle keyed by ``SHA256(seed, scope, sample_id)``."""
    return sorted(
        list(samples), key=lambda s: _sha256(f"{int(seed)}:{scope}:{s.sample_id}")
    )


def assert_zero_leakage(*split_groups: Sequence[LabeledSample]) -> None:
    """Raise ``ValueError`` when any two splits share a sample id or text hash.

    Args:
        split_groups: the splits to check pairwise (e.g. pool, val, test).
    """
    names = ["split_0", "split_1", "split_2", "split_3", "split_4"]
    for idx, group in enumerate(split_groups):
        seen_ids: set[str] = set()
        seen_texts: set[str] = set()
        for s in group:
            if s.sample_id in seen_ids:
                raise ValueError(
                    f"Duplicate sample_id {s.sample_id!r} inside {names[min(idx, 4)]}."
                )
            seen_ids.add(s.sample_id)
            text_hash = normalized_text_hash(s.text)
            if text_hash in seen_texts:
                raise ValueError(
                    f"Duplicate normalized text (hash {text_hash[:12]}…) inside "
                    f"{names[min(idx, 4)]} (sample {s.sample_id!r})."
                )
            seen_texts.add(text_hash)
    for i in range(len(split_groups)):
        for j in range(i + 1, len(split_groups)):
            ids_i = {s.sample_id for s in split_groups[i]}
            ids_j = {s.sample_id for s in split_groups[j]}
            shared_ids = ids_i & ids_j
            if shared_ids:
                raise ValueError(
                    f"Leakage between {names[i]} and {names[j]}: shared sample ids "
                    f"{sorted(shared_ids)[:5]}."
                )
            texts_i = {normalized_text_hash(s.text) for s in split_groups[i]}
            texts_j = {normalized_text_hash(s.text) for s in split_groups[j]}
            shared_texts = texts_i & texts_j
            if shared_texts:
                raise ValueError(
                    f"Leakage between {names[i]} and {names[j]}: {len(shared_texts)} "
                    "shared normalized text hash(es)."
                )


@dataclass(frozen=True)
class DatasetSplits:
    """pool (with anchor) / stratified val folds / test with zero overlap."""

    pool: Tuple[LabeledSample, ...]
    anchor: Tuple[LabeledSample, ...]
    val_folds: Tuple[Tuple[LabeledSample, ...], ...]
    test: Tuple[LabeledSample, ...]

    @property
    def val(self) -> Tuple[LabeledSample, ...]:
        return tuple(s for fold in self.val_folds for s in fold)

    def all_splits(self) -> tuple[Tuple[LabeledSample, ...], ...]:
        return (self.pool, self.val, self.test)

    def assert_hygiene(self) -> None:
        assert_zero_leakage(self.pool, self.val, self.test)
        anchor_ids = {s.sample_id for s in self.anchor}
        pool_ids = {s.sample_id for s in self.pool}
        if not anchor_ids <= pool_ids:
            raise ValueError("Anchor subset must be contained in the pool.")
        return None
