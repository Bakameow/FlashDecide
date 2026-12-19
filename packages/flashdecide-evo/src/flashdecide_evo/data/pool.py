"""Track 1: deterministic stratified pool construction, anchor & M-fold val.

Ordering inside every operation comes from ``SHA256(seed, scope, sample_id)``
round keys, never from global RNG (AGENTS.md redline 5), so the same
``(seed, round_idx)`` reproduces identical batches across runs.
"""

from __future__ import annotations

from typing import Sequence, Tuple

from flashdecide_protocol import LabeledSample

from .splits import (
    DatasetSplits,
    assert_zero_leakage,
    deduplicate_by_normalized_text,
    deterministic_order,
)

__all__ = ["StratifiedPoolManager"]


class StratifiedPoolManager:
    """Builds the pool/anchor/val-folds from a label-disjoint test split."""

    def __init__(self, *, seed: int = 42) -> None:
        self.seed = int(seed)

    # ------------------------------------------------------------------ #
    def split_dataset(
        self,
        samples: Sequence[LabeledSample],
        *,
        round_idx: int = 0,
        pool_size: int = 200,
        anchor_size: int = 64,
        num_val_folds: int = 3,
        test_fraction: float = 0.2,
        balance_tolerance: float = 0.0,
        deduplicate_texts: bool = True,
    ) -> DatasetSplits:
        """Partition ``samples`` into test / pool / stratified val folds.

        The test split is carved FIRST (stable order, independent of
        ``round_idx``) so pool re-sampling across rounds never leaks test
        data; the pool is then built under the (1:1 +/- tolerance) balance
        constraint from the remainder, the anchor extracted from the pool,
        and everything left becomes the stratified validation folds.
        """
        if not samples:
            raise ValueError("Cannot split an empty dataset.")
        if not (0.0 < test_fraction < 1.0):
            raise ValueError(f"test_fraction must be in (0, 1), got {test_fraction}.")
        if num_val_folds < 1:
            raise ValueError("num_val_folds must be >= 1.")

        stable = deterministic_order(samples, self.seed, "split")
        if deduplicate_texts:
            stable = list(deduplicate_by_normalized_text(stable))
        n_test = max(1, int(len(stable) * test_fraction))
        test = tuple(stable[:n_test])
        remainder = stable[n_test:]

        pool = self.build_pool(remainder, round_idx=round_idx, pool_size=pool_size,
                               balance_tolerance=balance_tolerance)
        pool_ids = {s.sample_id for s in pool}
        val_source = [s for s in remainder if s.sample_id not in pool_ids]
        if not val_source:
            raise ValueError("No samples left for validation; shrink pool_size.")
        folds = self.stratified_val_folds(val_source, num_folds=num_val_folds)
        anchor = self.extract_anchor(pool, anchor_size=anchor_size)

        splits = DatasetSplits(
            pool=tuple(pool),
            anchor=tuple(anchor),
            val_folds=tuple(folds),
            test=tuple(test),
        )
        assert_zero_leakage(splits.pool, splits.val, splits.test)
        return splits

    # ------------------------------------------------------------------ #
    def build_pool(
        self,
        samples: Sequence[LabeledSample],
        *,
        round_idx: int = 0,
        pool_size: int = 200,
        balance_tolerance: float = 0.0,
    ) -> Tuple[LabeledSample, ...]:
        """Round-keyed balanced pool: positives and negatives interleaved.

        ``balance_tolerance`` widens the accepted positive fraction from the
        exact 0.5 to ``[0.5 - tol, 0.5 + tol]``; degenerate label supplies are
        handled by taking whatever is available.
        """
        if pool_size < 2:
            raise ValueError("pool_size must be >= 2.")
        ordered = deterministic_order(samples, self.seed, f"round:{int(round_idx)}")
        positives = [s for s in ordered if s.is_positive]
        negatives = [s for s in ordered if not s.is_positive]

        tol = max(0.0, min(balance_tolerance, 0.5))
        target_pos = pool_size / 2
        n_pos = int(min(len(positives), max(1, round(target_pos * (1 + tol)))))
        n_pos = max(n_pos, int(min(len(positives), max(1, round(target_pos * (1 - tol))))))
        n_pos = min(n_pos, pool_size - 1) if negatives else min(len(positives), pool_size)
        if not positives:
            n_pos = 0
        if not negatives:
            n_pos = pool_size
        n_neg = pool_size - n_pos
        if n_neg > len(negatives):
            n_neg = len(negatives)
            n_pos = min(len(positives), pool_size - n_neg)

        pool: list[LabeledSample] = []
        take_pos = min(n_pos, len(positives))
        take_neg = min(n_neg, len(negatives))
        # Interleave deterministically: pos, neg, pos, neg ...
        for i in range(max(take_pos, take_neg)):
            if i < take_pos:
                pool.append(positives[i])
            if i < take_neg:
                pool.append(negatives[i])
        return tuple(pool)

    # ------------------------------------------------------------------ #
    def extract_anchor(
        self, pool: Sequence[LabeledSample], *, anchor_size: int
    ) -> Tuple[LabeledSample, ...]:
        """Stratified (half positive / half negative) anchor subset of the pool."""
        if anchor_size < 1:
            raise ValueError("anchor_size must be >= 1.")
        if anchor_size >= len(pool):
            return tuple(pool)
        ordered = deterministic_order(pool, self.seed, "anchor")
        positives = [s for s in ordered if s.is_positive]
        negatives = [s for s in ordered if not s.is_positive]
        half = anchor_size // 2
        n_pos = min(half, len(positives))
        n_neg = min(anchor_size - n_pos, len(negatives))
        if n_pos + n_neg < anchor_size:  # degenerate label supply: top up
            spare = [s for s in ordered if s not in positives[:n_pos] + negatives[:n_neg]]
            n_extra = min(anchor_size - n_pos - n_neg, len(spare))
            return tuple(positives[:n_pos] + negatives[:n_neg] + spare[:n_extra])
        return tuple(positives[:n_pos] + negatives[:n_neg])

    # ------------------------------------------------------------------ #
    def stratified_val_folds(
        self, samples: Sequence[LabeledSample], *, num_folds: int
    ) -> Tuple[Tuple[LabeledSample, ...], ...]:
        """Deal positives and negatives round-robin into ``num_folds`` folds."""
        if num_folds < 1:
            raise ValueError("num_folds must be >= 1.")
        ordered = deterministic_order(samples, self.seed, "val")
        folds: list[list[LabeledSample]] = [[] for _ in range(num_folds)]
        counters = {True: 0, False: 0}
        for s in ordered:
            idx = counters[s.is_positive] % num_folds
            folds[idx].append(s)
            counters[s.is_positive] += 1
        return tuple(tuple(f) for f in folds)

    # ------------------------------------------------------------------ #
    def pool_batches(
        self, pool: Sequence[LabeledSample], *, batch_size: int, round_idx: int = 0
    ) -> Tuple[Tuple[LabeledSample, ...], ...]:
        """Round-keyed deterministic batch order (identical across runs)."""
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        ordered = deterministic_order(pool, self.seed, f"batch:{int(round_idx)}")
        return tuple(
            tuple(ordered[i : i + batch_size]) for i in range(0, len(ordered), batch_size)
        )
