"""Track 1: Stratified pool, 4-split hygiene, and declarative dataset loaders."""

from .domain_loader import JevBenchJsonlLoader, JevBenchTaskSpec
from .pool import StratifiedPoolManager
from .splits import (
    DatasetSplits,
    assert_zero_leakage,
    deduplicate_by_normalized_text,
    deterministic_order,
    normalized_text_hash,
)

__all__ = [
    "DatasetSplits",
    "JevBenchJsonlLoader",
    "JevBenchTaskSpec",
    "StratifiedPoolManager",
    "assert_zero_leakage",
    "deduplicate_by_normalized_text",
    "deterministic_order",
    "normalized_text_hash",
]
