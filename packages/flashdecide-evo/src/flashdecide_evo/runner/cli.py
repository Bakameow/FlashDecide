"""Track 4: evolution CLI (pack + data + config -> DeploymentArtifact).

Example:
    python -m flashdecide_evo.runner.cli \
        --pack domain_packs/covert_ads_cn.json \
        --data /data1/uburst/ylm/jev/data/chasm/chasm_test_1_2img.jsonl \
        --config patent_baseline --wal /tmp/evolution.wal \
        --backend mock
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from flashdecide_protocol import TypedOptionSchema

from ..backends.mock_backend import DeterministicMockDecisionBackend
from ..backends.openai_reflection_backend import (
    DeterministicMockReflectionBackend,
    OpenAICompatReflectionBackend,
)
from ..config import EvolutionConfig
from ..data.domain_loader import JevBenchJsonlLoader, JevBenchTaskSpec
from ..data.pool import StratifiedPoolManager
from ..data.splits import DatasetSplits, deduplicate_by_normalized_text, deterministic_order
from .clauses import ClauseReflection
from .engine import EvolutionRunner
from .search import SearchConfig
from .wal import JsonlWalStore


def load_domain_pack(path: str | Path) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("pack_id", "initial_schema"):
        if key not in payload:
            raise ValueError(f"Domain pack {path} lacks {key!r}.")
    return payload


def build_runner(
    *,
    config: EvolutionConfig,
    pack: dict,
    data_path: str | Path,
    wal_path: str | Path,
    backend_kind: str = "mock",
    reflection_kind: str = "mock",
    model_path: str | None = None,
    device: str = "cuda",
    openai_base_url: str | None = None,
    openai_model: str | None = None,
    openai_api_key: str | None = None,
    length_bucketing: bool = False,
) -> EvolutionRunner:
    positive_labels = tuple(pack.get("positive_labels", ()))
    loader = JevBenchJsonlLoader(
        JevBenchTaskSpec(
            positive_labels=positive_labels,
            state_fields=tuple(pack.get("state_fields", ())),
            instruction=pack.get("task_instruction"),
            schema_id=str(pack["initial_schema"].get("schema_id", "pack_schema")),
        )
    )
    samples, _ = loader.load_with_schema(data_path)
    schema = TypedOptionSchema.from_dict(pack["initial_schema"])

    manager = StratifiedPoolManager(seed=config.seed)
    if isinstance(config, SearchConfig) and config.precision_floor is not None:
        # Precision depends on prevalence. Keep the observed mix instead of balancing the pool.
        ordered = deduplicate_by_normalized_text(deterministic_order(samples, config.seed, "split"))
        cut = max(1, len(ordered) // 5)
        end = cut + min(config.pool_size, len(ordered) // 2)
        pool = ordered[cut:end]
        if len({row.is_positive for row in pool}) < 2 or end >= len(ordered):
            raise ValueError("Need both labels in the unbalanced pool and a validation set")
        splits = DatasetSplits(pool=pool, anchor=manager.extract_anchor(pool, anchor_size=config.anchor_size),
                               val_folds=manager.stratified_val_folds(ordered[end:], num_folds=config.num_val_folds),
                               test=ordered[:cut])
        splits.assert_hygiene()
    else:
        splits = manager.split_dataset(
            samples,
            round_idx=0,
            pool_size=min(config.pool_size, max(8, len(samples) // 2)),
            anchor_size=min(config.anchor_size, max(4, len(samples) // 8)),
            num_val_folds=config.num_val_folds,
            test_fraction=0.2,
        )

    if backend_kind == "mock":
        backend = DeterministicMockDecisionBackend()
    elif backend_kind == "local":
        from .scheduled_d3 import ScheduledD3Backend

        if not model_path:
            raise ValueError("--model-path required for the local backend.")
        backend = ScheduledD3Backend(model_path, device=device, length_bucketing=length_bucketing)
    elif backend_kind == "http":
        from ..backends.http_decision_backend import HttpDecisionBackend
        from ..backends.renderers import AnswerCodePromptRenderer

        if not openai_base_url:
            raise ValueError("--openai-base-url required for the http backend.")
        backend = HttpDecisionBackend(openai_base_url, renderer=AnswerCodePromptRenderer())
    else:
        raise ValueError(f"Unknown backend {backend_kind!r}.")

    wal = JsonlWalStore(wal_path)
    if reflection_kind == "clauses":
        if not isinstance(config, SearchConfig):
            raise ValueError("Clause search requires --search-width")
        config = replace(config, enable_crossover=False, max_constraint_retries=0)
        reflection = ClauseReflection(schema, pack.get("clauses"), wal)
    elif reflection_kind == "mock":
        reflection = DeterministicMockReflectionBackend()
    elif reflection_kind == "openai":
        if not (openai_base_url and openai_model):
            raise ValueError("--openai-base-url and --openai-model required for openai reflection.")
        api_key = openai_api_key or os.environ.get("OPENAI_API_KEY")
        reflection = OpenAICompatReflectionBackend(
            openai_base_url, model=openai_model, api_key=api_key
        )
    else:
        raise ValueError(f"Unknown reflection {reflection_kind!r}.")

    return EvolutionRunner(
        config,
        splits=splits,
        initial_schema=schema,
        decision_backend=backend,
        reflection_backend=reflection,
        wal=wal,
        pool_manager=manager,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", required=True, help="domain pack JSON path")
    parser.add_argument("--data", required=True, help="JevBench-format JSONL path")
    parser.add_argument("--config", default="patent_baseline", choices=["patent_baseline", "full_thesis"])
    parser.add_argument("--search-width", type=int, default=0,
                        help="Enable pool-only edit search (0 off, 4 recommended)")
    parser.add_argument("--target-prevalence", type=float, help="Expected violation fraction, e.g. 0.01")
    parser.add_argument("--precision-floor", type=float,
                        help="Maximize recall at a minimum empirical precision, e.g. 0.80. Uses natural splits.")
    parser.add_argument("--max-pool-fpr", type=float, default=1.0,
                        help="Reject edits exceeding this out-of-fold FPR on the adaptation pool")
    parser.add_argument("--wal", required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-rounds", type=int, default=None)
    parser.add_argument("--backend", default="mock", choices=["mock", "local", "http"])
    parser.add_argument("--model-path", default=None, help="HF repo or local path for --backend local")
    parser.add_argument("--length-bucketing", action="store_true",
                        help="Sort local evaluation by approximate length (may change BF16 roundoff)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--reflection", default="mock", choices=["mock", "openai", "clauses"])
    parser.add_argument("--openai-base-url", default=None)
    parser.add_argument("--openai-model", default=None)
    parser.add_argument("--artifact-out", default=None)
    args = parser.parse_args(argv)

    pack = load_domain_pack(args.pack)
    if args.config == "patent_baseline":
        config = EvolutionConfig.patent_baseline()
    else:
        config = EvolutionConfig.full_thesis()
        overrides = {}
        if "eval_prior" in pack:
            overrides["eval_prior"] = float(pack["eval_prior"])
        if "prod_prior" in pack:
            overrides["prod_prior"] = float(pack["prod_prior"])
        if overrides:
            config = type(config)(**{**config.__dict__, **overrides})

    if args.seed is not None:
        config = type(config)(**{**config.__dict__, "seed": args.seed})
    if args.max_rounds is not None:
        config = type(config)(**{**config.__dict__, "max_rounds": args.max_rounds})

    if args.target_prevalence is not None and args.precision_floor is None:
        parser.error("--target-prevalence requires --precision-floor")
    if args.precision_floor is not None:
        if not 0 < args.precision_floor <= 1:
            parser.error("--precision-floor must be in (0, 1]")
        args.search_width = args.search_width or 4
    if args.max_pool_fpr != 1.0 and not args.search_width:
        parser.error("--max-pool-fpr requires --search-width")
    if args.search_width:
        config = SearchConfig(**config.__dict__, search_width=args.search_width,
                              max_pool_fpr=args.max_pool_fpr, precision_floor=args.precision_floor,
                              target_prevalence=args.target_prevalence)
    runner = build_runner(
        config=config,
        pack=pack,
        data_path=args.data,
        wal_path=args.wal,
        backend_kind=args.backend,
        reflection_kind=args.reflection,
        model_path=args.model_path,
        device=args.device,
        length_bucketing=args.length_bucketing,
        openai_base_url=args.openai_base_url,
        openai_model=args.openai_model,
    )
    artifact = runner.run()
    print(json.dumps(artifact.to_dict(), ensure_ascii=False, indent=2))
    if args.artifact_out:
        Path(args.artifact_out).write_text(
            json.dumps(artifact.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
