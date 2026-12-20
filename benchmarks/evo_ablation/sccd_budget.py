"""Matched, nested annotation budgets with held-out calibration and evaluation posts."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from flashdecide_evo.data import assert_zero_leakage, deterministic_order
from flashdecide_evo.runner.scheduled_d3 import ScheduledD3Backend
from flashdecide_protocol import TypedOptionSchema

if __package__:
    from .run_paradigm_comparison import _extract_hidden_states
    from .sccd import group_id, load_sccd
else:
    from run_paradigm_comparison import _extract_hidden_states
    from sccd import group_id, load_sccd

BUDGETS = (100, 300, 600, 1000, 3000, 5000)
RATES = (0.001, 0.005, 0.01, 0.05)


def balanced(rows, n, seed):
    ordered = deterministic_order(rows, seed, "budget")
    pos = [x for x in ordered if x.is_positive]
    neg = [x for x in ordered if not x.is_positive]
    if n % 2 or min(len(pos), len(neg)) < n // 2:
        raise ValueError("Insufficient balanced samples")
    return tuple(item for pair in zip(pos[: n // 2], neg[: n // 2]) for item in pair)


def partition(root):
    raw, _info = load_sccd(root, sizes=(21948, 6888, 7149), seed=42)
    old = {x.sample_id for x in (*raw.pool[:240], *raw.val[:60], *raw.test[:1500])}
    eligible = [x for x in raw.pool if x.sample_id not in old]
    parts = {
        "train": balanced(
            [s for s in eligible if group_id(s.metadata["post"], 42) % 10 < 5], 4000, 42
        ),
        "val": balanced(
            [s for s in eligible if group_id(s.metadata["post"], 42) % 10 == 5],
            1000,
            42,
        ),
        "cal": raw.val[60:5060],
        "test": raw.test[1500:6500],
    }
    assert_zero_leakage(*parts.values())
    posts = [{s.metadata["post"] for s in rows} for rows in parts.values()]
    if len(set.union(*posts)) != sum(map(len, posts)) or any(
        x.sample_id in old for rows in parts.values() for x in rows
    ):
        raise ValueError("Post overlap or reused pilot sample")
    return parts


def key_for(schema, rows, checkpoint, batch):
    h = hashlib.sha256()
    for val in (
        schema.to_dict(),
        checkpoint,
        batch,
        [(s.sample_id, s.text, s.label) for s in rows],
    ):
        h.update(json.dumps(val, sort_keys=True, ensure_ascii=False).encode())
    return h.hexdigest()


def features(model, schema, rows, cache, checkpoint, batch):
    import torch

    key = key_for(schema, rows, checkpoint, batch)
    root = cache / key
    root.mkdir(parents=True, exist_ok=True)
    xs = []
    start = time.monotonic()
    for i in range(0, len(rows), 512):
        path = root / f"{i}.pt"
        chunk = rows[i : i + 512]
        if not path.exists():
            feats, _ = _extract_hidden_states(model, schema, chunk)
            torch.save(feats.contiguous().clone(), path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
        x = torch.load(path, map_location="cpu", weights_only=True)
        if len(x) != len(chunk) or not torch.isfinite(x).all():
            raise ValueError("Invalid feature cache")
        xs.append(x)
        print(
            key[:8],
            i + len(x),
            len(rows),
            round(time.monotonic() - start, 1),
            flush=True,
        )
    return torch.cat(xs)


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--model-path", required=True)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--pack", type=Path, default=Path("domain_packs/sccd_cn.json"))
    return p


if __name__ == "__main__":
    args = arguments().parse_args()
    parts = partition(args.data)
    schema = TypedOptionSchema.from_dict(
        json.loads(args.pack.read_text())["initial_schema"]
    )
    model = ScheduledD3Backend(args.model_path, batch_size=args.batch)
    for name, rows in parts.items():
        print(name, len(rows), sum(r.is_positive for r in rows), flush=True)
        features(
            model, schema, rows, args.cache, Path(args.model_path).name, args.batch
        )
