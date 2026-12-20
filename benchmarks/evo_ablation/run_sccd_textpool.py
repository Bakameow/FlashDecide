"""Matched body-only and full-prompt pooling ablations, independent of layer-32 means."""

import json
from pathlib import Path

if __package__:
    from . import run_sccd_layers as layers
else:
    import run_sccd_layers as layers

CONFIGS = {
    "full_fusion": ("last16", "mean16", "last32", "mean32"),
    "last32": ("last32",),
    "last16_last32": ("last16", "last32"),
    "mean16_last32": ("mean16", "last32"),
    "text16_last32": ("text16", "last32"),
    "mean24_last32": ("mean24", "last32"),
    "text24_last32": ("text24", "last32"),
    "mean16_mean24_last32": ("mean16", "mean24", "last32"),
    "text16_text24_last32": ("text16", "text24", "last32"),
    "drop_mean32": ("last16", "mean16", "last32"),
    "replace_mean32": ("last16", "mean16", "last32", "mean24"),
    "replace_text24": ("last16", "mean16", "last32", "text24"),
}
SEEDS = (42, 43, 44, 45, 46)


def load_body(args, parts, schema):
    import torch

    features = {"text16": {}, "text24": {}}
    audit = {}
    for k, rows in parts.items():
        root = (
            args.cache
            / layers.data.key_for(schema, rows, Path(args.model_path).name, args.batch)
            / "body_v1"
        )
        chunks = [
            torch.load(root / f"{i}.pt", map_location="cpu", weights_only=True)
            for i in range(0, len(rows), 512)
        ]
        counts = torch.cat([v["counts"] for v in chunks])
        if (
            len(counts) != len(rows)
            or (counts[:, 1] <= 0).any()
            or (counts[:, 1] > counts[:, 0]).any()
        ):
            raise ValueError("Invalid body mask lengths")
        audit[k] = {
            "rows": len(rows),
            "tokens": int(counts[:, 0].sum()),
            "body": int(counts[:, 1].sum()),
            "boundary_tokens": int(counts[:, 2].sum()),
            "boundary_rows": int((counts[:, 2] > 0).sum()),
        }
        for name, blocks in features.items():
            blocks[k] = torch.cat([v[name] for v in chunks])
            if len(blocks[k]) != len(rows) or not torch.isfinite(blocks[k]).all():
                raise ValueError("Invalid cached features")
    return features, audit


def compare(parts, runs, results):
    import numpy as np

    rows = parts["test"]
    y = np.array(layers.curve.labels(rows), dtype=bool)
    posts, groups = np.unique([r.metadata["post"] for r in rows], return_inverse=True)
    n = len(posts)
    draws = np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), size=2000)
    implicit = np.asarray([r.metadata["expression"] == "Implicit" for r in rows])
    for idx, rate in enumerate(layers.data.RATES):
        recalls = {}
        for tag, scores in runs.items():
            point = results[tag]["points"][idx]
            calls = np.asarray(scores) > point["threshold"]
            recall, met = layers.bootstrap(groups, y, calls, rate, draws)
            recalls[tag] = recall
            point.update(
                implicit_tp=int((calls & y & implicit).sum()),
                pass_rate=float(met.mean()),
                raw_delta_fusion=layers.interval(recall - recalls["full_fusion"]),
            )
        results["text24_last32"]["points"][idx]["raw_delta_mean24"] = layers.interval(
            recalls["text24_last32"] - recalls["mean24_last32"]
        )


def verify(results, seed):
    prior = json.loads(
        (Path(__file__).parent / "results/sccd_layer_seeds.json").read_text()
    )
    for tag, old in (("full_fusion", "fusion_mlp"), ("last32", "last32_mlp")):
        ref = next(row for row in prior[old] if row["seed"] == seed)
        for p, q in zip(results[tag]["points"], ref["points"], strict=True):
            if p["prior"] != q["prior"] or (p["tp"], p["fp"], p["qualified"]) != (
                q["tp"],
                q["fp"],
                q["qualified"],
            ):
                raise ValueError("Earlier control changed")


def main():
    import torch

    torch.set_num_threads(4)
    parser = layers.data.arguments()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--full-only", action="store_true")
    args = parser.parse_args()
    schema = layers.data.TypedOptionSchema.from_dict(
        json.loads(args.pack.read_text())["initial_schema"]
    )
    parts = layers.data.partition(args.data)
    raw = layers.read(args, parts, schema, "d3")
    audit = {}
    if not args.full_only:
        body, audit = load_body(args, parts, schema)
        raw.update(body)
    features = {k: layers.standardize(v) for k, v in raw.items()}
    configs = {k: v for k, v in CONFIGS.items() if all(name in features for name in v)}
    report = {
        "audit": audit,
        "schema": schema.content_fingerprint(),
        "configs": configs,
        "seeds": {},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        fitted = {}
        for tag, keys in configs.items():
            x = {k: torch.cat([features[j][k] for j in keys], 1) for k in parts}
            info, scores = layers.predict(x, parts, "mlp", seed)
            fitted[tag] = info, layers.prob(scores)
        selected = max(
            (k for k in configs if "mean32" not in configs[k]),
            key=lambda k: fitted[k][0]["rank"],
        )
        results = {}
        for tag, (info, scores) in fitted.items():
            points = layers.curve.operating_points(
                parts["cal"], scores["cal"], parts["test"], scores["test"]
            )
            results[tag] = {
                "parameters": info["parameters"],
                "epoch": info["epoch"],
                "rank": info["rank"],
                "points": [
                    {
                        "prior": p["prior"],
                        "threshold": p["threshold"],
                        "cal_tp": p["cal"]["tp"],
                        "cal_fp": p["cal"]["fp"],
                        "tp": p["test"]["tp"],
                        "fp": p["test"]["fp"],
                        "p": p["test"]["projected_precision"],
                        "r": p["test"]["recall"],
                        "qualified": p["test"]["qualified_recall"],
                        "one_more": p["test"]["ppv_one_more_fp"],
                    }
                    for p in points
                ],
            }
        verify(results, seed)
        if not args.full_only:
            compare(
                parts, {k: scores["test"] for k, (_, scores) in fitted.items()}, results
            )
        report["seeds"][str(seed)] = {"selected": selected, "results": results}
        print(seed, selected, flush=True)
    layers.curve.atomic_write(args.out, report)


if __name__ == "__main__":
    main()
