"""Matched SCCD context ablation at fixed annotation budget and head design."""

import json
from collections import Counter
from pathlib import Path

if __package__:
    from . import run_sccd_textpool as pool
    from . import sccd_context as ctx
else:
    import run_sccd_textpool as pool
    import sccd_context as ctx

layers = pool.layers
HEADS = ("full_fusion", "replace_mean32")


def load(args, views, schema, mode, base):
    import torch

    values = {key: {} for key in ctx.KEYS}
    for k, rows in views[mode].items():
        root = ctx.location(args, schema, rows)
        ids = ctx.changed(views, mode, k)
        for key, blocks in values.items():
            blocks[k] = (
                torch.empty((len(rows), 2560))
                if mode == "post"
                else base[key][k].clone()
            )
        for i in range(0, len(ids), 512):
            cache = torch.load(root / f"{i}.pt", weights_only=True, map_location="cpu")
            idx = ids[i : i + 512]
            if cache["indices"] != idx or set(cache["features"]) != set(values):
                raise ValueError("Context row order or keys changed")
            for key, features in cache["features"].items():
                if (
                    features.shape != (len(idx), 2560)
                    or not torch.isfinite(features).all()
                ):
                    raise ValueError("Corrupt context features")
                values[key][k][idx] = features
    return values


def audit(parts, views, statuses):
    result = {}
    for k, rows in parts.items():
        linked = [s for s, r in zip(rows, statuses[k], strict=True) if r == "used"]
        result[k] = {
            "n": len(rows),
            "positive": sum(s.is_positive for s in rows),
            "implicit": sum(s.metadata["expression"] == "Implicit" for s in rows),
            "links": dict(Counter(statuses[k])),
            "linked_pos": sum(s.is_positive for s in linked),
            "linked_implicit": sum(
                s.metadata["expression"] == "Implicit" for s in linked
            ),
            "extra_chars": {
                mode: sum(
                    len(s.text) - len(r.text)
                    for s, r in zip(views[mode][k], rows, strict=True)
                )
                for mode in ctx.MODES
            },
        }
    return result


def point_stats(calls, y, linked, implicit):
    return {
        "tp": int((calls & y).sum()),
        "fp": int((calls & ~y).sum()),
        "implicit_tp": int((calls & implicit).sum()),
        "linked_tp": int((calls & linked & y).sum()),
        "linked_fp": int((calls & linked & ~y).sum()),
        "linked_implicit_tp": int((calls & linked & implicit).sum()),
    }


def fit(parts, raw, without_roles=None):
    import torch

    if without_roles is not None:
        raw = {
            k: dict(raw[k], test=torch.cat((raw[k]["test"], without_roles[k]["test"])))
            for k in ctx.KEYS
        }
    values = {k: layers.standardize(raw[k]) for k in ctx.KEYS}
    runs = {}
    for head in HEADS:
        x = {k: torch.cat([values[j][k] for j in pool.CONFIGS[head]], 1) for k in parts}
        runs[head] = {}
        for seed in pool.SEEDS:
            info, scores = layers.predict(x, parts, "mlp", seed)
            if without_roles is not None:
                scores["test"], scores["role_off"] = scores["test"].chunk(2)
            runs[head][seed] = (info, layers.prob(scores))
    return runs


def validate_control(head, seed, ops, old):
    previous = old["seeds"][str(seed)]["results"][head]["points"]
    for p, q in zip(ops, previous, strict=True):
        if p["threshold"] != q["threshold"] or p["tp"] != q["tp"] or p["fp"] != q["fp"]:
            raise ValueError("Previous result failed to reproduce")


def blend(a, b, statuses, require_link):
    return {
        k: [
            (x + y) / 2 if not require_link or flag == "used" else x
            for x, y, flag in zip(a[k], b[k], statuses[k], strict=True)
        ]
        for k in ("cal", "test")
    }


def add_blends(runs, statuses):
    for mode in tuple(runs):
        if mode in ("comment", "roles"):
            continue
        result = {}
        for head in HEADS:
            result[head] = {}
            for seed in pool.SEEDS:
                a = runs["comment"][head][seed][1]
                b = runs[mode][head][seed][1]
                result[head][seed] = (
                    {"rank": None, "epoch": None},
                    blend(a, b, statuses, mode == "parent"),
                )
        runs["blend_" + mode] = result


def ap_for(scores, labels):
    import numpy as np

    _, r, f = layers.metrics.ranked(scores, labels)
    return float(
        np.dot(np.diff(r, prepend=0.0), layers.metrics.ppv(r, f, labels.mean()))
    )


def summarize(runs, parts, statuses, role_flags):
    import numpy as np

    test = parts["test"]
    role = np.asarray([bool(f) for f in role_flags])
    y = np.array(layers.curve.labels(test))
    linked = np.asarray(statuses["test"]) == "used"
    implicit = np.array([s.metadata["expression"] == "Implicit" for s in test])
    posts, groups = np.unique([r.metadata["post"] for r in test], return_inverse=True)
    n = len(posts)
    draws = np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), size=2000)
    old = json.loads((Path(__file__).parent / "results/sccd_textpool.json").read_text())
    result = {}
    for head in HEADS:
        result[head] = {}
        for seed in pool.SEEDS:
            base = {}
            for mode, models in runs.items():
                info, scores = models[head][seed]
                ops = layers.curve.operating_points(
                    parts["cal"], scores["cal"], test, scores["test"]
                )
                metrics = []
                arr = np.array(scores["test"])
                for op in ops:
                    rate = op["prior"]
                    calls = arr > op["threshold"]
                    r, met = layers.bootstrap(groups, y, calls, rate, draws)
                    if mode == "both":
                        base["both", rate] = r, calls
                    if mode == "comment":
                        base[rate] = r, calls
                    ref, ref_calls = base[rate]
                    te = op["test"]
                    extra = {}
                    if mode == "roles":
                        previous, other = base["both", rate]
                        off = np.asarray(scores["role_off"]) > op["threshold"]
                        if ((off != calls) & ~role).any():
                            raise ValueError("Role removal changed unmodified rows")
                        extra = {
                            "role_off_tp": int((off & role & y).sum()),
                            "role_off_fp": int((off & role & ~y).sum()),
                            "direct_flips": int((off != calls).sum()),
                            "raw_delta_both": layers.interval(r - previous),
                            "changed_on_roles": int(((calls != other) & role).sum()),
                            "changed_off_roles": int(((calls != other) & ~role).sum()),
                        }
                    metrics.append(
                        dict(
                            prior=rate,
                            threshold=op["threshold"],
                            cal_tp=op["cal"]["tp"],
                            cal_fp=op["cal"]["fp"],
                            p=te["projected_precision"],
                            r=te["recall"],
                            qualified=te["qualified_recall"],
                            ppv_one_more_fp=te["ppv_one_more_fp"],
                            pass_rate=float(met.mean()),
                            raw_recall_delta=layers.interval(r - ref),
                            gained=int((calls & y & ~ref_calls).sum()),
                            lost=int((ref_calls & y & ~calls).sum()),
                            roles_tp=int((calls & role & y).sum()),
                            roles_fp=int((calls & role & ~y).sum()),
                            **extra,
                            **point_stats(calls, y, linked, implicit),
                        )
                    )
                if mode == "comment":
                    validate_control(head, seed, metrics, old)
                cap_rows = []
                for cap in (0.001, 0.005, 0.01):
                    threshold = layers.metrics.fpr_threshold(
                        scores["cal"], layers.curve.labels(parts["cal"]), cap
                    )
                    values = point_stats(arr > threshold, y, linked, implicit)
                    fpr = values["fp"] / int((~y).sum())
                    cap_rows.append(
                        dict(
                            cap=cap,
                            threshold=threshold,
                            fpr=fpr,
                            met=fpr <= cap,
                            **values,
                        )
                    )
                ap = ap_for(arr, y)
                implicit_task = implicit | ~y
                result[head].setdefault(mode, []).append(
                    {
                        "seed": seed,
                        "rank": info["rank"],
                        "epoch": info["epoch"],
                        "ap": ap,
                        "implicit_vs_normal_ap": ap_for(
                            arr[implicit_task], y[implicit_task]
                        ),
                        "linked_ap": ap_for(arr[linked], y[linked]),
                        "points": metrics,
                        "caps": cap_rows,
                    }
                )
    return result


def main():
    import torch

    torch.set_num_threads(4)
    parser = layers.data.arguments()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent-only", action="store_true")
    parser.add_argument("--authors", action="store_true")
    args = parser.parse_args()
    schema = layers.data.TypedOptionSchema.from_dict(
        json.loads(args.pack.read_text())["initial_schema"]
    )
    parts = layers.data.partition(args.data)
    views, statuses = ctx.augment(parts, args.data)
    comment = layers.read(args, parts, schema, "d3")
    runs = {}
    post = None
    for mode in ctx.MODES[:2] if args.parent_only else ctx.MODES:
        if mode == "comment":
            raw = comment
        elif mode == "both":
            raw = load(args, views, schema, mode, post)
        else:
            raw = load(args, views, schema, mode, comment)
            if mode == "post":
                post = raw
        runs[mode] = fit(parts, raw)
        print("frozen", mode, flush=True)
    if args.authors:
        if args.parent_only:
            raise ValueError("Author features require the original post and parent")
        runs["roles"] = fit(
            parts, load(args, views, schema, "roles", raw), without_roles=raw
        )
    flags = {
        k: [r.metadata["roles"] for r in rows] for k, rows in views["roles"].items()
    }
    role_counts = {
        k: {
            "counts": dict(Counter(f for row in v for f in row)),
            "any": sum(map(bool, v)),
            "positive": sum(
                bool(f) and s.is_positive for f, s in zip(v, parts[k], strict=True)
            ),
            "implicit": sum(
                bool(f) and s.metadata["expression"] == "Implicit"
                for f, s in zip(v, parts[k], strict=True)
            ),
        }
        for k, v in flags.items()
    }
    add_blends(runs, statuses)
    report = {
        "audit": audit(parts, views, statuses),
        "schema": schema.content_fingerprint(),
        "checkpoint": Path(args.model_path).name,
        "fields": json.loads(ctx.FIELDS.read_text()),
        "seeds": pool.SEEDS,
        "role_counts": role_counts,
        "results": summarize(runs, parts, statuses, flags["test"]),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    layers.curve.atomic_write(args.out, report)


if __name__ == "__main__":
    main()
