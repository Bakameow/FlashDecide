"""Train-only feature selection, cheap readouts and target-domain transfer tests."""

import hashlib
import json
import time
from pathlib import Path

if __package__:
    from . import d3_capture as cap
else:
    import d3_capture as cap

size = cap.size
curve = size.curve
SEEDS = (42, 43, 44, 45, 46)
FEATURES = ("last", "mid", "late", "mean", "att_in", "resid", "down_in")
MIX = ("last", "mid", "late", "mean", "att_in", "down_in")


def load(args, schema, parts):
    import torch

    out = {}
    for k, rows in parts.items():
        root = cap.root(args, schema, rows)
        chunks = [
            torch.load(root / f"{i}.pt", weights_only=True, map_location="cpu")
            for i in range(0, len(rows), 512)
        ]
        out[k] = {
            name: torch.cat([c[name] for c in chunks]) for name in (*FEATURES, "raw")
        }
        if not all(
            len(x) == len(rows) and torch.isfinite(x).all() for x in out[k].values()
        ):
            raise ValueError("Bad state")
    return out


def clip(data, n):
    return {
        k: rows[: n if k == "train" else n // 4] if k in ("train", "val") else rows
        for k, rows in data.items()
    }


def subset(data, n):
    return {name: clip({k: v[name] for k, v in data.items()}, n) for name in FEATURES}


def scores(parts, output):
    import numpy as np

    y = np.array(curve.labels(parts["test"]))
    test = np.asarray(output["test"])
    if not np.isfinite(test).all():
        raise ValueError("Bad scores")
    metrics = {"ap": size.fields.context.ap_for(test, y), "points": []}
    for op in curve.operating_points(
        parts["cal"], output["cal"], parts["test"], output["test"]
    ):
        te = op["test"]
        calls = test > op["threshold"]
        metrics["points"].append(
            {
                "prior": op["prior"],
                "threshold": op["threshold"],
                "cal_tp": op["cal"]["tp"],
                "cal_fp": op["cal"]["fp"],
                "tp": te["tp"],
                "fp": te["fp"],
                "r": te["recall"],
                "p": te["projected_precision"],
                "qualified": te["qualified_recall"],
                "implicit_tp": sum(
                    int(c)
                    for c, r in zip(calls, parts["test"], strict=True)
                    if r.metadata.get("expression") == "Implicit"
                ),
            }
        )
    a, b = output["cal"], output["test"]
    tau = curve.select(a, curve.labels(parts["cal"]), 0.80)
    m = curve.measure(b, y.tolist(), tau, 0.80)
    metrics["observed"] = {
        "p": m["precision"],
        "r": m["recall"],
        "qualified": m["qualified_recall"],
        "threshold": tau,
    }
    return metrics


def folds(parts):
    import torch

    return torch.tensor(
        [
            int.from_bytes(
                hashlib.sha256(
                    str(s.metadata.get("post", s.sample_id)).encode()
                ).digest()[:4],
                "little",
            )
            % 4
            for s in parts["train"]
        ]
    )


def diversify(x, weight, budget):
    """Greedily discount squared correlations with dimensions already selected."""
    import torch

    pool = weight.topk(min(len(weight), 8 * budget)).indices
    features = x[:, pool]
    z = torch.nn.functional.normalize(features - features.mean(0), dim=0)
    corr = (z.T @ z).square()
    score = weight[pool].clone()
    cost = torch.ones_like(score)
    keep = []
    for _ in range(min(budget, len(score))):
        idx = int((score / cost).argmax())
        keep.append(idx)
        score[idx] = -torch.inf
        cost += corr[idx]
    return pool[keep]


def select_dimensions(x, labels, groups, method, budget=256):
    """Score feature polarity stability across held-out post groups using training rows only."""
    import torch

    if len(x) != len(labels) or len(groups) != len(labels):
        raise ValueError("Row mismatch")
    contrast = x[labels].mean(0) - x[~labels].mean(0)
    if method == "random":
        return torch.randperm(x.shape[1], generator=torch.Generator().manual_seed(42))[
            :budget
        ]
    if method == "fisher":
        weight = contrast.abs()
    elif method in ("stable", "tail", "diverse"):
        sign = contrast.sign()
        values = []
        for fold in range(4):
            train = groups != fold
            plus = x[train & labels]
            minus = x[train & ~labels]
            if len(plus) and len(minus):
                values.append(sign * (plus.mean(0) - minus.mean(0)))
        if not values:
            raise ValueError("Need both labels")
        weight = torch.stack(values).amin(0).clamp_min(0)
        if method in ("tail", "diverse"):
            z = x[~labels] * sign
            width = max(1, len(z) // 20)
            weight = weight / (0.5 + z.topk(width, dim=0).values.mean(0) - z.mean(0))
    else:
        raise ValueError(method)
    if method == "diverse":
        return diversify(x, weight, budget)
    return weight.topk(min(budget, len(weight))).indices


def inputs(raw):
    import torch

    settings = {}
    data = {}
    for name, v in raw.items():
        u = {k: torch.nn.functional.normalize(t.float(), dim=1) for k, t in v.items()}
        std, mu = torch.std_mean(u["train"], dim=0, unbiased=False)
        settings[name] = (mu, std.clamp_min(1e-6))
        data[name] = {
            k: ((x - mu) / settings[name][1]).clamp(-8, 8) for k, x in u.items()
        }
    return data, settings


def transform(cache, settings, keys, index=None):
    import torch

    zs = []
    for name in keys:
        mu, scale = settings[name]
        zs.append(
            (
                (torch.nn.functional.normalize(cache[name].float(), dim=1) - mu) / scale
            ).clamp(-8, 8)
        )
    x = torch.cat(zs, 1)
    return x[:, index] if index is not None else x


def assess(features, parts, kind, seed):
    heads = []
    info, logits = size.layers.predict(features, parts, kind, seed, on_fit=heads.append)
    return (
        {**info, "seed": seed, **scores(parts, size.layers.prob(logits))},
        logits,
        heads[0],
    )


def run(parts, raw, n, save, full):
    import numpy as np
    import torch

    parts = clip(parts, n)
    y = torch.tensor(curve.labels(parts["train"]))
    group = folds(parts)
    data, settings = inputs(subset(raw, n))
    x = {k: torch.cat([data[name][k] for name in MIX], 1) for k in parts}
    results = {}
    selected = {}
    save.mkdir(exist_ok=True, parents=True)
    for target in (
        "last",
        "random",
        "diverse",
        "fisher",
        "stable",
        "tail",
        "mid",
        "late",
        "mean",
        "att_in",
        "resid",
        "down_in",
        "concat",
    ):
        if not full and target not in ("last", "tail", "fisher"):
            continue
        if target in FEATURES:
            key = (target,)
            idx = None
            v = data[target]
        else:
            key = MIX
            idx = (
                None
                if target == "concat"
                else select_dimensions(x["train"], y, group, target)
            )
            v = x if idx is None else {k: t[:, idx] for k, t in x.items()}
            if idx is not None:
                counts = np.bincount(
                    np.searchsorted(
                        np.cumsum([data[a]["train"].shape[1] for a in key]),
                        idx.numpy(),
                        side="right",
                    ),
                    minlength=len(key),
                )
                selected[target] = dict(zip(key, counts.tolist(), strict=True))
        kinds = (
            ["linear", "mlp"]
            if target
            in ("last", "tail", "fisher", "stable", "concat", "random", "diverse")
            else ["linear"]
        )
        for kind in kinds:
            title = target + "_" + kind
            start = time.monotonic()
            records = []
            nets = []
            logits = []
            for seed in SEEDS:
                info, z, net = assess(v, parts, kind, seed)
                records.append(info)
                nets.append(net)
                logits.append(z)
            win = max(range(len(records)), key=lambda i: records[i]["rank"])
            ensemble = {
                k: torch.stack([z[k] for z in logits]).mean(0) for k in logits[0]
            }
            results[title] = {
                "runs": records,
                "saved_seed": records[win]["seed"],
                "seconds": time.monotonic() - start,
                "avg": scores(parts, size.layers.prob(ensemble)),
            }
            if target in (
                "last",
                "tail",
                "fisher",
                "stable",
                "concat",
                "random",
                "diverse",
            ):
                bundle = {
                    "weights": nets[win].state_dict(),
                    "kind": kind,
                    "seed": records[win]["seed"],
                    "settings": {a: settings[a] for a in key},
                    "index": idx,
                    "keys": key,
                    "points": records[win]["points"],
                }
                torch.save(bundle, save / (title + ".pt"))
    return {"n": n, "methods": results, "selected": selected}


def score_saved(bundle, raw):
    import torch

    x = transform(raw, bundle["settings"], bundle["keys"], bundle["index"])
    f = torch.nn.functional
    w = bundle["weights"]
    if bundle["kind"] == "linear":
        return f.linear(x, w["weight"], w["bias"]).flatten()
    h = f.gelu(f.linear(x, w["0.weight"], w["0.bias"]))
    return f.linear(h, w["3.weight"], w["3.bias"]).flatten()


def transfer(source, parts, raw):
    import torch

    results = {}
    for head in ["last_linear", "last_mlp", "tail_linear", "tail_mlp"]:
        w = torch.load(source / (head + ".pt"), map_location="cpu", weights_only=True)
        pred = size.layers.prob({k: score_saved(w, raw[k]) for k in ("cal", "test")})
        info = scores(parts, pred)
        info["source_thresholds"] = []
        for p in w["points"]:
            m = curve.measure(
                pred["test"],
                curve.labels(parts["test"]),
                p["threshold"],
                0.80,
                target=p["prior"],
            )
            info["source_thresholds"].append(
                {
                    "prior": p["prior"],
                    "p": m["projected_precision"],
                    "r": m["recall"],
                    "qualified": m["qualified_recall"],
                    "tp": m["tp"],
                    "fp": m["fp"],
                }
            )
        results[head] = info
    return results


def main():
    import torch

    torch.set_num_threads(4)
    parser = cap.arguments()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--save", type=Path, required=True)
    args = parser.parse_args()
    schema, _ = size.prepare(json.loads(args.pack.read_text()))
    domains = cap.partition(args.data, args.external)
    revision = Path(args.model_path).name
    save = args.save / revision
    report = {"revision": revision, "domains": {}}
    args.out.parent.mkdir(exist_ok=True, parents=True)
    if args.out.exists():
        report = json.loads(args.out.read_text())
        if report["revision"] != revision:
            raise ValueError("Revision changed")
    for name in args.domains:
        parts = domains[name]
        raw = load(args, schema, parts)
        out = report["domains"].setdefault(
            name,
            {
                "support": {
                    k: [len(v), sum(curve.labels(v))] for k, v in parts.items()
                },
                "budgets": {},
            },
        )
        if name != "sccd":
            out["transfer"] = transfer(save / "sccd" / "4000", parts, raw)
        root = cap.root(args, schema, parts["train"])
        shared = torch.load(root / "frozen.pt", map_location="cpu", weights_only=True)
        out["native"] = scores(
            parts,
            {
                k: curve.use_features(
                    raw[k]["last"], shared["w"], shared["temperature"]
                )
                for k in ("cal", "test")
            },
        )
        for n in [4000, 400, 80] if name == "sccd" else [400, 80]:
            if str(n) in out["budgets"]:
                continue
            print(name, n, flush=True)
            directory = save / name / str(n)
            result = run(parts, raw, n, directory, n == 4000)
            # Replay both the full and the selected-feature head from the on-disk state.
            for head in ("last_mlp", "tail_mlp"):
                w = torch.load(
                    directory / (head + ".pt"), map_location="cpu", weights_only=True
                )
                pred = size.layers.prob(
                    {k: score_saved(w, raw[k]) for k in ("cal", "test")}
                )
                ref = next(
                    r for r in result["methods"][head]["runs"] if r["seed"] == w["seed"]
                )
                if scores(parts, pred)["points"] != ref["points"]:
                    raise ValueError("Saved model mismatch")
            out["budgets"][str(n)] = result
            curve.atomic_write(args.out, report)
            print(name, n, "complete", flush=True)


if __name__ == "__main__":
    main()
