"""Budgeted SCCD routing. Fit both cutoffs on calibration and count missed positives globally."""

import copy
import json
from pathlib import Path

if __package__:
    from . import d3_thread as th
else:
    import d3_thread as th

exp = th.exp
curve = exp.curve
BUDGETS = (0.01, 0.05, 0.10, 0.20, 1.0)


def gate(scores, y, prior, budget):
    """Admit an upper tail within the projected traffic budget, preserving ties."""
    import numpy as np

    s = np.asarray(scores)
    pos = np.asarray(y, dtype=bool)
    if (
        s.shape != pos.shape
        or not (0 < pos.sum() < len(pos))
        or not np.isfinite(s).all()
    ):
        raise ValueError("Need finite scores and both classes")
    if not (0 < prior < 1 and 0 <= budget <= 1):
        raise ValueError("Invalid prior or budget")
    order = np.argsort(-s, kind="stable")
    t = np.cumsum(pos[order])
    f = np.arange(1, len(t) + 1) - t
    mass = prior * t / pos.sum() + (1 - prior) * f / (~pos).sum()
    i = int(np.searchsorted(mass, budget + 1e-12, side="right"))
    return float(s[order[i]]) if i < len(order) else -1.0


def routed(low, high, tau, mix):
    return [
        (1 - mix) * h + mix * l if l > tau else 0.0
        for l, h in zip(low, high, strict=True)
    ]


def score(low, high, y, prior, budget, mix, fixed):
    tau = gate(low["cal"], y["cal"], prior, budget)
    predictions = {k: routed(low[k], high[k], tau, mix) for k in y}
    cutoff = (
        fixed
        if fixed is not None
        else curve.select(predictions["cal"], y["cal"], target=prior)
    )
    out = {"prior": prior, "budget": budget, "gate": tau, "threshold": cutoff}
    for k in y:
        a = curve.measure(low[k], y[k], tau, target=prior)
        m = curve.measure(predictions[k], y[k], cutoff, target=prior)
        out[k] = {
            "share": prior * a["recall"] + (1 - prior) * a["fp"] / (a["fp"] + a["tn"]),
            "gate_recall": a["recall"],
            "tp": m["tp"],
            "fp": m["fp"],
            "p": m["projected_precision"],
            "r": m["recall"],
            "qualified": m["qualified_recall"],
        }
    return out


def features(args, schema, parts, revision):
    import torch

    args = copy.copy(args)
    args.model_path = revision
    out = {}
    for k, rows in parts.items():
        folder = exp.cap.root(args, schema, rows).parent
        chunks = []
        for i in range(0, len(rows), 512):
            f = folder / f"{i}.pt"
            if revision == exp.size.MINI:
                z = torch.load(
                    folder / "context_v1" / f.name,
                    map_location="cpu",
                    weights_only=True,
                )["features"]["last32"]
            else:
                z = torch.load(f, map_location="cpu", weights_only=True)
            chunks.append(z)
        out[k] = torch.cat(chunks)
    return out


def read(args, x, revision, task, y):
    import torch

    b = torch.load(
        args.save / revision / "thread" / (task + ".pt"),
        map_location="cpu",
        weights_only=True,
    )
    prob = exp.size.layers.prob(
        {
            k: th.replay(
                exp.transform({"last": v}, b["settings"], ("last",)), b["states"]
            )
            for k, v in x.items()
        }
    )
    for p in b["points"]:
        t = curve.select(prob["cal"], y["cal"], target=p["prior"])
        a = curve.measure(prob["test"], y["test"], t, target=p["prior"])
        if (a["tp"], a["fp"], t) != (p["tp"], p["fp"], p["threshold"]):
            raise ValueError("Frozen control mismatch")
    return prob


def resample(rows):
    """Pair the test posts across cascades and the corresponding full Mini baseline."""
    import numpy as np

    unique, post = np.unique([r.metadata["post"] for r in rows], return_inverse=True)
    m = len(unique)
    reps = np.random.default_rng(20261220).multinomial(m, np.full(m, 1 / m), size=2000)
    y = np.asarray(curve.labels(rows), dtype=bool)

    def count(mask):
        return reps @ np.bincount(post, weights=mask.astype(float), minlength=m)

    pos = count(y)
    neg = count(~y)
    if min(pos.min(), neg.min()) <= 0:
        raise ValueError("single-class sample")

    def evaluate(calls, base, prior):
        recall = count(calls & y) / pos
        delta = recall - count(base & y) / pos
        fp = count(calls & ~y) / neg
        p = prior * recall / np.maximum(1e-18, prior * recall + (1 - prior) * fp)
        return {
            "fraction": float((p >= 0.80).mean()),
            "recall_difference": np.quantile(delta, [0.025, 0.975]).tolist(),
        }

    return evaluate


def main():
    import numpy as np
    import torch

    torch.set_num_threads(4)
    parser = exp.cap.arguments()
    parser.add_argument("--save", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    schema, _ = exp.size.prepare(json.loads(args.pack.read_text()))
    parts = {
        k: v
        for k, v in exp.cap.partition(args.data, args.external)["sccd"].items()
        if k in ("cal", "test")
    }
    y = {k: curve.labels(v) for k, v in parts.items()}
    rev = exp.size.MINI
    paired = resample(parts["test"])
    staff = features(args, schema, parts, rev)
    costly = {
        f"{n}_{k}": read(args, staff, rev, f"{n}_{k}", y)
        for n in [400, 4000]
        for k in ["mlp", "thread", "pair"]
    }
    out = []
    for model in ["edge", "lite", "nano"]:
        light = json.loads((args.save / f"{model}_thread.json").read_text())["revision"]
        cache = features(args, schema, parts, light)
        for n in [400, 4000]:
            low = read(args, cache, light, f"{n}_mlp", y)
            for method in ["mlp", "thread", "pair"]:
                high = costly[f"{n}_{method}"]
                for prior in curve.data.RATES:
                    baseline = curve.select(high["cal"], y["cal"], target=prior)
                    for budget in BUDGETS:
                        for kind, mix, fixed in [
                            ("fixed", 0.0, baseline),
                            ("refit", 0.0, None),
                            ("blend", 0.5, None),
                        ]:
                            rec = score(low, high, y, prior, budget, mix, fixed)
                            pred = routed(low["test"], high["test"], rec["gate"], mix)
                            rec["bootstrap"] = paired(
                                np.asarray(pred) > rec["threshold"],
                                np.asarray(high["test"]) > baseline,
                                prior,
                            )
                            out.append(
                                {
                                    "model": model,
                                    "train": n,
                                    "mini_head": method,
                                    "action": kind,
                                    **rec,
                                }
                            )
    curve.atomic_write(args.out, {"rows": out})
    print("verified controls, cascade points", len(out))


if __name__ == "__main__":
    main()
