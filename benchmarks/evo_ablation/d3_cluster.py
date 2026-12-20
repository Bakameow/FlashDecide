"""Paired post bootstrap of fixed SCCD thresholds. Never resample features across posts."""

import json
from pathlib import Path

if __package__:
    from . import d3_thread as thread
else:
    import d3_thread as thread

exp = thread.exp


def main():
    import numpy as np
    import torch

    torch.set_num_threads(4)
    parser = exp.cap.arguments()
    parser.add_argument("--save", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rev = Path(args.model_path).name
    schema, _ = exp.size.prepare(json.loads(args.pack.read_text()))
    parts = exp.cap.partition(args.data, args.external)["sccd"]
    rows = parts["test"]
    root = exp.cap.root(args, schema, rows).parent
    chunks = []
    for i in range(0, len(rows), 512):
        name = f"{i}.pt"
        if rev == exp.size.MINI:
            z = torch.load(
                root / "context_v1" / name, map_location="cpu", weights_only=True
            )["features"]["last32"]
        else:
            z = torch.load(root / name, map_location="cpu", weights_only=True)
        chunks.append(z)
    x = torch.cat(chunks)
    unique, post = np.unique([s.metadata["post"] for s in rows], return_inverse=True)
    m = len(unique)
    reps = np.random.default_rng(20261220).multinomial(m, np.full(m, 1 / m), size=2000)
    y = np.array(exp.curve.labels(rows))

    def count(mask):
        return np.bincount(post, weights=mask.astype(float), minlength=m)

    pos = reps @ count(y)
    neg = reps @ count(~y)
    if min(pos.min(), neg.min()) <= 0:
        raise ValueError("Single-class draw")
    out = {"revision": rev, "posts": m, "reps": len(reps), "budgets": {}}
    for n in (400, 4000):
        variants = {}
        for method in ("mlp", "thread", "pair", "thread_pair"):
            file = args.save / rev / "thread" / f"{n}_{method}.pt"
            b = torch.load(file, map_location="cpu", weights_only=True)
            v = exp.transform({"last": x}, b["settings"], ("last",))
            prob = np.array(
                exp.size.layers.prob({"test": thread.replay(v, b["states"])})["test"]
            )
            variants[method] = []
            for op in b["points"]:
                calls = prob > op["threshold"]
                tp = count(calls & y)
                fp = count(calls & ~y)
                if int(tp.sum()) != op["tp"] or int(fp.sum()) != op["fp"]:
                    raise ValueError("Merged score mismatch")
                q = op["prior"]
                r = (reps @ tp) / pos
                f = (reps @ fp) / neg
                precision = q * r / np.maximum(1e-18, q * r + (1 - q) * f)
                variants[method].append(
                    {
                        "prior": q,
                        "tp_posts": int((tp > 0).sum()),
                        "fp_posts": int((fp > 0).sum()),
                        "max_tp_share": float(tp.max() / max(tp.sum(), 1)),
                        "p80_fraction": float((precision >= 0.8).mean()),
                        "recall_interval": np.quantile(r, [0.025, 0.975]).tolist(),
                        "draw": r,
                    }
                )
        for variant in variants.values():
            for a, base in zip(variant, variants["mlp"], strict=True):
                a["difference_interval"] = np.quantile(
                    a["draw"] - base["draw"], [0.025, 0.975]
                ).tolist()
        for records in variants.values():
            for record in records:
                del record["draw"]
        out["budgets"][str(n)] = variants
    exp.curve.atomic_write(args.out, out)


if __name__ == "__main__":
    main()
