"""Repeated balanced target subsets with source-only training and fixed external test."""

import json
from pathlib import Path

if __package__:
    from . import d3_transfer as tr
else:
    import d3_transfer as tr

exp = tr.exp
cap = tr.cap


def balanced(y, seed):
    import torch

    rng = torch.Generator().manual_seed(seed)
    groups = []
    for mask in [y > 0, y < 0]:
        ids = mask.nonzero().flatten()
        groups.append(ids[torch.randperm(len(ids), generator=rng)])
    n = min(map(len, groups))
    return torch.stack([g[:n] for g in groups], dim=1).flatten()


def main():
    import torch

    torch.set_num_threads(4)
    p = cap.arguments()
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    schema, _ = exp.size.prepare(json.loads(args.pack.read_text()))
    parts = cap.partition(args.data, args.external)
    out = {"revision": Path(args.model_path).name, "domains": {}}
    cache = {}
    y = {}
    for name, rows in parts.items():
        cache[name] = {}
        for k, samples in rows.items():
            root = cap.root(args, schema, samples)
            cache[name][k] = torch.cat(
                [
                    torch.load(root / f"{i}.pt", weights_only=True, map_location="cpu")[
                        "last"
                    ]
                    for i in range(0, len(samples), 512)
                ]
            )
        y[name] = (
            torch.tensor(exp.curve.labels(rows["train"]), dtype=torch.float32) * 2 - 1
        )
    for name, rows in parts.items():
        v = cache[name]
        other = [k for k in parts if k != name]
        source = tr.train(
            torch.cat([cache[k]["train"][:400] for k in other]),
            torch.cat([y[k][:400] for k in other]),
        )
        out["domains"][name] = {}
        for n in (20, 80):
            records = []
            for seed in range(101, 121):
                ids = balanced(y[name], seed)[:n]
                x = v["train"][ids]
                target = y[name][ids]
                r = {"seed": seed}
                for key, h in (
                    ("local", tr.train(x, target)),
                    ("corrected", tr.adapt(source, x, target)),
                ):
                    pred = {
                        k: torch.sigmoid(tr.apply(h, v[k]).double()).tolist()
                        for k in ("cal", "test")
                    }
                    m = exp.scores(rows, pred)
                    r[key] = {
                        "ap": m["ap"],
                        "observed": m["observed"]["qualified"],
                        "q05": m["points"][-1]["qualified"],
                        "q01": m["points"][2]["qualified"],
                    }
                records.append(r)
            out["domains"][name][str(n)] = records
            print(name, n, flush=True)
    exp.curve.atomic_write(args.out, out)


if __name__ == "__main__":
    main()
