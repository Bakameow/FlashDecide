"""Control for same-thread confounding, verify averaged linear heads and seed uncertainty."""

import json
from pathlib import Path

if __package__:
    from . import d3_readouts as exp
else:
    import d3_readouts as exp


def group_features(x, rows):
    from collections import defaultdict

    import torch

    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r.metadata["post"]].append(i)
    other = torch.zeros_like(x)
    for idx in groups.values():
        if len(idx) < 2:
            continue
        z = x[idx]
        other[idx] = (z.sum(0) - z) / (len(idx) - 1)
    return other


def fit(x, parts, seed, kind):
    import torch
    from torch import nn

    n = x["train"].shape[1]
    torch.manual_seed(seed)
    y = torch.tensor(exp.curve.labels(parts["train"]), dtype=torch.float32)
    val = torch.tensor(exp.curve.labels(parts["val"]))
    net = (
        nn.Linear(n, 1)
        if kind == "linear"
        else nn.Sequential(
            nn.Linear(n, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 1)
        )
    )
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.05)
    g = group_features(x["train"], parts["train"]) if "thread" in kind else None
    best = -1
    for epoch in range(1, 21):
        net.train()
        for ids in torch.randperm(len(y)).split(256):
            optimizer.zero_grad(set_to_none=True)
            v = x["train"][ids]
            logits = net(v).flatten()
            targets = y[ids]
            loss = nn.functional.binary_cross_entropy_with_logits(logits, targets)
            if g is not None:
                centered = net(v - 0.5 * g[ids]).flatten()
                loss = 0.5 * (
                    loss
                    + nn.functional.binary_cross_entropy_with_logits(centered, targets)
                )
            if "pair" in kind:
                pos = logits[targets == 1]
                neg = logits[targets == 0]
                if len(pos) and len(neg):
                    tail = neg.topk(max(1, len(neg) // 20)).values
                    loss = (
                        loss + 0.25 * nn.functional.softplus(tail[:, None] - pos).mean()
                    )
            loss.backward()
            optimizer.step()
        if epoch in (1, 2, 5, 10, 20):
            net.eval()
            with torch.no_grad():
                rank = exp.size.layers.rank_score(net(x["val"]).flatten(), val)
            if rank > best:
                best = rank
                state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                chosen = epoch
    net.load_state_dict(state)
    with torch.inference_mode():
        raw = {k: net(x[k]).flatten() for k in ("cal", "test")}
    return (
        state,
        raw,
        {
            "seed": seed,
            "epoch": chosen,
            "rank": best,
            **exp.scores(parts, exp.size.layers.prob(raw)),
        },
    )


def combine(pred, penalty=0.0):
    import torch

    out = {}
    for k in pred[0]:
        scores = torch.stack([r[k] for r in pred])
        out[k] = scores.mean(0) - penalty * scores.std(0, unbiased=False)
    return out


def replay(x, states):
    import torch
    import torch.nn.functional as f

    if "weight" in states[0]:
        w = torch.stack([s["weight"] for s in states]).mean(0)
        b = torch.stack([s["bias"] for s in states]).mean(0)
        return f.linear(x, w, b).flatten()
    z = f.gelu(
        f.linear(
            x,
            torch.cat([s["0.weight"] for s in states]),
            torch.cat([s["0.bias"] for s in states]),
        )
    )
    return f.linear(
        z,
        torch.cat([s["3.weight"] for s in states], 1) / len(states),
        torch.stack([s["3.bias"] for s in states]).mean(0),
    ).flatten()


def main():
    import torch

    torch.set_num_threads(4)
    parser = exp.cap.arguments()
    parser.add_argument("--save", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    revision = Path(args.model_path).name
    schema, _ = exp.size.prepare(json.loads(args.pack.read_text()))
    save = args.save / revision / "thread"
    save.mkdir(exist_ok=True, parents=True)
    parts = exp.cap.partition(args.data, args.external)["sccd"]
    src = Path(__file__).parent / "results"
    aliases = {
        json.loads(f.read_text())["revision"]: f
        for f in src.glob("sccd_size_*.json")
        if "floors" not in f.name
    }
    old = json.loads(aliases[revision].read_text()) if revision in aliases else None
    raw = {}
    for k, rows in parts.items():
        root = exp.cap.root(args, schema, rows).parent
        chunks = []
        for i in range(0, len(rows), 512):
            name = f"{i}.pt"
            if revision == exp.size.MINI:
                z = torch.load(
                    root / "context_v1" / name, map_location="cpu", weights_only=True
                )["features"]["last32"]
            else:
                z = torch.load(root / name, map_location="cpu", weights_only=True)
            chunks.append(z)
        raw[k] = torch.cat(chunks)
    report = {"revision": revision, "budgets": {}}
    for n in (400, 4000):
        cut = exp.clip(parts, n)
        obs, settings = exp.inputs({"last": exp.clip(raw, n)})
        x = obs["last"]
        results = {}
        for kind in ("linear", "mlp", "thread", "pair", "thread_pair"):
            runs = []
            states = []
            pred = []
            for seed in exp.SEEDS:
                model, z, info = fit(x, cut, seed, kind)
                states.append(model)
                pred.append(z)
                runs.append(info)
            if old is not None and n == 4000 and kind in ("linear", "mlp"):
                for a, b in zip(runs, old[kind]["runs"], strict=True):
                    keys = ("tp", "fp", "threshold")
                    if any(
                        p[k] != q[k]
                        for p, q in zip(a["points"], b["points"], strict=True)
                        for k in keys
                    ):
                        raise ValueError("Base parity failed")
            joint = combine(pred)
            merged = {k: replay(x[k], states) for k in joint}
            error = max(float((merged[k] - joint[k]).abs().max()) for k in joint)
            if error > 1e-3:
                raise ValueError("Merge error")
            mean = exp.scores(cut, exp.size.layers.prob(merged))
            conservative = exp.scores(cut, exp.size.layers.prob(combine(pred, 1.0)))
            results[kind] = {
                "runs": runs,
                "avg": mean,
                "conservative": conservative,
                "merge_error": error,
            }
            torch.save(
                {"settings": settings, "states": states, "points": mean["points"]},
                save / f"{n}_{kind}.pt",
            )
            print(n, kind, mean["ap"], mean["points"][-1]["qualified"], flush=True)
        report["budgets"][str(n)] = results
        exp.curve.atomic_write(args.out, report)


if __name__ == "__main__":
    main()
