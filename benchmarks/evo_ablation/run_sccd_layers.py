"""SCCD layer, pooling, head and encoder ablations under the shared input protocol."""

import json
from pathlib import Path

if __package__:
    from . import sccd_external as ext
    from . import sccd_tail as metrics
    from .sccd_budget_stability import bootstrap, interval
    from .sccd_lowrank import rank_score
else:
    from sccd_budget_stability import bootstrap, interval

    import sccd_external as ext
    import sccd_tail as metrics
    from sccd_lowrank import rank_score

data = ext.data
curve = metrics.curve
BGE = "7999e1d3359715c523056ef9478215996d62a620"
QWEN = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


def read(args, parts, schema, source):
    import torch

    features = {}
    for k, rows in parts.items():
        root = args.cache / data.key_for(
            schema, rows, Path(args.model_path).name, args.batch
        )
        values = {}
        for i in range(0, len(rows), 512):

            def get(path, i=i):
                return torch.load(
                    path / f"{i}.pt", map_location="cpu", weights_only=True
                )

            if source == "d3":
                blocks = get(root / "layers_v1")
                blocks["last32"] = get(root)
            else:
                blocks = get(ext.external_root(args, rows, Path(source)))
            for name, t in blocks.items():
                values.setdefault(name, []).append(t)
        for name, blocks in values.items():
            x = torch.cat(blocks)
            if len(x) != len(rows) or not torch.isfinite(x).all():
                raise ValueError("Invalid features")
            features.setdefault(name, {})[k] = x
    return features


def standardize(values):
    import torch

    u = {k: torch.nn.functional.normalize(v, dim=1) for k, v in values.items()}
    std, mu = torch.std_mean(u["train"], dim=0, unbiased=False)
    return {k: ((v - mu) / std.clamp_min(1e-6)).clamp(-8, 8) for k, v in u.items()}


def predict(x, parts, kind, seed=42, *, on_fit=None):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    d = x["train"].shape[1]
    net = (
        nn.Linear(d, 1)
        if kind == "linear"
        else nn.Sequential(
            nn.Linear(d, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 1)
        )
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.05)
    y = torch.tensor(curve.labels(parts["train"]), dtype=torch.float32)
    val = torch.tensor(curve.labels(parts["val"]))
    best = -1
    ranks = []
    for epoch in range(1, 21):
        net.train()
        for ids in torch.randperm(len(y)).split(256):
            opt.zero_grad(set_to_none=True)
            logits = net(x["train"][ids]).flatten()
            labels = y[ids]
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels)
            if kind == "hard":
                neg = logits[labels == 0]
                pos = logits[labels == 1]
                if len(neg) and len(pos):
                    tail = neg.topk(max(1, len(neg) // 20)).values
                    loss = (
                        loss + 0.25 * nn.functional.softplus(tail[:, None] - pos).mean()
                    )
            loss.backward()
            opt.step()
        if epoch not in (1, 2, 5, 10, 20):
            continue
        net.eval()
        with torch.no_grad():
            rank = rank_score(net(x["val"]).flatten(), val)
        ranks.append([epoch, rank])
        if rank > best:
            best = rank
            chosen = epoch
            state = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    if on_fit is not None:
        on_fit(net)
    with torch.no_grad():
        return {
            "rank": best,
            "epoch": chosen,
            "ranks": ranks,
            "parameters": sum(p.numel() for p in net.parameters()),
        }, {k: net(x[k]).flatten() for k in ("cal", "test")}


def prob(values):
    import torch

    return {k: torch.sigmoid(v.double() / 8).tolist() for k, v in values.items()}


def control(args, x, parts):
    from safetensors.torch import load_file

    head = load_file(Path(args.model_path) / "readout.safetensors")["weight"].float()
    w, path = curve.train_probe(
        x["train"], parts["train"], x["val"], parts["val"], head[0] - head[1]
    )
    scores = {k: curve.apply_probe(w, x[k]) for k in ("cal", "test")}
    ref = json.loads((Path(__file__).parent / "results/sccd_shared.json").read_text())[
        "budgets"
    ][-1]["shared"]
    if ref["step"] != w[2] or ref["points"] != curve.operating_points(
        parts["cal"], scores["cal"], parts["test"], scores["test"]
    ):
        raise ValueError("Previous operating points changed")
    return {
        "rank": max(v for _, v in path),
        "step": w[2],
        "parameters": head.shape[1] + 1,
    }, scores


def stability(rows, runs, report):
    import numpy as np

    y = np.array(curve.labels(rows), dtype=bool)
    posts, groups = np.unique([r.metadata["post"] for r in rows], return_inverse=True)
    n = len(posts)
    draws = np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), size=2000)
    reference = {}
    for name, (_, scores) in runs.items():
        for row in report["results"][name]["rates"]:
            point = next(p for p in row["floors"] if p["floor"] == 0.8)
            calls = np.array(scores["test"]) > point["tau"]
            recall, met = bootstrap(groups, y, calls, row["prior"], draws)
            ref = reference.setdefault(row["prior"], recall)
            point.update(
                bootstrap_pass=float(met.mean()),
                raw_recall_difference=interval(recall - ref),
                implicit_tp=sum(
                    bool(c) and r.metadata["expression"] == "Implicit"
                    for c, r in zip(calls, rows)
                ),
            )


def main():
    import torch

    torch.set_num_threads(4)
    parser = data.arguments()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=["d3", "bge", "qwen"],
        default=["d3", "bge", "qwen"],
    )
    parser.add_argument("--seed-sweep", type=Path)
    args = parser.parse_args()
    sensitivity = {}
    parts = data.partition(args.data)
    schema = data.TypedOptionSchema.from_dict(
        json.loads(args.pack.read_text())["initial_schema"]
    )
    report = {
        "sources": args.sources,
        "checkpoint": Path(args.model_path).name,
        "prompt": schema.content_fingerprint(),
        "bge": BGE,
        "qwen": QWEN,
        "seed": 42,
        "results": {},
    }
    runs = {}
    for source in args.sources:
        raw = read(args, parts, schema, {"bge": BGE, "qwen": QWEN, "d3": "d3"}[source])
        if source == "d3":
            runs["previous"] = control(args, raw["last32"], parts)
        values = {name: standardize(x) for name, x in raw.items()}
        if source == "d3":
            for name, keys in (
                ("concat", ("last16", "last24", "last32")),
                ("fusion", ("last16", "mean16", "last32", "mean32")),
            ):
                values[name] = {
                    k: torch.cat([values[key][k] for key in keys], dim=1) for k in parts
                }
        for name, x in values.items():
            kinds = ["linear", "mlp"]
            if name in ("last32", "fusion", "bge_cls", "qwen_mean"):
                kinds.append("hard")
            for kind in kinds:
                tag = name + "_" + kind
                info, scores = predict(x, parts, kind)
                runs[tag] = info, prob(scores)
                if args.seed_sweep and source == "d3":
                    sensitivity[tag] = []
                    for seed in (42, 43, 44, 45, 46):
                        meta, logits = (
                            (info, scores)
                            if seed == 42
                            else predict(x, parts, kind, seed)
                        )
                        pred = prob(logits)
                        pts = curve.operating_points(
                            parts["cal"], pred["cal"], parts["test"], pred["test"]
                        )
                        sensitivity[tag].append(
                            {
                                "seed": seed,
                                "rank": meta["rank"],
                                "points": [
                                    {
                                        "prior": pt["prior"],
                                        "tp": pt["test"]["tp"],
                                        "fp": pt["test"]["fp"],
                                        "qualified": pt["test"]["qualified_recall"],
                                    }
                                    for pt in pts
                                ],
                            }
                        )
                print(tag, info["rank"], flush=True)
        if source == "bge":
            for mode in ("frozen", "lora"):
                root = ext.external_root(args, parts["train"], Path(BGE))
                result = torch.load(
                    root / f"{mode}_v1.pt", map_location="cpu", weights_only=True
                )
                if result["keys"] != {
                    k: ext.external_root(args, v, Path(BGE)).parent.name
                    for k, v in parts.items()
                }:
                    raise ValueError("Adapter split mismatch")
                info = result["info"]
                info["rank"] = max(info["ranks"])
                runs["bge_" + mode] = (
                    info,
                    prob({k: result[k] for k in ("cal", "test")}),
                )
    report["validation_choice"] = max(runs, key=lambda name: runs[name][0]["rank"])
    for name, (info, scores) in runs.items():
        report["results"][name] = {**info, **metrics.evaluate(parts, scores)}
    if "previous" in runs:
        stability(parts["test"], runs, report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    curve.atomic_write(args.out, report)
    if args.seed_sweep:
        args.seed_sweep.parent.mkdir(parents=True, exist_ok=True)
        curve.atomic_write(args.seed_sweep, sensitivity)


if __name__ == "__main__":
    main()
