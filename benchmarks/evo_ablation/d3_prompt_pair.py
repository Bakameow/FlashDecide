"""Score an evolved prompt, prompt fusion and teacher supervision under a matched 5k budget."""

import json
from pathlib import Path

if __package__:
    from . import d3_readouts as exp
else:
    import d3_readouts as exp

cap = exp.cap
size = exp.size


def evaluate(parts, x, teacher=None, peer=None):
    import torch
    from torch import nn

    results = []
    all_scores = []
    states = []
    y = torch.tensor(exp.curve.labels(parts["train"]), dtype=torch.float32)
    val = torch.tensor(exp.curve.labels(parts["val"]))
    for seed in exp.SEEDS:
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Linear(x["train"].shape[1], 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.05)
        best = -1
        for epoch in range(1, 21):
            model.train()
            for ids in torch.randperm(len(y)).split(256):
                opt.zero_grad(set_to_none=True)
                a = model(x["train"][ids]).flatten()
                loss = nn.functional.binary_cross_entropy_with_logits(a, y[ids])
                if peer is not None:
                    b = model(peer["train"][ids]).flatten()
                    loss = 0.5 * (
                        loss + nn.functional.binary_cross_entropy_with_logits(b, y[ids])
                    )
                    loss = loss + 0.25 * (a.sigmoid() - b.sigmoid()).square().mean()
                if teacher is not None:
                    loss = (
                        0.6 * loss
                        + 0.4
                        * 4
                        * nn.functional.binary_cross_entropy_with_logits(
                            a / 2, teacher[ids]
                        )
                    )
                loss.backward()
                opt.step()
            if epoch in (1, 2, 5, 10, 20):
                model.eval()
                with torch.no_grad():
                    r = size.layers.rank_score(model(x["val"]).flatten(), val)
                if r > best:
                    best = r
                    chosen = epoch
                    state = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            logits = {k: model(x[k]).flatten() for k in ("cal", "test")}
        results.append(
            dict(
                seed=seed,
                epoch=chosen,
                validation=best,
                **exp.scores(parts, size.layers.prob(logits)),
            )
        )
        all_scores.append(logits)
        states.append(state)
    avg = {k: torch.stack([a[k] for a in all_scores]).mean(0) for k in ("cal", "test")}
    return (
        {
            "runs": results,
            "avg": exp.scores(parts, size.layers.prob(avg)),
        },
        all_scores,
        states,
    )


def teach(parts, mini):
    # Each training example gets a soft label from models trained without its post.
    import torch
    from torch import nn

    groups = exp.folds(parts)
    y = torch.tensor(exp.curve.labels(parts["train"]), dtype=torch.float32)
    teacher = torch.zeros(len(y))
    for fold in range(4):
        keep = groups != fold
        v = size.layers.standardize({"train": mini[keep], "hold": mini[~keep]})
        torch.manual_seed(42 + fold)
        model = nn.Sequential(
            nn.Linear(mini.shape[1], 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 1)
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.05)
        for _ in range(5):
            for ids in torch.randperm(int(keep.sum())).split(256):
                opt.zero_grad(set_to_none=True)
                z = model(v["train"][ids]).flatten()
                loss = nn.functional.binary_cross_entropy_with_logits(z, y[keep][ids])
                loss.backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            teacher[~keep] = torch.sigmoid(model(v["hold"]).flatten() / 2)
    return teacher


def main():
    import torch

    torch.set_num_threads(4)
    parser = cap.arguments()
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    original = json.loads(
        (Path(__file__).parent / "results/sccd_size_nano.json").read_text()
    )
    rev = Path(args.model_path).name
    if rev != original["revision"]:
        raise ValueError("Use Nano with its archived prompt")
    base, pe = [
        cap.data.TypedOptionSchema.from_dict(original[k])
        for k in ("base", "selected_schema")
    ]
    parts = cap.partition(args.data, args.external)["sccd"]

    def cached(schema, k, revision=rev):
        return args.cache / cap.data.key_for(schema, parts[k], revision, args.batch)

    missing = any(
        not (cached(s, k) / f"{i}.pt").exists()
        for s in [base, pe]
        for k, rows in parts.items()
        for i in range(0, len(rows), 512)
    )
    model = (
        cap.data.ScheduledD3Backend(args.model_path, batch_size=args.batch)
        if missing
        else None
    )
    x0 = {
        k: cap.data.features(model, base, rows, args.cache, rev, args.batch)
        for k, rows in parts.items()
    }
    xp = {
        k: cap.data.features(model, pe, rows, args.cache, rev, args.batch)
        for k, rows in parts.items()
    }

    def load(i):
        return torch.load(
            cached(base, "train", size.MINI) / "context_v1" / f"{i}.pt",
            map_location="cpu",
            weights_only=True,
        )["features"]["last32"]

    mini = torch.cat([load(i) for i in range(0, len(parts["train"]), 512)])
    teacher = teach(parts, mini)
    raw = {"base": x0, "evolved": xp}
    features, settings = exp.inputs(raw)
    x0 = features["base"]
    xp = features["evolved"]
    dest = args.out.parent / rev / "prompts"
    dest.mkdir(parents=True, exist_ok=True)
    cat = {k: torch.cat((x0[k], xp[k]), 1) for k in x0}
    out = {}
    seeds = {}
    for key, x, t in [
        ("base", x0, None),
        ("evolved", xp, None),
        ("concat", cat, None),
        ("distill", x0, teacher),
        ("distill_pe", xp, teacher),
        ("dual_train", x0, None),
        ("dual_train_pe", xp, None),
        ("dual_teacher", x0, teacher),
        ("dual_teacher_pe", xp, teacher),
    ]:
        peer = (xp if x is x0 else x0) if key.startswith("dual_") else None
        out[key], seeds[key], states = evaluate(parts, x, t, peer)
        idx = max(range(len(states)), key=lambda j: out[key]["runs"][j]["validation"])
        chosen = out[key]["runs"][idx]
        keys = (
            ("base", "evolved")
            if x is cat
            else (("base",) if x is x0 else ("evolved",))
        )
        bundle = {
            "keys": keys,
            "kind": "mlp",
            "index": None,
            "weights": states[idx],
            "seed": chosen["seed"],
            "points": chosen["points"],
            "settings": {k: settings[k] for k in keys},
            "schemas": {
                k: original["base" if k == "base" else "selected_schema"] for k in keys
            },
        }
        target = dest / (key + ".pt")
        torch.save(bundle, target)
        saved = torch.load(target, map_location="cpu", weights_only=True)
        scores = {
            k: exp.score_saved(saved, {j: raw[j][k] for j in keys})
            for k in ("cal", "test")
        }
        if exp.scores(parts, size.layers.prob(scores))["points"] != chosen["points"]:
            raise ValueError("Reload failed")
        print(key, flush=True)
    for r, old in zip(out["base"]["runs"], original["mlp"]["runs"], strict=True):
        if [(p["tp"], p["fp"], p["threshold"]) for p in r["points"]] != [
            (p["tp"], p["fp"], p["threshold"]) for p in old["points"]
        ]:
            raise ValueError("Base did not reproduce")
    out["mean"] = {
        "runs": [
            {
                "seed": seed,
                **exp.scores(
                    parts, size.layers.prob({k: (a[k] + b[k]) / 2 for k in a})
                ),
            }
            for seed, a, b in zip(
                exp.SEEDS, seeds["base"], seeds["evolved"], strict=True
            )
        ]
    }
    exp.curve.atomic_write(args.out, out)


if __name__ == "__main__":
    main()
