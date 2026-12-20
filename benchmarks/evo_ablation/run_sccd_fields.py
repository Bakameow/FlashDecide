"""Single-pass context heads and last-layer mean controls on matched SCCD rows."""

import json
from pathlib import Path

if __package__:
    from . import run_sccd_context as context
else:
    import run_sccd_context as context

ctx = context.ctx
layers = context.layers
SEEDS = context.pool.SEEDS
BASE = (
    "raw_mean_linear",
    "raw_mean_mlp",
    "mean_linear",
    "mean_mlp",
    "raw_last_linear",
    "raw_last_mlp",
    "last_linear",
    "last_mlp",
    "global24_last",
    "fusion",
)
FIELDS = ("concat", "project", "interact", "gate")


def body_vectors(args, schema, views, mode, base):
    import torch

    values = {}
    audit = {}
    for k, rows in views[mode].items():
        root = ctx.location(args, schema, rows) / "fields24_v1"
        ids = ctx.changed(views, mode, k)
        mat = base[k].clone() if base is not None else torch.zeros(len(rows), 3, 2560)
        tally = torch.zeros(5, dtype=torch.long)
        for i in range(0, len(ids), 512):
            chunk = torch.load(root / f"{i}.pt", map_location="cpu", weights_only=True)
            idx = ids[i : i + 512]
            if idx != chunk["indices"] or chunk["fields"].shape != (len(idx), 3, 2560):
                raise ValueError("Misaligned field cache")
            if not torch.equal(
                chunk["fields"].abs().sum(-1) > 0, chunk["counts"][:, :3] > 0
            ):
                raise ValueError("Invalid field mask")
            mat[idx] = chunk["fields"]
            tally += chunk["counts"].sum(0)
        if not torch.isfinite(mat).all() or (mat[:, [0, 2]].norm(dim=-1) == 0).any():
            raise ValueError("Missing post or comment")
        values[k] = mat
        audit[k] = {"changed": len(ids), "counts": tally.tolist()}
    return values, audit


def normalized_fields(values, last):
    import torch
    from torch.nn.functional import normalize

    # Fit each slot on present training vectors only. Missing parents stay exactly zero.
    output = {k: [] for k in values}
    for j in range(3):
        u = {k: normalize(v[:, j], dim=-1) for k, v in values.items()}
        train = u["train"]
        seen = train[train.norm(dim=-1) > 0]
        if not len(seen):
            if any(v.any() for v in u.values()):
                raise ValueError("No training support for field")
            for k, v in u.items():
                output[k].append(v)
            continue
        sd, mu = torch.std_mean(seen, dim=0, unbiased=False)
        for k, v in u.items():
            z = ((v - mu) / sd.clamp_min(1e-6)).clamp(-8, 8)
            output[k].append(z.masked_fill(v.norm(dim=-1, keepdim=True) == 0, 0.0))
    return {k: torch.stack([*vs, last[k]], dim=1) for k, vs in output.items()}


def make_head(kind, width, has_parent):
    import torch
    from torch import nn

    if kind not in ("project", "interact", "gate"):
        raise ValueError("Unknown head")

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Sequential(nn.Linear(width, 256, bias=False), nn.GELU())
            if kind == "gate":
                self.gates = nn.ModuleList(
                    [nn.Linear(512, 256) for _ in range(1 + int(has_parent))]
                )
            n = {
                "project": 3 + int(has_parent),
                "interact": 5 + 3 * int(has_parent),
                "gate": 2,
            }[kind]
            self.out = nn.Sequential(
                nn.Linear(n * 256, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 1)
            )

        def forward(self, x):
            post, parent, comment, last = self.proj(x).unbind(1)
            refs = [post, parent] if has_parent else [post]
            slots = [*refs, comment, last]
            if kind == "interact":
                for ref in refs:
                    mask = ref.abs().sum(1, keepdim=True) > 0
                    slots.extend([comment * ref, (comment - ref).abs() * mask])
            if kind == "gate":
                fused = comment
                for transform, ref in zip(self.gates, refs, strict=True):
                    weight = torch.sigmoid(transform(torch.cat([comment, ref], dim=1)))
                    fused = fused + weight * ref
                slots = [fused, last]
            return self.out(torch.cat(slots, dim=1))

    return Head()


def fit_projected(kind, x, parts, seed, has_parent):
    import torch

    torch.manual_seed(seed)
    net = make_head(kind, x["train"].shape[-1], has_parent)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.05)
    y = torch.tensor(layers.curve.labels(parts["train"]), dtype=torch.float32)
    val = torch.tensor(layers.curve.labels(parts["val"]))
    best = -1
    for epoch in range(1, 21):
        net.train()
        for ids in torch.randperm(len(y)).split(256):
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                net(x["train"][ids]).flatten(), y[ids]
            )
            loss.backward()
            opt.step()
        if epoch in (1, 2, 5, 10, 20):
            net.eval()
            with torch.no_grad():
                rank = layers.rank_score(net(x["val"]).flatten(), val)
            if rank > best:
                best = rank
                step = epoch
                state = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    with torch.no_grad():
        return {
            "rank": best,
            "epoch": step,
            "parameters": sum(p.numel() for p in net.parameters()),
        }, {k: net(x[k]).flatten() for k in ("cal", "test")}


def fit(parts, raw, fields, mode, seed, kind):
    if kind in ("project", "interact", "gate"):
        return fit_projected(kind, fields, parts, seed, mode == "both")
    if kind == "concat":
        x = {
            k: (v if mode == "both" else v[:, [0, 2, 3]]).flatten(1)
            for k, v in fields.items()
        }
    else:
        x = raw[kind]
    return layers.predict(
        x, parts, "linear" if kind.endswith("linear") else "mlp", seed
    )


def fixed_inputs(raw):
    import torch

    norm = {name: layers.standardize(x) for name, x in raw.items()}

    def join(*names):
        return {
            k: torch.cat([norm[j][k] for j in names], dim=1) for k in norm["last32"]
        }

    return {
        "raw_mean_linear": raw["mean32"],
        "raw_mean_mlp": raw["mean32"],
        "mean_linear": norm["mean32"],
        "mean_mlp": norm["mean32"],
        "raw_last_linear": raw["last32"],
        "raw_last_mlp": raw["last32"],
        "last_linear": norm["last32"],
        "last_mlp": norm["last32"],
        "global24_last": join("mean24", "last32"),
        "fusion": join(*context.pool.CONFIGS["replace_mean32"]),
    }, norm["last32"]


def main():
    import torch

    torch.set_num_threads(4)
    parser = ctx.data.arguments()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=["control", "post", "both"], required=True)
    args = parser.parse_args()
    parts = ctx.data.partition(args.data)
    views, status = ctx.augment(parts, args.data)
    schema = ctx.data.TypedOptionSchema.from_dict(
        json.loads(args.pack.read_text())["initial_schema"]
    )
    mode = args.mode
    report = {"mode": mode, "audit": {}, "runs": {}}
    if mode == "control":
        for label in ("comment", "post", "both"):
            if label == "comment":
                features = layers.read(args, parts, schema, "d3")
            elif label == "post":
                features = post_cache = context.load(args, views, schema, label, None)
            else:
                features = context.load(args, views, schema, label, post_cache)
            inputs, _ = fixed_inputs(features)
            report["runs"][label] = train(BASE, parts, inputs, None, label, status)
    else:
        p = context.load(args, views, schema, "post", None)
        raw = p if mode == "post" else context.load(args, views, schema, "both", p)
        first, report["audit"]["post"] = body_vectors(args, schema, views, "post", None)
        if mode == "both":
            first, report["audit"]["both"] = body_vectors(
                args, schema, views, "both", first
            )
        fields = normalized_fields(first, layers.standardize(raw["last32"]))
        report["runs"][mode] = train(FIELDS, parts, None, fields, mode, status)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    layers.curve.atomic_write(args.out, report)


def train(methods, parts, inputs, fields, mode, status):
    import numpy as np

    old = json.loads(
        (Path(__file__).parent / "results/sccd_context_ablation.json").read_text()
    )["results"]["replace_mean32"]
    y = np.array(layers.curve.labels(parts["test"]))
    implicit = np.array([s.metadata["expression"] == "Implicit" for s in parts["test"]])
    link = np.array(status["test"]) == "used"
    results = {}
    for kind in methods:
        results[kind] = []
        for idx, seed in enumerate(SEEDS):
            info, logits = fit(parts, inputs, fields, mode, seed, kind)
            scores = layers.prob(logits)
            arr = np.asarray(scores["test"])
            pts = []
            ops = layers.curve.operating_points(
                parts["cal"], scores["cal"], parts["test"], scores["test"]
            )
            for op, ref in zip(ops, old[mode][idx]["points"], strict=True):
                te = op["test"]
                if kind == "fusion" and (op["threshold"], te["tp"], te["fp"]) != (
                    ref["threshold"],
                    ref["tp"],
                    ref["fp"],
                ):
                    raise ValueError("Control did not reproduce")
                calls = arr > op["threshold"]
                pts.append(
                    {
                        "prior": op["prior"],
                        "threshold": op["threshold"],
                        "cal_tp": op["cal"]["tp"],
                        "cal_fp": op["cal"]["fp"],
                        "p": te["projected_precision"],
                        "r": te["recall"],
                        "qualified": te["qualified_recall"],
                        "ppv_one_more_fp": te["ppv_one_more_fp"],
                        **context.point_stats(calls, y, link, implicit),
                    }
                )
            results[kind].append(
                {
                    "seed": seed,
                    "epoch": info["epoch"],
                    "parameters": info["parameters"],
                    "rank": info["rank"],
                    "ap": context.ap_for(arr, y),
                    "points": pts,
                }
            )
        print(mode, kind, flush=True)
    return results


if __name__ == "__main__":
    main()
