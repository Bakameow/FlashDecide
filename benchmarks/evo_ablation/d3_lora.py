"""Last-position LoRA on D3's final o_proj and down_proj with frozen replay."""

import json
import time
from pathlib import Path

if __package__:
    from . import d3_readouts as exp
else:
    import d3_readouts as exp

cap = exp.cap
KIND = ("linear", "down_native", "down", "center", "both", "both_mlp", "mlp")
SEEDS = (42, 43, 44)


def rms(x, weight, eps):
    import torch

    x = x.float()
    return (
        x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * (1 + weight.float())
    )


def adapter(d_in, d_out, rank):
    from torch import nn

    net = nn.Sequential(
        nn.Linear(d_in, rank, bias=False), nn.Linear(rank, d_out, bias=False)
    )
    nn.init.zeros_(net[1].weight)
    return net


def setup(mode, train, rank):
    import torch
    from torch import nn

    h = train["last"].float()
    d = h.shape[1]
    if mode not in KIND:
        raise ValueError(mode)
    modules = nn.ModuleDict()
    if mode != "down_native":
        modules["head"] = (
            nn.Sequential(
                nn.Linear(d, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 1)
            )
            if mode in ("both_mlp", "mlp")
            else nn.Linear(d, 1)
        )
    if mode not in ("linear", "mlp"):
        modules["down"] = adapter(train["down_in"].shape[1], d, rank)
    if mode.startswith("both"):
        modules["o"] = adapter(train["att_in"].shape[1], d, rank)
    std, mu = torch.std_mean(nn.functional.normalize(h, dim=1), 0, unbiased=False)
    stats = {"mu": mu, "scale": std.clamp_min(1e-6)}
    for k in ("att_in", "down_in"):
        x = train[k].float()
        mean = (
            x.mean(0)
            if mode in ("center", "both", "both_mlp")
            else torch.zeros_like(x[0])
        )
        stats[k + "_mean"] = mean
        stats[k + "_rms"] = (x - mean).square().mean().sqrt().clamp_min(1e-6)
    return modules.to(h.device), stats


def delta(net, stats, x, key):
    return net((x.float() - stats[key + "_mean"]) / stats[key + "_rms"]) * 2


def replay_ffn(block, residual):
    from torch.nn import functional as f

    z = rms(residual, block["post"], block["eps"]).bfloat16()
    down_in = f.silu(f.linear(z, block["gate"])) * f.linear(z, block["up"])
    raw = (residual + f.linear(down_in, block["down"]).float()).bfloat16().float()
    return raw, down_in


def forward(net, stats, block, values, *, anchored=True):
    from torch.nn import functional as f

    # The two low-rank paths are applied at the last position only.
    # Residual additions with the low rank correction stay in FP32.
    if "o" in net:
        residual = values["resid"].float() + delta(
            net["o"], stats, values["att_in"], "att_in"
        )
        raw, down_in = replay_ffn(block, residual)
        if anchored:
            # Cancel the frozen batch-shape drift without deleting the adapter gradient.
            base, _ = replay_ffn(block, values["resid"].float())
            raw = values["raw"].float() + (raw - base)
    else:
        raw = values["raw"].float()
        down_in = values["down_in"]
    if "down" in net:
        raw = raw + delta(net["down"], stats, down_in, "down_in")
    hidden = rms(raw, block["norm"], block["eps"]).bfloat16().float()
    if "head" not in net:
        return (hidden @ (block["w"][0] - block["w"][1])) / block["temperature"]
    v = ((f.normalize(hidden, dim=1) - stats["mu"]) / stats["scale"]).clamp(-8, 8)
    return net["head"](v).flatten()


def train(parts, cache, block, mode, rank, seed):
    import torch

    torch.manual_seed(seed)
    net, stats = setup(mode, cache["train"], rank)
    param = sum(p.numel() for p in net.parameters())
    groups = [
        {"params": m.parameters(), "lr": 0.001 if k == "head" else 0.0005}
        for k, m in net.items()
    ]
    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    device = cache["train"]["raw"].device
    y = torch.tensor(
        exp.curve.labels(parts["train"]), device=device, dtype=torch.float32
    )
    val = torch.tensor(exp.curve.labels(parts["val"]), device=device)

    @torch.no_grad()
    def predict(k):
        net.eval()
        return torch.cat(
            [
                forward(
                    net,
                    stats,
                    block,
                    {name: v[i : i + 256] for name, v in cache[k].items()},
                )
                for i in range(0, len(parts[k]), 256)
            ]
        )

    with torch.no_grad():
        # Compare zero update to an unadapted head before any optimization.
        x = {k: v[:32] for k, v in cache["train"].items()}
        net.eval()
        z = forward(net, stats, block, x)
        h = x["last"].float()
        if "head" in net:
            ref = net["head"](
                (
                    (torch.nn.functional.normalize(h, dim=1) - stats["mu"])
                    / stats["scale"]
                ).clamp(-8, 8)
            ).flatten()
        else:
            ref = (h @ (block["w"][0] - block["w"][1])) / block["temperature"]
        error = (z - ref).abs().max().item()
        original_error = (
            (forward(net, stats, block, x, anchored=False) - ref).abs().max().item()
        )
        if not torch.isfinite(z).all() or error > 1e-5:
            raise ValueError(f"Unexpected zero-adapter drift {error}")
    best = -1
    history = []
    start = time.monotonic()
    for epoch in range(1, 11):
        net.train()
        order = torch.randperm(
            len(y), generator=torch.Generator().manual_seed(seed * 100 + epoch)
        )
        for ids in order.split(128):
            opt.zero_grad(set_to_none=True)
            ids = ids.to(device)
            output = forward(
                net, stats, block, {k: v[ids] for k, v in cache["train"].items()}
            )
            loss = torch.nn.functional.binary_cross_entropy_with_logits(output, y[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
        if epoch in (1, 2, 5, 10):
            r = exp.size.layers.rank_score(predict("val"), val)
            history.append(r)
            if r > best:
                best = r
                chosen = epoch
                state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    raw = {k: predict(k).cpu() for k in ("cal", "test")}
    elapsed = time.monotonic() - start
    result = exp.scores(parts, exp.size.layers.prob(raw))
    bundle = {
        "weights": {k: v.cpu() for k, v in state.items()},
        "stats": {k: v.cpu() for k, v in stats.items()},
        "mode": mode,
        "rank": rank,
        "seed": seed,
        "points": result["points"],
    }
    return dict(
        seed=seed,
        epoch=chosen,
        parameters=param,
        validation=best,
        history=history,
        seconds=elapsed,
        max_initial_error=error,
        unanchored_error=original_error,
        **result,
    ), bundle


def main():
    import torch

    torch.set_num_threads(4)
    parser = cap.arguments()
    parser.add_argument("--save", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=KIND, default=KIND)
    args = parser.parse_args()
    schema, _ = exp.size.prepare(json.loads(args.pack.read_text()))
    parts = cap.partition(args.data, args.external)["sccd"]
    source = cap.root(args, schema, parts["train"])
    block = torch.load(source / "frozen.pt", weights_only=True, map_location="cuda")
    raw = exp.load(args, schema, parts)
    cache = {
        k: {
            name: v.cuda()
            for name, v in features.items()
            if name in ("last", "resid", "att_in", "down_in", "raw")
        }
        for k, features in raw.items()
    }
    revision = Path(args.model_path).name
    args.out.parent.mkdir(exist_ok=True, parents=True)
    report = (
        json.loads(args.out.read_text())
        if args.out.exists()
        else {"revision": revision, "budgets": {}, "replay": "paired_ffn_v1"}
    )
    if report.get("replay") != "paired_ffn_v1":
        raise ValueError("Cannot resume an earlier replay protocol")
    if report["revision"] != revision:
        raise ValueError("Checkpoint changed")
    for n in [400, 4000]:
        dest = args.save / revision / "lora" / str(n)
        dest.mkdir(parents=True, exist_ok=True)
        x = {
            k: {key: exp.clip({k: v}, n)[k] for key, v in data.items()}
            for k, data in cache.items()
        }
        d = report["budgets"].setdefault(str(n), {})
        for mode in args.modes:
            for rank in [8, 2] if mode == "both" else [8]:
                key = mode + ("_r2" if rank == 2 else "")
                if key in d:
                    continue
                records = []
                top = -1
                for seed in SEEDS:
                    rec, bundle = train(exp.clip(parts, n), x, block, mode, rank, seed)
                    records.append(rec)
                    if rec["validation"] > top:
                        top = rec["validation"]
                        torch.save(bundle, dest / (key + ".pt"))
                d[key] = records
                exp.curve.atomic_write(args.out, report)
                print(n, key, [round(r["ap"], 4) for r in records], flush=True)


if __name__ == "__main__":
    main()
