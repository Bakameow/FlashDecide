"""Replay the actual last D3 layer on a fixed test prefix, including gather and norm."""

import json
from pathlib import Path
from statistics import median

if __package__:
    from . import run_sccd_textpool as exp
else:
    import run_sccd_textpool as exp


def replay(model, schema, rows):
    import torch
    from flashdecide_accel.ops.last_layer_prune.pruner import (
        DeviceZonePlan,
        LastLayerReadoutPruner,
    )
    from flashdecide_accel.ops.last_layer_prune.zones import classify_last_layer_zones

    enc = model._d3_runtime.encoder
    layer, full = enc.stack[-1]
    if not full:
        raise ValueError("Expected full attention")
    captured = {}

    def save(module, args, kwargs):
        captured.update(h=args[0], kwargs=kwargs)

    handle = layer.register_forward_pre_hook(save, with_kwargs=True)
    try:
        ref, _ = exp.layers.data._extract_hidden_states(model, schema, rows)
    finally:
        handle.remove()
    h, kw = captured["h"], captured["kwargs"]
    mask = kw["attention_mask"].view(*h.shape[:2])
    lengths = mask.sum(1).tolist()
    cu = [0]
    for n in lengths:
        cu.append(cu[-1] + n)
    zones = classify_last_layer_zones(
        bidirectional_readout=True,
        total_tokens=cu[-1],
        cu_seqlens=cu,
        readout_flat_indices=[i - 1 for i in cu[1:]],
    )
    plan = DeviceZonePlan.from_plan(zones, bidirectional=True, device=h.device)
    ids = mask.flatten().nonzero().flatten()
    rope = tuple(
        t.expand(len(rows), -1, -1).flatten(0, 1).index_select(0, ids)
        for t in kw["position_embeddings"]
    )
    pos = kw["position_ids"].flatten().index_select(0, ids)
    norm = enc.language_model.norm
    pruner = LastLayerReadoutPruner(use_triton=True)

    def dense():
        return norm(layer(h, **kw)[:, -1])

    def sparse():
        packed = h.flatten(0, 1).index_select(0, ids)
        result = pruner(
            layer,
            packed,
            zones,
            position_ids=pos,
            position_embeddings=rope,
            device_plan=plan,
            bidirectional=True,
            norm_add_unit_offset=True,
        )
        return norm(result.index_select(0, plan.readout_idx))

    if not torch.equal(dense().float().cpu(), ref):
        raise ValueError("Dense replay mismatch")
    pred = sparse().float().cpu()
    cos = torch.nn.functional.cosine_similarity(ref, pred)
    timings = {"dense": [], "pruned": []}
    funcs = [("dense", dense), ("pruned", sparse)]
    for _, fn in funcs:
        for _ in range(4):
            fn()
    torch.cuda.synchronize()
    for block in range(10):
        for name, fn in funcs if block % 2 == 0 else funcs[::-1]:
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            for _ in range(5):
                fn()
            b.record()
            b.synchronize()
            timings[name].append(a.elapsed_time(b) / 5)
    stats = {
        "rows": len(rows),
        "width": h.shape[1],
        "tokens": cu[-1],
        "min_cosine": float(cos.min()),
        "max_abs": float((pred - ref).abs().max()),
        "mae": float((pred - ref).abs().mean()),
        "ms": {k: median(v) for k, v in timings.items()},
    }
    return ref, pred, stats


def main():
    import torch

    torch.set_num_threads(4)
    parser = exp.layers.data.arguments()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=4)
    args = parser.parse_args()
    schema = exp.layers.data.TypedOptionSchema.from_dict(
        json.loads(args.pack.read_text())["initial_schema"]
    )
    parts = exp.layers.data.partition(args.data)
    model = exp.layers.data.ScheduledD3Backend(args.model_path, batch_size=args.batch)
    n = args.batches * args.batch
    if not 0 < n <= len(parts["test"]):
        raise ValueError("Invalid replay length")
    ref, pred = [], []
    report = {"batches": [], "checks": {}}
    with torch.inference_mode():
        for i in range(0, n, args.batch):
            a, b, stats = replay(model, schema, parts["test"][i : i + args.batch])
            ref.append(a)
            pred.append(b)
            report["batches"].append(stats)
            print(stats, flush=True)
    raw = exp.layers.read(args, parts, schema, "d3")
    raw.update(exp.load_body(args, parts, schema)[0])
    if not torch.equal(raw["last32"]["test"][:n], torch.cat(ref)):
        raise ValueError("Cached dense mismatch")
    for name, value in raw.items():
        orig = value["test"][:n]
        value["test"] = torch.cat([orig, torch.cat(pred) if name == "last32" else orig])
    values = {k: exp.layers.standardize(v) for k, v in raw.items()}
    for name, keys in exp.CONFIGS.items():
        if "mean32" in keys:
            continue
        x = {k: torch.cat([values[j][k] for j in keys], 1) for k in parts}
        _, logits = exp.layers.predict(x, parts, "mlp", 42)
        scores = exp.layers.prob(logits)
        a, b = scores["test"][:n], scores["test"][n:]
        ops = exp.layers.curve.operating_points(
            parts["cal"], scores["cal"], parts["test"][:n], a
        )
        report["checks"][name] = {
            "max_error": max(abs(l - r) for l, r in zip(a, b)),
            "points": [
                {
                    "prior": p["prior"],
                    "calls": sum(l > p["threshold"] for l in a),
                    "flips": sum(
                        (l > p["threshold"]) != (r > p["threshold"])
                        for l, r in zip(a, b)
                    ),
                }
                for p in ops
            ],
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    exp.layers.curve.atomic_write(args.out, report)


if __name__ == "__main__":
    main()
