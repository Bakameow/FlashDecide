"""Single-pass SCCD model-size ablation with validation-selected reusable heads."""

import json
import time
from pathlib import Path
from statistics import median

if __package__:
    from . import run_sccd_fields as fields
else:
    import run_sccd_fields as fields

ctx = fields.ctx
data = ctx.data
layers = fields.layers
curve = layers.curve
MINI = "bd0090dd758d32ba59ef5c749910a8e87fc4391f"
HEADS = ("linear", "mlp")


def prepare(pack):
    base = data.TypedOptionSchema.from_dict(pack["initial_schema"])
    # Map each SCCD option to its corresponding shared risk / safe option.
    source = json.loads((ctx.FIELDS.parent / "sccd_cn.json").read_text())
    keys = source["initial_schema"]["option_keys"]
    if [base.option_weights[k] for k in base.option_keys] != [
        1,
        0,
    ] or base.effective_temperature != 1:
        raise ValueError("Expected binary positive-first prompt")
    return base, {
        "clauses": {
            target: source["clauses"][key]
            for key, target in zip(keys, base.option_keys, strict=True)
        }
    }


def summarize(parts, status, scores):
    import numpy as np

    y = np.array(curve.labels(parts["test"]))
    link = np.array(status["test"]) == "used"
    implicit = np.array([s.metadata["expression"] == "Implicit" for s in parts["test"]])
    arr = np.array(scores["test"])
    points = []
    for op in curve.operating_points(
        parts["cal"], scores["cal"], parts["test"], scores["test"]
    ):
        te = op["test"]
        points.append(
            dict(
                prior=op["prior"],
                threshold=op["threshold"],
                cal_tp=op["cal"]["tp"],
                cal_fp=op["cal"]["fp"],
                p=te["projected_precision"],
                r=te["recall"],
                qualified=te["qualified_recall"],
                ppv_one_more_fp=te["ppv_one_more_fp"],
                **fields.context.point_stats(arr > op["threshold"], y, link, implicit),
            )
        )
    return {"ap": fields.context.ap_for(arr, y), "points": points}


def score_head(path, hidden):
    import torch

    bundle = torch.load(path, weights_only=True, map_location="cpu")
    h = torch.nn.functional.normalize(hidden, dim=1)
    x = ((h - bundle["mu"]) / bundle["scale"]).clamp(-8, 8)
    w = bundle["weights"]
    linear = torch.nn.functional.linear
    if bundle["kind"] == "linear":
        out = linear(x, w["weight"], w["bias"])
    elif bundle["kind"] == "mlp":
        y = torch.nn.functional.gelu(linear(x, w["0.weight"], w["0.bias"]))
        out = linear(y, w["3.weight"], w["3.bias"])
    else:
        raise ValueError("Unknown head")
    return layers.prob({"pred": out.flatten()})["pred"]


def train(x, parts, status, save):
    import torch

    std, mu = torch.std_mean(
        torch.nn.functional.normalize(x["train"], dim=1), dim=0, unbiased=False
    )
    inputs = layers.standardize(x)
    results = {}
    for kind in HEADS:
        runs = []
        models = []
        start = time.monotonic()
        for seed in fields.SEEDS:
            info, logits = layers.predict(
                inputs, parts, kind, seed, on_fit=models.append
            )
            runs.append(
                dict(seed=seed, **info, **summarize(parts, status, layers.prob(logits)))
            )
        elapsed = time.monotonic() - start
        idx = max(range(len(runs)), key=lambda i: runs[i]["rank"])
        winner = runs[idx]
        path = save / (kind + ".pt")
        torch.save(
            {
                "kind": kind,
                "weights": models[idx].state_dict(),
                "mu": mu,
                "scale": std.clamp_min(1e-6),
                "points": winner["points"],
                "seed": winner["seed"],
            },
            path,
        )
        replay = summarize(
            parts, status, {k: score_head(path, x[k]) for k in ("cal", "test")}
        )
        if replay["points"] != winner["points"]:
            raise ValueError("Reloaded readout mismatch")
        results[kind] = {"runs": runs, "seconds": elapsed, "saved_seed": winner["seed"]}
        print(kind, winner["seed"], "verified", elapsed, flush=True)
    return results


def measure(model, base, rows, batch):
    import numpy as np
    import torch

    data._extract_hidden_states(model, base, rows[:batch])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    timings = []
    hidden = []
    for i in range(0, 16 * batch, batch):
        x, t = data._extract_hidden_states(model, base, rows[i : i + batch])
        timings.append(t)
        hidden.append(x)
    return torch.cat(hidden), {
        "batch": batch,
        "batches": len(timings),
        "rows_s": len(hidden) * batch / sum(timings),
        "p50_ms": 1000 * median(timings),
        "p95_ms": 1000 * float(np.quantile(timings, 0.95)),
        "peak_bytes": torch.cuda.max_memory_allocated(),
    }


def main():
    import torch

    torch.set_num_threads(4)
    parser = data.arguments()
    parser.set_defaults(pack=ctx.FIELDS.parent / "shared_moderation_cn.json")
    parser.add_argument("--save", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    path = Path(args.model_path)
    revision = path.name
    cfg = json.loads((path / "config.json").read_text())["text_config"]
    width = cfg["hidden_size"]
    save = args.save / revision
    save.mkdir(parents=True, exist_ok=True)
    base, pack = prepare(json.loads(args.pack.read_text()))
    views, status = ctx.augment(data.partition(args.data), args.data)
    parts = views["post"]
    model = data.ScheduledD3Backend(args.model_path, batch_size=args.batch)
    rt = model._d3_runtime
    if rt.readout.shape[1] != width:
        raise ValueError("Readout width mismatch")
    w = rt.readout.float().cpu()

    def native(h):
        return curve.use_features(h, w, rt.temperature)

    bench, perf = measure(model, base, parts["train"], args.batch)
    print("performance", perf, flush=True)

    def get(schema, k):
        v = data.features(model, schema, parts[k], args.cache, revision, args.batch)
        if v.shape != (len(parts[k]), width):
            raise ValueError("Wrong cached feature dimension")
        return v

    control = (
        revision == MINI
        and args.batch == 32
        and args.pack.name == "shared_moderation_cn.json"
    )
    if control and all(
        (ctx.location(args, base, rows) / "0.pt").exists() for rows in parts.values()
    ):
        # Reuse the original 32-layer control features only at their exact revision.
        x = fields.context.load(args, views, base, "post", None)["last32"]
    else:
        x = {k: get(base, k) for k in parts}
    if not torch.equal(bench, x["train"][: len(bench)]):
        raise ValueError("Cached features differ from online extraction")
    rows = parts["train"][: args.batch]
    reference = model.evaluate_schema(base, rows).per_sample
    delta = max(
        abs(reference[s.sample_id].target_prob - p)
        for s, p in zip(rows, native(bench[: len(rows)]), strict=True)
    )
    if delta > 1e-5:
        raise ValueError(f"Readout drift: {delta}")
    scores = {k: native(v) for k, v in x.items()}
    report = {
        "revision": revision,
        "model": cfg["model_type"],
        "depth": cfg["num_hidden_layers"],
        "width": width,
        "readout_error": delta,
        "perf": perf,
        "base": base.to_dict(),
        "keys": {
            k: data.key_for(base, v, revision, args.batch) for k, v in parts.items()
        },
    }
    report["native"] = summarize(parts, status, scores)
    report.update(train(x, parts, status, save))
    if control:
        archived = json.loads(
            (Path(__file__).parent / "results/sccd_fields_control.json").read_text()
        )["runs"]["post"]
        for kind in HEADS:
            for a, b in zip(
                archived["last_" + kind], report[kind]["runs"], strict=True
            ):
                if a["points"] != b["points"]:
                    raise ValueError("Mini baseline did not reproduce")
    curve.atomic_write(args.out, report)
    print("starting search", flush=True)
    start = time.monotonic()
    lookup = {
        s.sample_id: p
        for k in ("train", "val")
        for s, p in zip(parts[k], scores[k], strict=True)
    }
    memo = curve.Memo(model, base, lookup)
    schema, trace = curve.evolve(5000, parts, base, pack, memo)
    trace["seconds"] = time.monotonic() - start
    report.update(search=trace, selected_schema=schema.to_dict())
    curve.atomic_write(args.out, report)
    print("search", trace["outcomes"], trace["seconds"], flush=True)
    if schema.content_fingerprint() == base.content_fingerprint():
        report["evolved"] = report["native"]
    else:
        report["evolved"] = summarize(
            parts, status, {k: native(get(schema, k)) for k in ("cal", "test")}
        )
    curve.atomic_write(args.out, report)
    curve.atomic_write(save / "report.json", report)
    print("completed", revision, flush=True)


if __name__ == "__main__":
    main()
