"""Run a two-backbone SCCD cascade with new Mini batches, including live calibration."""

import json
import time
from pathlib import Path

if __package__:
    from . import d3_cascade as cas
else:
    import d3_cascade as cas

exp, curve = cas.exp, cas.curve


def run(model, schema, rows):
    import torch

    out = []
    for i in range(0, len(rows), 512):
        x, _ = exp.cap.data._extract_hidden_states(model, schema, rows[i : i + 512])
        out.append(x)
    return torch.cat(out)


def score(x, b):
    z = exp.transform({"last": x}, b["settings"], ("last",))
    return exp.size.layers.prob({"x": cas.th.replay(z, b["states"])})["x"]


def restore(args, rev, method):
    import torch

    return torch.load(
        args.save / rev / "thread" / f"4000_{method}.pt",
        map_location="cpu",
        weights_only=True,
    )


def main():
    import numpy as np
    import torch

    torch.set_num_threads(4)
    parser = exp.cap.arguments()
    parser.add_argument("--mini", required=True, type=Path)
    parser.add_argument("--save", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    schema, _ = exp.size.prepare(json.loads(args.pack.read_text()))
    parts = {
        k: v
        for k, v in exp.cap.partition(args.data, args.external)["sccd"].items()
        if k in ("cal", "test")
    }
    y = {k: curve.labels(rows) for k, rows in parts.items()}
    nano = Path(args.model_path).name
    rev = args.mini.name
    if (
        rev != exp.size.MINI
        or nano != json.loads((args.save / "nano_thread.json").read_text())["revision"]
    ):
        raise ValueError("Unexpected weights")
    low = cas.features(args, schema, parts, nano)
    ref = cas.features(args, schema, parts, rev)
    base = restore(args, nano, "mlp")
    high = {method: restore(args, rev, method) for method in ("mlp", "thread", "pair")}
    light = exp.cap.data.ScheduledD3Backend(str(args.model_path), batch_size=args.batch)
    large = exp.cap.data.ScheduledD3Backend(str(args.mini), batch_size=args.batch)
    for backend in [light, large]:
        run(backend, schema, parts["cal"][: args.batch])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    out = {
        "batch": args.batch,
        "n": len(y["test"]),
        "device": torch.cuda.get_device_name(),
        "routes": [],
    }
    start = time.perf_counter()
    full = run(large, schema, parts["test"][:512])
    score(full, high["mlp"])
    torch.cuda.synchronize()
    out["full_mini_first512_s"] = time.perf_counter() - start
    out["full_parity"] = torch.equal(full, ref["test"][:512])
    print("baseline", out, flush=True)
    start = time.perf_counter()
    fresh = run(light, schema, parts["test"])
    p = {"test": score(fresh, base)}
    torch.cuda.synchronize()
    out["nano_5000_s"] = time.perf_counter() - start
    out["nano_parity"] = torch.equal(fresh, low["test"])
    print("nano", out, flush=True)
    if not out["full_parity"] or not out["nano_parity"]:
        raise ValueError("Unrouted embeddings changed")
    p["cal"] = score(low["cal"], base)
    for prior in [0.05, 0.01]:
        gate = cas.gate(p["cal"], y["cal"], prior, 0.10)
        section = {"prior": prior, "gate": gate, "rows": {}, "results": []}
        hidden = {}
        mask = {}
        for k in ["cal", "test"]:
            start = time.perf_counter()
            mask[k] = np.asarray(p[k]) > gate
            rows = [r for r, flag in zip(parts[k], mask[k], strict=True) if flag]
            hidden[k] = run(large, schema, rows)
            score(hidden[k], high["mlp"])
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            section["rows"][k] = {"n": len(rows), "seconds": elapsed}
            print("mini", prior, k, len(rows), elapsed, flush=True)
        for method, b in high.items():
            replay = {k: np.array(score(hidden[k], b)) for k in parts}
            ref_p = {k: np.asarray(score(ref[k], b)) for k in parts}
            for mix in (0.0, 0.5):
                routed = {}
                for k, v in replay.items():
                    value = np.zeros(len(p[k]))
                    value[mask[k]] = mix * np.asarray(p[k])[mask[k]] + (1 - mix) * v
                    routed[k] = value.tolist()
                old = cas.score(
                    p,
                    {k: a.tolist() for k, a in ref_p.items()},
                    y,
                    prior,
                    0.10,
                    mix,
                    None,
                )
                t = curve.select(routed["cal"], y["cal"], target=prior)
                original = (
                    np.asarray(cas.routed(p["test"], ref_p["test"], gate, mix))
                    > old["threshold"]
                )
                record = {
                    "head": method,
                    "mix": mix,
                    "max_abs_prob": float(
                        np.abs(ref_p["test"][mask["test"]] - replay["test"]).max()
                    ),
                }
                for name, threshold in (("old", old["threshold"]), ("recalibrated", t)):
                    a = curve.measure(
                        routed["test"], y["test"], threshold, target=prior
                    )
                    calls = np.asarray(routed["test"]) > threshold
                    record[name] = {
                        "threshold": threshold,
                        "changed": int(np.sum(calls != original)),
                        "tp": a["tp"],
                        "fp": a["fp"],
                        "p": a["projected_precision"],
                        "r": a["recall"],
                        "qualified": a["qualified_recall"],
                    }
                section["results"].append(record)
        out["routes"].append(section)
        out["peak_bytes"] = torch.cuda.max_memory_allocated()
        curve.atomic_write(args.out, out)
    print("complete", flush=True)


if __name__ == "__main__":
    main()
