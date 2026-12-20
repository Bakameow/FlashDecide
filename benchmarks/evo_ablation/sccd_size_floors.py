"""Sensitivity to pre-set calibration precision floors with a fixed test target."""

import argparse
import json
from pathlib import Path

if __package__:
    from . import run_sccd_size as size
else:
    import run_sccd_size as size


def main():
    import torch

    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    for k in ("report", "data", "cache", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    schema = size.data.TypedOptionSchema.from_dict(report["base"])
    views, status = size.ctx.augment(size.data.partition(args.data), args.data)
    parts = views["post"]
    feats = {}
    for k, group in parts.items():
        revision = report["revision"]
        batch = report["perf"]["batch"]
        key = size.data.key_for(schema, group, revision, batch)
        if key != report["keys"][k] or not (args.cache / key / "0.pt").exists():
            raise ValueError("Expected the original last-token cache")
        feats[k] = size.data.features(None, schema, group, args.cache, revision, batch)
    x = size.layers.standardize(feats)
    out = {"revision": revision, "test_target": 0.8, "runs": []}
    for kind in size.HEADS:
        for r in report[kind]["runs"]:
            _, logits = size.layers.predict(x, parts, kind, r["seed"])
            scores = size.layers.prob(logits)
            if size.summarize(parts, status, scores)["points"] != r["points"]:
                raise ValueError("Failed to reproduce P80 control")
            for rate in size.data.RATES:
                for floor in (0.8, 0.85, 0.9):
                    tau = size.curve.select(
                        scores["cal"],
                        size.curve.labels(parts["cal"]),
                        floor,
                        target=rate,
                    )
                    m = size.curve.measure(
                        scores["test"],
                        size.curve.labels(parts["test"]),
                        tau,
                        0.80,
                        target=rate,
                    )
                    out["runs"].append(
                        {
                            "kind": kind,
                            "seed": r["seed"],
                            "saved": r["seed"] == report[kind]["saved_seed"],
                            "prior": rate,
                            "cal_floor": floor,
                            "threshold": tau,
                            "tp": m["tp"],
                            "fp": m["fp"],
                            "p": m["projected_precision"],
                            "r": m["recall"],
                            "qualified": m["qualified_recall"],
                        }
                    )
    size.curve.atomic_write(args.out, out)


if __name__ == "__main__":
    main()
