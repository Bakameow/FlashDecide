"""Paired test-post bootstrap for already frozen SCCD operating points."""

import json
from pathlib import Path

if __package__:
    from . import run_sccd_budget as curve
else:
    import run_sccd_budget as curve


def bootstrap(groups, y, predictions, prior, draws):
    """Resample whole posts with fixed thresholds and preserve paired draws."""
    import numpy as np

    def counts(mask):
        return draws @ np.bincount(groups, weights=mask, minlength=draws.shape[1])

    pos, neg = counts(y), counts(~y)
    if (pos == 0).any() or (neg == 0).any():
        raise ValueError("Bootstrap draw missing a class")
    recall = counts(predictions & y) / pos
    fpr = counts(predictions & ~y) / neg
    signal = prior * recall
    calls = signal + (1 - prior) * fpr
    met = (calls > 0) & (signal >= 0.8 * calls)
    return recall, met


def interval(values):
    import numpy as np

    return np.quantile(values, [0.025, 0.975]).tolist()


def summarize(groups, y, draws, inputs):
    import numpy as np

    output = []
    for pts in zip(*(points for _, points in inputs), strict=True):
        rate = pts[0]["prior"]
        item = {"prior": rate}
        paired = []
        for method, (scores, _), point in zip(
            ("evolved", "probe"), inputs, pts, strict=True
        ):
            called = np.array(scores) > point["threshold"]
            m = point["test"]
            if point["prior"] != rate or (
                int(sum(called & y)),
                int(sum(called & ~y)),
            ) != (m["tp"], m["fp"]):
                raise ValueError("Replayed decisions disagree with the frozen report")
            r, met = bootstrap(groups, y, called, rate, draws)
            item[method] = {
                "recall_interval": interval(r),
                "fraction_met": float(met.mean()),
            }
            paired.append((r, met))
        (e, em), (p, pm) = paired
        item.update(
            raw_recall_probe_minus_evolved=interval(p - e),
            fraction_both_met=float((em & pm).mean()),
        )
        output.append(item)
    return output


def main():
    import numpy as np
    import torch
    from safetensors.torch import load_file

    torch.set_num_threads(4)
    parser = curve.data.arguments()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    model = Path(args.model_path)
    if report["checkpoint"] != model.name or report["batch"] != args.batch:
        raise ValueError("Reproduce the same cache configuration")
    head = load_file(model / "readout.safetensors")["weight"].float()
    t = json.loads((model / "decision_config.json").read_text())["temperature"]
    parts = curve.data.partition(args.data)
    base = curve.TypedOptionSchema.from_dict(
        json.loads(args.pack.read_text())["initial_schema"]
    )

    def get(schema, k):
        rows = parts[k]
        key = curve.data.key_for(schema, rows, model.name, args.batch)
        if schema is base and report["partitions"][k]["key"] != key:
            raise ValueError("Different split")
        if any(
            not (args.cache / key / f"{i}.pt").exists()
            for i in range(0, len(rows), 512)
        ):
            raise FileNotFoundError(f"Complete the feature cache for {key} first")
        return curve.data.features(
            None, schema, rows, args.cache, model.name, args.batch
        )

    x = {k: get(base, k) for k in ("train", "val", "test")}
    predictions = {base.content_fingerprint(): curve.use_features(x["test"], head, t)}
    y = np.asarray(curve.labels(parts["test"]), dtype=bool)
    posts, groups = np.unique(
        [row.metadata["post"] for row in parts["test"]], return_inverse=True
    )
    n = len(posts)
    draws = np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), size=2000)
    result = {"draws": len(draws), "posts": n, "seed": 42, "budgets": {}}
    for b in report["budgets"]:
        trace = b["evolution"]
        key = trace["schema"]
        if key not in predictions:
            schema = base.with_revision(option_descriptions=trace["descriptions"])
            if schema.content_fingerprint() != key:
                raise ValueError("Cannot reconstruct the edited schema")
            predictions[key] = curve.use_features(get(schema, "test"), head, t)
        a, v = trace["train_n"], trace["val_n"]
        w, _ = curve.train_probe(
            x["train"][:a],
            parts["train"][:a],
            x["val"][:v],
            parts["val"][:v],
            head[0] - head[1],
        )
        if w[2] != b["probe_step"]:
            raise ValueError("Probe checkpoint mismatch")
        inputs = [
            (predictions[key], b["evolved"]),
            (curve.apply_probe(w, x["test"]), b["probe"]),
        ]
        result["budgets"][str(b["budget"])] = summarize(groups, y, draws, inputs)
    curve.atomic_write(args.out, result)


if __name__ == "__main__":
    main()
