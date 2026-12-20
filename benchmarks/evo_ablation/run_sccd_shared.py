"""Compare a single moderation prompt with the SCCD-specific probe control."""

import json
from dataclasses import replace
from pathlib import Path

if __package__:
    from . import run_sccd_budget as curve
    from .sccd_budget_stability import bootstrap, interval
else:
    import run_sccd_budget as curve
    from sccd_budget_stability import bootstrap, interval


def subtype(rows, kind):
    if kind not in ("Explicit", "Implicit"):
        raise ValueError("Unknown expression subtype")
    return tuple(
        replace(
            r,
            is_positive=bool(r.is_positive and r.metadata["expression"] == kind),
            label=kind
            if r.is_positive and r.metadata["expression"] == kind
            else "Other",
        )
        for r in rows
    )


def fused_scores(weights, x):
    import torch

    w = torch.cat([row[0] for row in weights])
    b = torch.cat([row[1] for row in weights])
    return torch.sigmoid((x @ w.T + b).double()).T.tolist()


def paired(rows, left, right, draws, groups):
    import numpy as np

    y = np.array(curve.labels(rows), dtype=bool)
    result = []
    for a, b in zip(left[1], right[1], strict=True):
        if a["prior"] != b["prior"]:
            raise ValueError("Prior mismatch")
        entry = {"prior": a["prior"]}
        pair = []
        for name, scores, pt in (("specific", left[0], a), ("shared", right[0], b)):
            calls = np.asarray(scores) > pt["threshold"]
            recall, met = bootstrap(groups, y, calls, pt["prior"], draws)
            entry[name] = {
                "fraction_met": float(met.mean()),
                "recall_interval": interval(recall),
            }
            pair.append((recall, met, calls))
        (r1, m1, c1), (r2, m2, c2) = pair
        entry.update(
            raw_recall_shared_minus_specific=interval(r2 - r1),
            both_met=float((m1 & m2).mean()),
            common_tp=int((c1 & c2 & y).sum()),
            common_fp=int((c1 & c2 & ~y).sum()),
        )
        result.append(entry)
    return result


def load_schema(path):
    return curve.TypedOptionSchema.from_dict(
        json.loads(path.read_text())["initial_schema"]
    )


def fit(x, parts, n, init):
    a, v = n * 4 // 5, n // 5
    return curve.train_probe(
        x["train"][:a], parts["train"][:a], x["val"][:v], parts["val"][:v], init
    )


def evaluate(parts, scores):
    return curve.operating_points(
        parts["cal"], scores["cal"], parts["test"], scores["test"]
    )


def multihead(parts, x, weights, init):
    tasks = {"CB": parts}
    heads = [weights]
    for kind in ("Explicit", "Implicit"):
        tasks[kind] = {k: subtype(rows, kind) for k, rows in parts.items()}
        heads.append(fit(x, tasks[kind], 5000, init)[0])
    scores = {k: fused_scores(heads, x[k]) for k in ("cal", "test")}
    report = {}
    for i, (task, rows) in enumerate(tasks.items()):
        points = evaluate(rows, {k: v[i] for k, v in scores.items()})
        single = curve.apply_probe(heads[i], x["test"])
        report[task] = {
            "step": heads[i][2],
            "points": points,
            "positive": {k: sum(curve.labels(v)) for k, v in rows.items()},
            "max_probability_error": max(
                abs(a - b) for a, b in zip(single, scores["test"][i])
            ),
            "decision_disagreements": [
                sum(
                    (a > pt["threshold"]) != (b > pt["threshold"])
                    for a, b in zip(single, scores["test"][i])
                )
                for pt in points
            ],
        }
    return report


def main():
    import numpy as np
    import torch
    from safetensors.torch import load_file

    torch.set_num_threads(4)
    parser = curve.data.arguments()
    parser.add_argument(
        "--shared", type=Path, default=Path("domain_packs/shared_moderation_cn.json")
    )
    parser.add_argument(
        "--control",
        type=Path,
        default=Path("benchmarks/evo_ablation/results/sccd_budget.json"),
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    base, shared = load_schema(args.pack), load_schema(args.shared)
    previous = json.loads(args.control.read_text())
    parts = curve.data.partition(args.data)
    model = Path(args.model_path)
    head = load_file(model / "readout.safetensors")["weight"].float()
    init = head[0] - head[1]
    temp = json.loads((model / "decision_config.json").read_text())["temperature"]
    if previous["checkpoint"] != model.name or previous["batch"] != args.batch:
        raise ValueError("Use the pinned control checkpoint and batch size")
    posts, groups = np.unique(
        [s.metadata["post"] for s in parts["test"]], return_inverse=True
    )
    count = len(posts)
    draws = np.random.default_rng(42).multinomial(
        count, np.full(count, 1 / count), size=2000
    )
    report = {
        "seed": 42,
        "draws": len(draws),
        "checkpoint": model.name,
        "batch": args.batch,
        "partitions": previous["partitions"],
        "shared_schema": shared.to_dict(),
        "shared_keys": {},
        "budgets": [],
    }
    controls = {}
    for name, schema in (("specific", base), ("shared", shared)):
        x = {}
        for k, rows in parts.items():
            key = curve.data.key_for(schema, rows, model.name, args.batch)
            if name == "specific" and previous["partitions"][k]["key"] != key:
                raise ValueError("Control split or schema changed")
            if name == "shared":
                report["shared_keys"][k] = key
            if any(
                not (args.cache / key / f"{i}.pt").is_file()
                for i in range(0, len(rows), 512)
            ):
                raise FileNotFoundError(f"Precompute {name} {k} features before replay")
            x[k] = curve.data.features(
                None, schema, rows, args.cache, model.name, args.batch
            )
        fitted = {n: fit(x, parts, n, init) for n in curve.data.BUDGETS}
        for idx, n in enumerate((0, *curve.data.BUDGETS)):
            w, path = fitted[n] if n else (None, [])
            scores = {
                k: curve.apply_probe(w, x[k])
                if n
                else curve.use_features(x[k], head, temp)
                for k in ("cal", "test")
            }
            pts = evaluate(parts, scores)
            run = {"points": pts, "step": w[2] if n else 0, "validation_rank": path}
            if name == "specific":
                ref = previous["budgets"][idx - 1] if n else None
                if pts != (ref["probe"] if n else previous["baseline"]) or (
                    n and (ref["budget"] != n or ref["probe_step"] != w[2])
                ):
                    raise ValueError("Control metrics failed to reproduce")
                controls[n] = (run, scores["test"])
            else:
                control, left = controls[n]
                comparison = paired(
                    parts["test"],
                    (left, control["points"]),
                    (scores["test"], pts),
                    draws,
                    groups,
                )
                report["budgets"].append(
                    {
                        "budget": n,
                        "specific": control,
                        "shared": run,
                        "paired": comparison,
                    }
                )
    report["multihead"] = multihead(parts, x, fitted[5000][0], init)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    curve.atomic_write(args.out, report)


if __name__ == "__main__":
    main()
