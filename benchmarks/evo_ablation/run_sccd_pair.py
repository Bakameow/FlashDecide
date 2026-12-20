"""Exploratory paired SCCD baseline. Fixed equal weight for two input views."""
import argparse
import json
from pathlib import Path

if __package__:
    from .sparse_precision import scenarios
    from .run_sccd import evaluate, split_fingerprint, load_sccd, infer, TypedOptionSchema, ScheduledD3Backend
else:
    from sparse_precision import scenarios
    from run_sccd import evaluate, split_fingerprint, load_sccd, infer, TypedOptionSchema, ScheduledD3Backend


def pair_report(splits, views, floor):
    names = ("pool", "val", "test")
    for name in names:
        ids = [[s.sample_id for s in getattr(split, name)] for split in splits]
        if ids[0] != ids[1] or any(len(view[name]) != len(ids[0]) for view in views):
            raise ValueError("Views must have identical row IDs and order")
    scores = {k: [(x+y)/2 for x, y in zip(views[0][k], views[1][k])] for k in names}
    report = evaluate(splits[0], scores, floor)
    for row in report.values():
        tau = row["threshold"]
        # With q in [0,1] the mean is bounded by p/2 and (1+p)/2.
        row["test_second_pass_needed"] = sum(p/2 <= tau < (1+p)/2 for p in views[0]["test"])
    return {"method": "fixed_mean", "split": list(map(split_fingerprint, splits)),
            "precision_floor": floor, "results": report, "initial_sparse": scenarios(splits[0], scores, floor)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--json-out", required=True, type=Path)
    args = parser.parse_args()
    schema = TypedOptionSchema.from_dict(json.loads(Path("domain_packs/sccd_cn.json").read_text())["initial_schema"])
    splits = [load_sccd(args.data, context=flag)[0] for flag in (False, True)]
    views = []
    for split in splits:
        model = ScheduledD3Backend(args.model_path, batch_size=16)
        views.append({name: infer(model, schema, getattr(split, name)) for name in ("pool","val","test")})
        del model
    report = pair_report(splits, views, .8)
    args.json_out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
