"""Replay saved checkpoints on the calibration and test splits."""

import argparse
import json
from pathlib import Path

if __package__:
    from . import sccd_mmbert as mm
else:
    import sccd_mmbert as mm


def winner(runs):
    if [r["seed"] for r in runs] != list(mm.SEEDS):
        raise ValueError("Incomplete or unexpected seed list")
    return max(runs, key=lambda r: r["rank"])


def main():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    for name in ("data", "save", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    parts = mm.ctx.data.partition(args.data)
    views, statuses = mm.ctx.augment(parts, args.data)
    report = json.loads(args.report.read_text())
    for mode in mm.MODES:
        run = report["modes"][mode]
        best = winner(run["runs"])
        root = args.save / mode
        meta = json.loads((root / "operating_points.json").read_text())
        if (
            meta
            != {
                "mode": mode,
                "seed": run["saved_seed"],
                "epoch": best["epoch"],
                "points": best["points"],
            }
            or meta["seed"] != best["seed"]
        ):
            raise ValueError(f"Checkpoint metadata mismatch: {mode}")
        tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
        encoded, stats = mm.encode(views, mode, tok)
        model = AutoModelForSequenceClassification.from_pretrained(
            root,
            local_files_only=True,
            use_safetensors=True,
            attn_implementation="sdpa",
        ).cuda()
        if (
            stats != run["stats"]
            or model.config.classifier_pooling != "mean"
            or model.config.id2label != {0: "Non-CB", 1: "CB"}
        ):
            raise ValueError(f"Model or tokenization mismatch: {mode}")
        replay = mm.score(model, encoded, parts, statuses)
        if replay["points"] != best["points"]:
            raise ValueError(f"Operating points differ: {mode} {replay['points']}")
        print(
            mode,
            meta["seed"],
            meta["epoch"],
            "verified",
            len(replay["points"]),
            flush=True,
        )
        del model


if __name__ == "__main__":
    main()
