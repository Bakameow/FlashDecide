"""Reload selected LoRA bundles, replay predictions and verify cached decision results."""

import json
from pathlib import Path

if __package__:
    from . import d3_lora as low
else:
    import d3_lora as low

exp = low.exp
cap = low.cap


def main():
    import torch

    torch.set_num_threads(4)
    p = cap.arguments()
    p.add_argument("--save", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    schema, _ = exp.size.prepare(json.loads(args.pack.read_text()))
    parts = cap.partition(args.data, args.external)["sccd"]
    root = cap.root(args, schema, parts["train"])
    block = torch.load(root / "frozen.pt", weights_only=True, map_location="cuda")
    raw = exp.load(args, schema, parts)
    # Reuse stored normalization statistics. The constructor only needs matching widths.
    sample = {k: v[:32].cuda() for k, v in raw["train"].items()}
    values = {
        k: {
            name: v.cuda()
            for name, v in raw[k].items()
            if name in ("raw", "resid", "att_in", "down_in")
        }
        for k in ("cal", "test")
    }
    report = json.loads(args.report.read_text())
    rev = Path(args.model_path).name
    if rev != report["revision"] or report.get("replay") != "paired_ffn_v1":
        raise ValueError("Wrong revision")
    count = 0
    for n in ("400", "4000"):
        records = report["budgets"][n]
        if set(records) != set(low.KIND) | {"both_r2"}:
            raise ValueError("Incomplete experiment")
        for key, runs in records.items():
            chosen = max(runs, key=lambda r: r["validation"])
            b = torch.load(
                args.save / rev / "lora" / n / (key + ".pt"),
                map_location="cuda",
                weights_only=True,
            )
            if b["seed"] != chosen["seed"]:
                raise ValueError("Wrong adapter")
            net, _ = low.setup(b["mode"], sample, b["rank"])
            net.load_state_dict(b["weights"])
            net.eval()
            with torch.inference_mode():
                out = {
                    k: torch.cat(
                        [
                            low.forward(
                                net,
                                b["stats"],
                                block,
                                {name: t[i : i + 256] for name, t in values[k].items()},
                            )
                            for i in range(0, len(parts[k]), 256)
                        ]
                    ).cpu()
                    for k in ("cal", "test")
                }
            replay = exp.scores(parts, exp.size.layers.prob(out))
            if replay["points"] != chosen["points"] or b["points"] != chosen["points"]:
                raise ValueError(f"Replay failed {n} {key}")
            count += len(replay["points"])
    print(rev, "reproduced", count)


if __name__ == "__main__":
    main()
