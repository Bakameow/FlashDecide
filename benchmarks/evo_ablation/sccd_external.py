"""Frozen, text-only comparison encoders for SCCD."""

import json
from pathlib import Path

if __package__:
    from . import sccd_budget as data
else:
    import sccd_budget as data


def texts(rows):
    result = []
    for row in rows:
        _, sep, comment = row.text.partition("：")
        if not sep or not comment:
            raise ValueError("Unexpected comment input")
        result.append(comment)
    return result


def external_root(args, rows, model):
    schema = data.TypedOptionSchema.from_dict(
        json.loads(args.pack.read_text())["initial_schema"]
    )
    return (
        args.cache
        / data.key_for(schema, rows, Path(args.model_path).name, args.batch)
        / ("raw_v1_" + model.name)
    )


def main():
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(4)
    parser = data.arguments()
    parser.add_argument("--external", type=Path, required=True)
    parser.add_argument("--kind", choices=("bge", "qwen"), required=True)
    args = parser.parse_args()
    parts = data.partition(args.data)
    qwen = args.kind == "qwen"
    tokenizer = AutoTokenizer.from_pretrained(args.external, local_files_only=True)
    tokenizer.padding_side = "left" if qwen else "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModel.from_pretrained(
        args.external,
        local_files_only=True,
        dtype=torch.bfloat16 if qwen else torch.float32,
    )
    model = (model.language_model if qwen else model).eval().to("cuda")
    with torch.inference_mode():
        for k, rows in parts.items():
            root = external_root(args, rows, args.external)
            root.mkdir(parents=True, exist_ok=True)
            for i in range(0, len(rows), 512):
                path = root / f"{i}.pt"
                if path.exists():
                    continue
                feats = {}
                chunk = rows[i : i + 512]
                for j in range(0, len(chunk), args.batch):
                    inputs = tokenizer(
                        texts(chunk[j : j + args.batch]),
                        padding=True,
                        truncation=True,
                        max_length=512,
                        return_tensors="pt",
                    ).to("cuda")
                    kwargs = {"use_cache": False} if qwen else {}
                    h = model(
                        input_ids=inputs.input_ids,
                        attention_mask=inputs.attention_mask,
                        **kwargs,
                    ).last_hidden_state.float()
                    if qwen:
                        mask = inputs.attention_mask.unsqueeze(-1)
                        out = {
                            "qwen_last": h[:, -1],
                            "qwen_mean": (h * mask).sum(1) / mask.sum(1),
                        }
                    else:
                        out = {"bge_cls": h[:, 0]}
                    for key, val in out.items():
                        feats.setdefault(key, []).append(val.cpu())
                values = {key: torch.cat(arr) for key, arr in feats.items()}
                if not all(
                    torch.isfinite(v).all() and len(v) == len(chunk)
                    for v in values.values()
                ):
                    raise ValueError("Invalid external vectors")
                torch.save(values, path.with_suffix(".tmp"))
                path.with_suffix(".tmp").replace(path)
                print(k, i + len(chunk), len(rows), flush=True)


if __name__ == "__main__":
    main()
