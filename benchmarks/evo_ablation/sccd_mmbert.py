"""Full-parameter mmBERT training with masked final-layer mean pooling."""

import argparse
import json
import math
import time
from pathlib import Path

if __package__:
    from . import run_sccd_context as context
else:
    import run_sccd_context as context

ctx = context.ctx
layers = context.layers
MODES = ("both", "post", "comment")
SEEDS = (42, 43, 44, 45, 46)
REV = "c5955035435e2bf121cde7f3c8863ef52ff35d82"


def fields(views, mode, k, i, labels):
    text = views["comment"][k][i].text
    comment = text.partition("：")[2]
    if not comment:
        raise ValueError("Expected comment")
    values = []
    for tag in ("post", "parent"):
        if mode == "comment" or (mode == "post" and tag == "parent"):
            continue
        full = views[tag][k][i].text
        if full == text:
            continue
        if not full.endswith("\n" + text) or not full.startswith(labels[tag]):
            raise ValueError("Unexpected context layout")
        values.append(full[len(labels[tag]) : -len(text) - 1])
    return [*values, comment]


def pack(ids, cls, sep, limit=512):
    # Retain the target first, then direct parent, then original post.
    if not ids or not ids[-1] or limit < 3:
        raise ValueError("Missing target or insufficient token budget")
    remain = limit - 1
    chunks = []
    for seq in reversed(ids):
        if remain < 2:
            break
        chunk = seq[: remain - 1] + [sep]
        remain -= len(chunk)
        chunks.append(chunk)
    return [cls] + [t for seq in reversed(chunks) for t in seq]


def encode(views, mode, tokenizer):
    labels = json.loads(ctx.FIELDS.read_text())
    batches = {}
    stats = {}
    for k, rows in views[mode].items():
        strings = [fields(views, mode, k, i, labels) for i in range(len(rows))]
        flat = tokenizer(
            [t for group in strings for t in group],
            add_special_tokens=False,
            return_attention_mask=False,
        ).input_ids
        flat = iter(flat)
        encoded = []
        clipped = 0
        for group in strings:
            ids = [list(next(flat)) for _ in group]
            clipped += sum(map(len, ids)) + 1 + len(ids) > 512
            encoded.append(pack(ids, tokenizer.cls_token_id, tokenizer.sep_token_id))
        batches[k] = encoded
        stats[k] = {
            "n": len(encoded),
            "clipped": clipped,
            "max": max(map(len, encoded)),
            "tokens": sum(map(len, encoded)),
        }
    return batches, stats


def batches(data, shuffle_seed=None):
    import torch

    # Group similar lengths while preserving the order of scores by index.
    ids = sorted(range(len(data)), key=lambda j: len(data[j]))
    if shuffle_seed is not None:
        gen = torch.Generator().manual_seed(shuffle_seed)
        ids = [
            j
            for start in range(0, len(ids), 512)
            for j in [
                ids[start + i]
                for i in torch.randperm(
                    min(512, len(ids) - start), generator=gen
                ).tolist()
            ]
        ]
    groups = [ids[i : i + 32] for i in range(0, len(ids), 32)]
    if shuffle_seed is not None:
        groups = [
            groups[i] for i in torch.randperm(len(groups), generator=gen).tolist()
        ]
    for idx in groups:
        width = math.ceil(max(len(data[i]) for i in idx) / 8) * 8
        x = torch.tensor(
            [data[i] + [0] * (width - len(data[i])) for i in idx], device="cuda"
        )
        mask = (
            torch.arange(width, device="cuda")[None, :]
            < torch.tensor([len(data[i]) for i in idx], device="cuda")[:, None]
        )
        yield idx, x, mask.long()


def predict(model, data):
    import torch

    model.eval()
    logits = torch.empty(len(data), device="cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for idx, x, mask in batches(data):
            out = model(input_ids=x, attention_mask=mask).logits.float()
            logits[idx] = out[:, 1] - out[:, 0]
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite evaluation")
    return logits.cpu()


def train(path, encoded, parts, seed):
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        get_linear_schedule_with_warmup,
    )

    torch.manual_seed(seed)
    model, info = AutoModelForSequenceClassification.from_pretrained(
        path,
        num_labels=2,
        id2label={0: "Non-CB", 1: "CB"},
        label2id={"Non-CB": 0, "CB": 1},
        classifier_pooling="mean",
        output_loading_info=True,
        local_files_only=True,
        weights_only=True,
        attn_implementation="sdpa",
    )
    if (
        set(info["missing_keys"]) - {"classifier.weight", "classifier.bias"}
        or info["mismatched_keys"]
        or info["error_msgs"]
    ):
        raise ValueError("Incomplete backbone")
    model.cuda().requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01, fused=True)
    steps = math.ceil(len(parts["train"]) / 32) * 3
    schedule = get_linear_schedule_with_warmup(opt, round(0.10 * steps), steps)
    labels = torch.tensor(
        layers.curve.labels(parts["train"]), device="cuda", dtype=torch.long
    )
    val = torch.tensor(layers.curve.labels(parts["val"]))
    history = []
    best = -1
    for epoch in range(1, 4):
        model.train()
        total = torch.zeros((), device="cuda")
        for idx, x, mask in batches(encoded["train"], seed * 10 + epoch):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=x, attention_mask=mask).logits.float()
                loss = torch.nn.functional.cross_entropy(logits, labels[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            schedule.step()
            total += loss.detach() * len(idx)
        score = layers.rank_score(predict(model, encoded["val"]), val)
        loss_value = float(total) / len(labels)
        if not math.isfinite(loss_value):
            raise ValueError("Nonfinite training")
        history.append({"epoch": epoch, "loss": loss_value, "rank": score})
        print("epoch", seed, history[-1], flush=True)
        if score > best:
            best = score
            chosen = epoch
            state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return model, {
        "seed": seed,
        "rank": best,
        "epoch": chosen,
        "history": history,
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }


def score(model, encoded, parts, statuses):
    import numpy as np
    import torch

    scores = {
        k: torch.sigmoid(predict(model, encoded[k]).double()).tolist()
        for k in ("cal", "test")
    }
    test = parts["test"]
    report = layers.metrics.evaluate(parts, scores)
    ops = layers.curve.operating_points(
        parts["cal"], scores["cal"], test, scores["test"]
    )
    y = np.array(layers.curve.labels(test))
    linked = np.array(statuses["test"]) == "used"
    implicit = np.array([s.metadata["expression"] == "Implicit" for s in test])
    arr = np.array(scores["test"])
    report["points"] = []
    for op in ops:
        te = op["test"]
        report["points"].append(
            {
                "prior": op["prior"],
                "threshold": op["threshold"],
                "cal_tp": op["cal"]["tp"],
                "cal_fp": op["cal"]["fp"],
                "p": te["projected_precision"],
                "r": te["recall"],
                "qualified": te["qualified_recall"],
                "one_more_fp": te["ppv_one_more_fp"],
                **context.point_stats(arr > op["threshold"], y, linked, implicit),
            }
        )
    return report


def main():
    import torch
    import transformers

    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--save", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tok = transformers.AutoTokenizer.from_pretrained(
        args.model_path, local_files_only=True
    )
    if (tok.pad_token_id, tok.cls_token_id, tok.sep_token_id) != (0, 2, 1):
        raise ValueError("Unexpected tokenizer")
    parts = ctx.data.partition(args.data)
    views, statuses = ctx.augment(parts, args.data)
    report = {
        "revision": args.model_path.name,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "modes": {},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.save.mkdir(parents=True, exist_ok=True)
    tokenized = {}
    for mode in MODES:
        tokenized[mode], stats = encode(views, mode, tok)
        report["modes"][mode] = {"stats": stats, "runs": []}
    if args.out.exists():
        previous = json.loads(args.out.read_text())
        if previous["revision"] != report["revision"] or any(
            previous["modes"][m]["stats"] != report["modes"][m]["stats"] for m in MODES
        ):
            raise ValueError("Incompatible resume")
        report = previous
    for seed in SEEDS:
        for mode in MODES:
            run = report["modes"][mode]
            if any(r["seed"] == seed for r in run["runs"]):
                continue
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            print("start", mode, seed, flush=True)
            model, info = train(args.model_path, tokenized[mode], parts, seed)
            save = info["rank"] > max((r["rank"] for r in run["runs"]), default=-1)
            info.update(score(model, tokenized[mode], parts, statuses))
            if save:
                root = args.save / mode
                model.save_pretrained(root, safe_serialization=True)
                tok.save_pretrained(root)
                layers.curve.atomic_write(
                    root / "operating_points.json",
                    {
                        "mode": mode,
                        "seed": seed,
                        "epoch": info["epoch"],
                        "points": info["points"],
                    },
                )
                run["saved_seed"] = seed
            info.update(
                seconds=time.monotonic() - start,
                peak_bytes=torch.cuda.max_memory_allocated(),
            )
            run["runs"].append(info)
            layers.curve.atomic_write(args.out, report)
            print("done", mode, seed, info["epoch"], info["seconds"], flush=True)
            del model


if __name__ == "__main__":
    main()
