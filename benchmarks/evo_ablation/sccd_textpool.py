"""Cache body-only means from identical complete SCCD prompts."""

import json
from pathlib import Path

if __package__:
    from . import sccd_external as ext
    from .sccd_layers import pooled
else:
    import sccd_external as ext
    from sccd_layers import pooled

data = ext.data


def overlap(offsets, start, end):
    if end <= start:
        raise ValueError("Empty body")
    mask = [a < b and a < end and b > start for a, b in offsets]
    if not any(mask):
        raise ValueError("No body tokens")
    mixed = sum(keep and (a < start or b > end) for keep, (a, b) in zip(mask, offsets))
    return mask, mixed


def encode(backend, schema, rows):
    texts = ext.texts(rows)
    ids, masks, counts = [], [], []
    tok = backend.tokenizer
    for r, body in zip(rows, texts):
        full = backend.renderer.render(r.text, schema).full_text
        system, user = full.split("\n\n", 1)
        prompt = tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        start = prompt.index(user) + user.index(r.text) + len(r.text) - len(body)
        if prompt[start : start + len(body)] != body:
            raise ValueError("Body span mismatch")
        encoded = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
        if list(encoded.input_ids) != backend._encode_prompt(full):
            raise ValueError("Prompt IDs changed")
        mask, mixed = overlap(encoded.offset_mapping, start, start + len(body))
        ids.append(encoded.input_ids)
        masks.append(mask)
        counts.append([len(mask), sum(mask), mixed])
    return ids, masks, counts


def capture(backend, schema, rows):
    import torch

    rt = backend._d3_runtime
    enc = rt.encoder
    ids, masks, counts = encode(backend, schema, rows)
    values = {"text16": [], "text24": [], "check": []}

    class Captured(Exception):
        pass

    def attach(depth):
        def record(module, args, kwargs, out):
            values[f"text{depth}"].append(pooled(out, body).cpu())
            if depth == 24:
                values["check"].append(pooled(out, kwargs["attention_mask"]).cpu())
                raise Captured

        return enc.stack[depth - 1][0].register_forward_hook(record, with_kwargs=True)

    handles = []
    try:
        handles.append(attach(16))
        handles.append(attach(24))
        with torch.inference_mode():
            for i in range(0, len(rows), backend.batch_size):
                batch = ids[i : i + backend.batch_size]
                width = max(map(len, batch))
                tokens = torch.tensor(
                    [[rt.pad_id] * (width - len(r)) + list(r) for r in batch],
                    device=rt.device,
                )
                mask = torch.tensor(
                    [[0] * (width - len(r)) + [1] * len(r) for r in batch],
                    device=rt.device,
                )
                body = torch.tensor(
                    [[False] * (width - len(r)) + r for r in masks[i : i + len(batch)]],
                    device=rt.device,
                )
                try:
                    enc(rt.backbone.get_input_embeddings()(tokens), mask)
                except Captured:
                    continue
                raise RuntimeError("Missing layer 24")
    finally:
        for handle in handles:
            handle.remove()
    return {k: torch.cat(v) for k, v in values.items()}, torch.tensor(counts)


def main():
    import torch

    torch.set_num_threads(4)
    args = data.arguments().parse_args()
    schema = data.TypedOptionSchema.from_dict(
        json.loads(args.pack.read_text())["initial_schema"]
    )
    backend = data.ScheduledD3Backend(args.model_path, batch_size=args.batch)
    for k, rows in data.partition(args.data).items():
        root = args.cache / data.key_for(
            schema, rows, Path(args.model_path).name, args.batch
        )
        folder = root / "body_v1"
        folder.mkdir(exist_ok=True)
        for i in range(0, len(rows), 512):
            path = folder / f"{i}.pt"
            if path.exists():
                continue
            tensors, counts = capture(backend, schema, rows[i : i + 512])
            ref = torch.load(
                root / "layers_v1" / path.name, map_location="cpu", weights_only=True
            )["mean24"]
            if not torch.equal(tensors.pop("check"), ref) or not all(
                v.shape == ref.shape and torch.isfinite(v).all()
                for v in tensors.values()
            ):
                raise ValueError("Layer 24 parity or shape failed")
            torch.save(dict(**tensors, counts=counts), path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
            print(k, i + len(counts), len(rows), counts.sum(0).tolist(), flush=True)


if __name__ == "__main__":
    main()
