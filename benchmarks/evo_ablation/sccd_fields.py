"""Aligned segment means from the SCCD context prompts, with prior-cache parity checks."""

import json

if __package__:
    from . import sccd_context as ctx
    from .sccd_textpool import overlap
else:
    import sccd_context as ctx
    from sccd_textpool import overlap


def spans(comment, post_view, parent_view, full, labels):
    # Lengths of the component views identify boundaries even with repeated substrings.
    body = comment.partition("：")[2]
    if not body or not post_view.endswith(comment) or not parent_view.endswith(comment):
        raise ValueError("Unexpected input layout")
    p = post_view[: -len(comment)]
    h = parent_view[: -len(comment)]
    if (
        full != p + h + comment
        or not p.startswith(labels["post"])
        or not p.endswith("\n")
    ):
        raise ValueError("Post layout mismatch")
    if h and (not h.startswith(labels["parent"]) or not h.endswith("\n")):
        raise ValueError("Parent layout mismatch")
    return [
        (len(labels["post"]), len(p) - 1),
        (len(p) + len(labels["parent"]), len(p) + len(h) - 1) if h else None,
        (len(full) - len(body), len(full)),
    ]


def encode(model, schema, views, mode, k, ids):
    fields = json.loads(ctx.FIELDS.read_text())
    tok = model.tokenizer
    tokens, masks, counts = [], [], []
    for i in ids:
        row = views[mode][k][i]
        body = views["comment"][k][i].text
        regions = spans(
            body,
            views["post"][k][i].text,
            views["parent"][k][i].text if mode == "both" else body,
            row.text,
            fields,
        )
        full = model.renderer.render(row.text, schema).full_text
        system, user = full.split("\n\n", 1)
        prompt = tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        start = prompt.index(user) + user.index(row.text)
        enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
        if list(enc.input_ids) != model._encode_prompt(full):
            raise ValueError("Input IDs changed")
        mask = []
        mixed = 0
        for span in regions:
            if span is None:
                mask.append([False] * len(enc.input_ids))
            else:
                keep, n = overlap(enc.offset_mapping, start + span[0], start + span[1])
                mask.append(keep)
                mixed += n
        if any(sum(s) > 1 for s in zip(*mask, strict=True)):
            raise ValueError("Overlapping fields")
        tokens.append(enc.input_ids)
        masks.append(mask)
        counts.append([*map(sum, mask), mixed, len(enc.input_ids)])
    return tokens, masks, counts


def reduce_fields(h, mask):
    import torch

    weights = mask.float()
    return torch.bmm(weights, h.float()) / weights.sum(2, keepdim=True).clamp_min(1)


def capture(backend, schema, views, mode, k, ids):
    import torch

    rt = backend._d3_runtime
    enc = rt.encoder
    seqs, masks, counts = encode(backend, schema, views, mode, k, ids)
    result = []
    check = []

    class Reached(Exception):
        pass

    def readout(module, args, kwargs, out):
        result.append(reduce_fields(out, mask).cpu())
        check.append(ctx.layers.pooled(out, kwargs["attention_mask"]).cpu())
        raise Reached

    handle = enc.stack[23][0].register_forward_hook(readout, with_kwargs=True)
    try:
        with torch.inference_mode():
            for j in range(0, len(ids), backend.batch_size):
                rows = seqs[j : j + backend.batch_size]
                width = max(map(len, rows))
                tok = torch.tensor(
                    [[rt.pad_id] * (width - len(r)) + list(r) for r in rows],
                    device=rt.device,
                )
                valid = torch.tensor(
                    [[0] * (width - len(r)) + [1] * len(r) for r in rows],
                    device=rt.device,
                )
                mask = torch.tensor(
                    [
                        [[False] * (width - len(m)) + m for m in group]
                        for group in masks[j : j + len(rows)]
                    ],
                    device=rt.device,
                )
                try:
                    enc(rt.backbone.get_input_embeddings()(tok), valid)
                except Reached:
                    continue
                raise RuntimeError("Layer hook skipped")
    finally:
        handle.remove()
    return torch.cat(result), torch.cat(check), torch.tensor(counts)


def main():
    import torch

    torch.set_num_threads(4)
    args = ctx.data.arguments().parse_args()
    schema = ctx.data.TypedOptionSchema.from_dict(
        json.loads(args.pack.read_text())["initial_schema"]
    )
    views, _ = ctx.augment(ctx.data.partition(args.data), args.data)
    model = ctx.data.ScheduledD3Backend(args.model_path, batch_size=args.batch)
    for mode in ("post", "both"):
        for k, rows in views[mode].items():
            root = ctx.location(args, schema, rows)
            dest = root / "fields24_v1"
            dest.mkdir(exist_ok=True)
            ids = ctx.changed(views, mode, k)
            for i in range(0, len(ids), 512):
                path = dest / f"{i}.pt"
                if path.exists():
                    continue
                idx = ids[i : i + 512]
                old = torch.load(
                    root / path.name, map_location="cpu", weights_only=True
                )
                fields, ref, counts = capture(model, schema, views, mode, k, idx)
                if idx != old["indices"] or not torch.equal(
                    ref, old["features"]["mean24"]
                ):
                    raise ValueError("Context cache parity failed")
                if (
                    not torch.isfinite(fields).all()
                    or not ((counts[:, 1] > 0) == (mode == "both")).all()
                ):
                    raise ValueError("Invalid pooled field")
                torch.save(
                    {"indices": idx, "fields": fields, "counts": counts},
                    path.with_suffix(".tmp"),
                )
                path.with_suffix(".tmp").replace(path)
                print(
                    mode, k, i + len(idx), len(ids), counts.sum(0).tolist(), flush=True
                )


if __name__ == "__main__":
    main()
