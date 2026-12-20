"""Cache intermediate D3 representations without changing the prompt or layer math."""

import json
from pathlib import Path

if __package__:
    from . import sccd_budget as data
else:
    import sccd_budget as data

DEPTHS = (8, 16, 24, 32)


def pooled(h, mask):
    import torch

    weights = mask.reshape(h.shape[:2]).float()
    return torch.bmm(weights[:, None, :], h.float()).squeeze(1) / weights.sum(
        1, keepdim=True
    )


def capture(model, schema, rows):
    import torch

    enc = model._d3_runtime.encoder
    values = {}

    def hook(depth):
        def record(module, args, kwargs, out):
            if depth != 32:
                values.setdefault(f"last{depth}", []).append(out[:, -1].float().cpu())
            h = enc.language_model.norm(out) if depth == 32 else out
            values.setdefault(f"mean{depth}", []).append(
                pooled(h, kwargs["attention_mask"]).cpu()
            )

        return record

    handles = []
    try:
        for i in DEPTHS:
            layer, full = enc.stack[i - 1]
            if not full:
                raise ValueError("Need full-attention key mask")
            handles.append(layer.register_forward_hook(hook(i), with_kwargs=True))
        final, _ = data._extract_hidden_states(model, schema, rows)
    finally:
        for handle in handles:
            handle.remove()
    return {k: torch.cat(v) for k, v in values.items()}, final


def main():
    import torch

    torch.set_num_threads(4)
    args = data.arguments().parse_args()
    schema = data.TypedOptionSchema.from_dict(
        json.loads(args.pack.read_text())["initial_schema"]
    )
    parts = data.partition(args.data)
    model = data.ScheduledD3Backend(args.model_path, batch_size=args.batch)
    for name, rows in parts.items():
        root = args.cache / data.key_for(
            schema, rows, Path(args.model_path).name, args.batch
        )
        cache = root / "layers_v1"
        cache.mkdir(parents=True, exist_ok=True)
        for i in range(0, len(rows), 512):
            path = cache / f"{i}.pt"
            if path.exists():
                continue
            tensors, last = capture(model, schema, rows[i : i + 512])
            ref = torch.load(root / path.name, map_location="cpu", weights_only=True)
            delta = (last - ref).abs().max().item()
            if not torch.equal(last, ref) or not all(
                t.shape == ref.shape and torch.isfinite(t).all()
                for t in tensors.values()
            ):
                raise ValueError(f"Feature parity failed: {delta}")
            torch.save(tensors, path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
            print(name, i + len(last), len(rows), "max_error", delta, flush=True)


if __name__ == "__main__":
    main()
