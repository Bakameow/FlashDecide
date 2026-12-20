"""D3 decision-state capture. No label or metadata enters the shared renderer."""

import json
import time
from pathlib import Path

from flashdecide_protocol import LabeledSample

if __package__:
    from . import run_sccd_size as size
    from .sccd import normalized
else:
    import run_sccd_size as size
    from sccd import normalized

data = size.data
ctx = size.ctx
DOMAINS = ("sccd", "cold", "toxichn")


def partition(path, external):
    parts = data.partition(path)
    views, _ = ctx.augment(parts, path)
    result = {"sccd": views["post"]}
    seen = {
        normalized(s.text.partition("：")[2]) for group in parts.values() for s in group
    }
    seen.update(
        normalized(s.text.split("\n")[0].partition("：")[2])
        for group in views["post"].values()
        for s in group
    )
    for name in DOMAINS[1:]:
        groups = {}
        for split in ("test", "validation"):
            rows = []
            for line in (
                (external / name / f"{name}_{split}.jsonl").read_text().splitlines()
            ):
                r = json.loads(line)
                body = r["state"]["text"].strip()
                key = normalized(body)
                if not key or key in seen:
                    continue
                seen.add(key)
                if r["expected"] not in r["labels"]:
                    raise ValueError("unknown label")
                rows.append(
                    LabeledSample(
                        r["id"],
                        "待审评论：" + body,
                        r["expected"],
                        r["expected"] == r["labels"][0],
                    )
                )
            groups[split] = data.deterministic_order(rows, 42, name)
        few = data.balanced(groups["validation"], 500, 42)
        test = groups["test"]
        if len(test) < 2000:
            raise ValueError((name, len(test)))
        out = {
            "train": few[:400],
            "val": few[400:],
            "cal": test[:800],
            "test": test[800:2000],
        }
        data.assert_zero_leakage(*out.values())
        result[name] = out
    return result


def arguments():
    p = data.arguments()
    p.set_defaults(pack=ctx.FIELDS.parent / "shared_moderation_cn.json")
    p.add_argument("--external", type=Path, default=Path("../jev/data"))
    p.add_argument("--domains", nargs="+", choices=DOMAINS, default=["sccd"])
    return p


def root(args, schema, rows):
    return (
        args.cache
        / data.key_for(schema, rows, Path(args.model_path).name, args.batch)
        / "decision_v1"
    )


def capture(model, schema, rows):
    import torch

    enc = model._d3_runtime.encoder
    depth = len(enc.stack)
    layer, full = enc.stack[-1]
    if not full:
        raise ValueError("Expected final full attention block")
    values = {}
    handles = []

    def add(key, x):
        values.setdefault(key, []).append(x[:, -1].detach().cpu().contiguous())

    def record(key, inputs=False):
        def hook(mod, args, out):
            add(key, args[0] if inputs else out)

        return hook

    def mean(mod, args, kw, out):
        mask = kw["attention_mask"].reshape(out.shape[:2]).float()
        v = torch.bmm(mask[:, None, :], out.float()) / mask.sum(1)[:, None, None]
        add("mean", v.bfloat16())

    try:
        for key, i in (("mid", depth // 2), ("late", depth - 4)):
            handles.append(enc.stack[i - 1][0].register_forward_hook(record(key)))
        handles.append(
            enc.stack[depth - 5][0].register_forward_hook(mean, with_kwargs=True)
        )
        handles.append(layer.register_forward_hook(record("raw")))
        handles.append(
            layer.self_attn.o_proj.register_forward_hook(record("att_in", True))
        )
        handles.append(
            layer.post_attention_layernorm.register_forward_hook(record("resid", True))
        )
        handles.append(
            layer.mlp.down_proj.register_forward_hook(record("down_in", True))
        )
        x, _ = data._extract_hidden_states(model, schema, rows)
    finally:
        for h in handles:
            h.remove()
    result = {k: torch.cat(v) for k, v in values.items()}
    result["last"] = x
    if not all(
        v.ndim == 2 and len(v) == len(rows) and torch.isfinite(v).all()
        for v in result.values()
    ):
        raise ValueError("Incomplete capture")
    return result


def main():
    import torch

    torch.set_num_threads(4)
    args = arguments().parse_args()
    schema, _ = size.prepare(json.loads(args.pack.read_text()))
    parts = partition(args.data, args.external)
    model = data.ScheduledD3Backend(args.model_path, batch_size=args.batch)
    enc = model._d3_runtime.encoder
    layer = enc.stack[-1][0]
    print("loaded", args.model_path, len(enc.stack), flush=True)
    for domain in args.domains:
        for k, rows in parts[domain].items():
            folder = root(args, schema, rows)
            folder.mkdir(exist_ok=True, parents=True)
            for i in range(0, len(rows), 512):
                target = folder / f"{i}.pt"
                if target.exists():
                    continue
                start = time.monotonic()
                out = capture(model, schema, rows[i : i + 512])
                with torch.inference_mode():
                    raw = out["raw"].cuda()
                    if not torch.equal(
                        enc.language_model.norm(raw).float().cpu(), out["last"]
                    ):
                        raise ValueError("RMS mismatch")
                ref = folder.parent / target.name
                if domain == "sccd":
                    if not ref.exists() and Path(args.model_path).name != size.MINI:
                        if i == 0:
                            batch = rows[: args.batch]
                            live = model.evaluate_schema(schema, batch).per_sample
                            rt = model._d3_runtime
                            prob = size.curve.use_features(
                                out["last"][: len(batch)],
                                rt.readout.float().cpu(),
                                rt.temperature,
                            )
                            delta = max(
                                abs(live[s.sample_id].target_prob - p)
                                for s, p in zip(batch, prob, strict=True)
                            )
                            if delta > 1e-5:
                                raise ValueError("Live readout mismatch")
                            print("first-batch error", delta, flush=True)
                        torch.save(out["last"].clone(), ref.with_suffix(".tmp"))
                        ref.with_suffix(".tmp").replace(ref)
                    if ref.exists():
                        old = torch.load(ref, map_location="cpu", weights_only=True)
                    else:
                        old = torch.load(
                            folder.parent / "context_v1" / target.name,
                            map_location="cpu",
                            weights_only=True,
                        )["features"]["last32"]
                    if not torch.equal(old, out["last"]):
                        raise ValueError("Backbone parity failed")
                if i == 0 and k == "train":
                    rt = model._d3_runtime
                    torch.save(
                        {
                            "norm": enc.language_model.norm.weight.detach().cpu(),
                            "eps": enc.language_model.norm.variance_epsilon
                            if hasattr(enc.language_model.norm, "variance_epsilon")
                            else enc.language_model.norm.eps,
                            "w": rt.readout[:2].float().cpu(),
                            "temperature": float(rt.temperature),
                            "gate": layer.mlp.gate_proj.weight.detach().cpu(),
                            "up": layer.mlp.up_proj.weight.detach().cpu(),
                            "down": layer.mlp.down_proj.weight.detach().cpu(),
                            "post": layer.post_attention_layernorm.weight.detach().cpu(),
                        },
                        folder / "frozen.pt",
                    )
                torch.save(out, target.with_suffix(".tmp"))
                target.with_suffix(".tmp").replace(target)
                print(
                    domain,
                    k,
                    i + len(out["last"]),
                    len(rows),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )


if __name__ == "__main__":
    main()
