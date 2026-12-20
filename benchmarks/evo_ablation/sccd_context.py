"""Post-disjoint SCCD input augmentation. No inferred replies, labels or future comments."""

import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

if __package__:
    from . import sccd_layers as layers
    from .sccd import normalized, read_csv
else:
    from sccd import normalized, read_csv

    import sccd_layers as layers

data = layers.data
FIELDS = Path(__file__).resolve().parents[2] / "domain_packs/sccd_context_fields.json"
KEYS = ("last16", "mean16", "last32", "mean24", "mean32")
MODES = ("comment", "parent", "post", "both")


def parent_for(index, cid, pid):
    targets = index.get(cid, [])
    if len(targets) != 1:
        return "ambiguous", None
    r = targets[0]
    if r["post_id"] != pid:
        raise ValueError("Target post mismatch")
    ref = r["to_id"]
    if not ref:
        return "none", None
    matches = index.get(ref, [])
    if len(matches) != 1:
        return "unresolved", None
    p = matches[0]
    if ref == cid or p["post_id"] != pid:
        return "invalid", None
    try:
        if not (0 <= int(p["comment_time"]) < int(r["comment_time"])):
            return "not_earlier", None
    except (ValueError, TypeError):
        return "unknown_time", None
    body = p["comment_content"].strip()
    return ("used", body) if body else ("empty", None)


def author_flags(index, cid, owner, status):
    matches = index.get(cid, ())
    if len(matches) != 1:
        return ()
    target = matches[0]
    user = target.get("user_id")
    parent = index[target["to_id"]][0].get("user_id") if status == "used" else None
    flags = []
    if user and owner == user:
        flags.append("owner")
    if parent and owner == parent:
        flags.append("parent_owner")
    if user and parent == user:
        flags.append("self_reply")
    return tuple(flags)


def augment(parts, root):
    fields = json.loads(FIELDS.read_text())
    raw_posts = read_csv(root / "posts.csv")
    owners = {r["post_id"]: r.get("user_id") for r in raw_posts}
    posts = {r["post_id"]: r["post_content"].strip() for r in raw_posts}
    index = defaultdict(list)
    for r in read_csv(root / "comments.csv"):
        index[r["comment_id"]].append(r)
    targets = {
        normalized(s.text.partition("：")[2]): k
        for k, rows in parts.items()
        for s in rows
    }
    output = {m: {} for m in (*MODES, "roles")}
    statuses = {}
    for k, rows in parts.items():
        contexts = {m: [] for m in output}
        statuses[k] = []
        for s in rows:
            pid = s.metadata["post"]
            status, parent = parent_for(index, s.sample_id, pid)
            if parent and targets.get(normalized(parent), k) != k:
                status, parent = "cross_split_duplicate", None
            statuses[k].append(status)
            post = posts[pid][: fields["post_limit"]]
            if targets.get(normalized(post), k) != k:
                raise ValueError("Post duplicates another split's target")
            p = fields["post"] + post + "\n"
            h = (
                fields["parent"] + parent[: fields["parent_limit"]] + "\n"
                if parent
                else ""
            )
            flags = author_flags(index, s.sample_id, owners[pid], status)
            note = "".join(fields["roles"][key] for key in flags)
            contexts["roles"].append(
                replace(
                    s,
                    text=p + h + (note + "\n" if note else "") + s.text,
                    metadata={**s.metadata, "roles": flags},
                )
            )
            for mode, prefix in (
                ("comment", ""),
                ("parent", h),
                ("post", p),
                ("both", p + h),
            ):
                contexts[mode].append(replace(s, text=prefix + s.text))
        for mode, values in contexts.items():
            output[mode][k] = tuple(values)
    return output, statuses


def changed(views, mode, k):
    if mode == "post":
        return list(range(len(views["post"][k])))
    base = {"roles": "both", "both": "post", "parent": "comment"}[mode]
    return [
        i
        for i, (x, y) in enumerate(zip(views[mode][k], views[base][k], strict=True))
        if x.text != y.text
    ]


def location(args, schema, rows):
    return (
        args.cache
        / data.key_for(schema, rows, Path(args.model_path).name, args.batch)
        / "context_v1"
    )


def main():
    import torch

    torch.set_num_threads(4)
    parser = data.arguments()
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=(*MODES[1:], "roles"),
        default=["parent", "post", "both"],
    )
    args = parser.parse_args()
    schema = data.TypedOptionSchema.from_dict(
        json.loads(args.pack.read_text())["initial_schema"]
    )
    views, _statuses = augment(data.partition(args.data), args.data)
    model = data.ScheduledD3Backend(args.model_path, batch_size=args.batch)
    for mode in args.modes:
        for k, rows in views[mode].items():
            ids = changed(views, mode, k)
            root = location(args, schema, rows)
            root.mkdir(exist_ok=True, parents=True)
            for i in range(0, len(ids), 512):
                path = root / f"{i}.pt"
                if path.exists():
                    continue
                indices = ids[i : i + 512]
                group = [rows[j] for j in indices]
                tensors, last = layers.capture(model, schema, group)
                tensors["last32"] = last
                values = {key: tensors[key] for key in KEYS}
                if any(
                    v.shape != (len(group), 2560) or not torch.isfinite(v).all()
                    for v in values.values()
                ):
                    raise ValueError("Invalid context features")
                torch.save(
                    {"indices": indices, "features": values}, path.with_suffix(".tmp")
                )
                path.with_suffix(".tmp").replace(path)
                print(mode, k, i + len(group), len(ids), flush=True)


if __name__ == "__main__":
    main()
