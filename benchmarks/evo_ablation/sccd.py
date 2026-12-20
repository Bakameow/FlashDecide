"""SCCD comment-level splits. No user information or gold metadata in prompts."""
import csv
import hashlib
import re
import unicodedata
from pathlib import Path

from flashdecide_evo.data import DatasetSplits, deterministic_order
from flashdecide_protocol import LabeledSample


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def normalized(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text).casefold())


def group_id(key, seed):
    return int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest(), 16)


def load_sccd(root, *, seed=42, sizes=(240, 60, 1500), context=False):
    root = Path(root)
    posts = {r["post_id"]: r["post_content"].strip() for r in read_csv(root / "posts.csv")}
    rows = read_csv(root / "comments.csv")
    groups = [[], [], []]
    seen_ids, seen_texts = set(), set()
    excluded = {"missing_post": 0, "empty": 0, "duplicate": 0}
    for row in sorted(rows, key=lambda r: group_id(r["comment_id"], seed)):
        pid, cid = row["post_id"], row["comment_id"]
        text = row["comment_content"].strip()
        if pid not in posts:
            excluded["missing_post"] += 1
            continue
        key = normalized(text)
        if not key or not cid:
            excluded["empty"] += 1
            continue
        if cid in seen_ids or key in seen_texts:
            excluded["duplicate"] += 1
            continue
        seen_ids.add(cid)
        seen_texts.add(key)
        if row["label"] not in ("CB", "Non-CB"):
            raise ValueError("Unknown comment label")
        bucket = group_id(pid, seed) % 10
        split = 0 if bucket < 6 else (1 if bucket < 8 else 2)
        prefix = f"原帖：{posts[pid][:180]}\n" if context else ""
        sample = LabeledSample(cid, prefix + "待审评论：" + text, row["label"], row["label"] == "CB",
                               {"post": pid, "expression": row["expression"], "sarcasm": row["sarcasm"]})
        groups[split].append(sample)
    if len(sizes) != 3 or any(n <= 0 or n > len(g) for g, n in zip(groups, sizes)):
        raise ValueError(f"Invalid sizes, available: {list(map(len, groups))}")
    pool, val, test = [tuple(deterministic_order(g, seed, "sccd_rows")[:n]) for g, n in zip(groups, sizes)]
    splits = DatasetSplits(pool=pool, anchor=pool[:min(40,len(pool))], val_folds=(val,), test=test)
    splits.assert_hygiene()
    posts_by_part = [{s.metadata["post"] for s in part} for part in (pool, val, test)]
    if sum(map(len, posts_by_part)) != len(set.union(*posts_by_part)):
        raise ValueError("Overlapping posts")
    return splits, {"raw": len(rows), "excluded": excluded, "available": list(map(len, groups)),
                    "post_counts": list(map(len, posts_by_part))}


def infer(model, schema, rows):
    evaluated = model.evaluate_schema(schema, rows).per_sample
    return [float(evaluated[row.sample_id].target_prob) for row in rows]
