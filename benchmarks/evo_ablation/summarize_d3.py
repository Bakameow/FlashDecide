"""Validate projected operating points and write flat per-run and grouped reports."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

MODELS = ("edge", "lite", "nano", "mini")
DATA = Path("results")


def read(m, t):
    return json.loads((DATA / (m + "_" + t + ".json")).read_text())


def save(name, rows):
    with Path(name + ".csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def flatten_routers():
    cases = json.loads((DATA / "cascade.json").read_text())["rows"]
    assert len(cases) == 1080
    table = []
    for item in cases:
        m = item["test"]
        rate = item["prior"]
        a = rate * m["tp"] / 1320
        b = (1 - rate) * m["fp"] / 3680
        assert math.isclose(m["r"], m["tp"] / 1320)
        assert math.isclose(a / (a + b), m["p"]) if a + b else m["p"] is None
        assert m["qualified"] == (m["r"] if a + b and m["p"] >= 0.8 else None)
        assert item["cal"]["share"] <= item["budget"] + 1e-10
        table.append(
            {
                **{
                    k: v
                    for k, v in item.items()
                    if k not in ("test", "cal", "bootstrap")
                },
                **m,
                **{"cal_" + k: v for k, v in item["cal"].items()},
                "fraction": item["bootstrap"]["fraction"],
                "diff_low": item["bootstrap"]["recall_difference"][0],
                "diff_high": item["bootstrap"]["recall_difference"][1],
            }
        )
    save("cascade", table)


def summarize():
    totals = []
    raw = []
    paired = []
    for model in MODELS:
        features = read(model, "features")

        def add(family, key, n, runs, domain="sccd", features=features, model=model):
            pos = features["domains"][domain]["support"]["test"][1]
            neg = features["domains"][domain]["support"]["test"][0] - pos
            for rate, points in zip(
                (0.001, 0.005, 0.01, 0.05),
                zip(*(r["points"] for r in runs), strict=True),
                strict=True,
            ):
                valid = []
                for r, p in zip(runs, points, strict=True):
                    assert p["prior"] == rate
                    a = rate * p["tp"] / pos
                    b = (1 - rate) * p["fp"] / neg
                    ppv = a / (a + b) if a + b else None
                    assert ppv == p["p"] or math.isclose(ppv, p["p"], abs_tol=1e-10)
                    assert math.isclose(p["tp"] / pos, p["r"])
                    assert p["qualified"] == (
                        p["r"] if ppv is not None and ppv >= 0.8 else None
                    )
                    if p["qualified"] is not None:
                        valid.append(p["r"])
                    raw.append(
                        {
                            "model": model,
                            "domain": domain,
                            "family": family,
                            "method": key,
                            "train": n,
                            "seed": r.get("seed"),
                            "epoch": r.get("epoch"),
                            "params": r.get("parameters"),
                            "ap": r["ap"],
                            "observed_p": r["observed"]["p"],
                            "observed_recall_at_80": r["observed"]["qualified"],
                            **p,
                        }
                    )
                totals.append(
                    {
                        "model": model,
                        "domain": domain,
                        "family": family,
                        "method": key,
                        "train": n,
                        "prior": rate,
                        "trials": len(runs),
                        "pass": len(valid),
                        "qualified_recall_median": median(valid) if valid else None,
                        "median_ap": median(r["ap"] for r in runs),
                        "median_raw_recall": median(p["r"] for p in points),
                    }
                )

        for domain, f in features["domains"].items():
            add("prompt", "native", 0, [f["native"]], domain)
            for n, budget in f["budgets"].items():
                for key, data in budget["methods"].items():
                    add("features", key, n, data["runs"], domain)
                    add("features_avg", key, n, [data["avg"]], domain)
            for key, record in f.get("transfer", {}).items():
                add("from_sccd", key, 4000, [record], domain)
        report = read(model, "lora")
        assert report["replay"] == "paired_ffn_v1"
        assert set(report["budgets"]) == {"400", "4000"}
        for n, info in report["budgets"].items():
            assert len(info) == 8
            for key, runs in info.items():
                assert len(runs) == 3 and all(
                    row["max_initial_error"] == 0 for row in runs
                )
                add("lora", key, n, runs)
        for n, info in read(model, "thread")["budgets"].items():
            for key, data in info.items():
                add("thread", key, n, data["runs"])
                for strat in ("avg", "conservative"):
                    add("thread_" + strat, key, n, [data[strat]])
        for domain, methods in read(model, "transfer")["domains"].items():
            for key, info in methods.items():
                add("transfer", key, int(key.split("_")[-1]), [info], domain)
        for domain, values in read(model, "repeat")["domains"].items():
            for n, rs in values.items():
                assert len(rs) == 20
                source = read(model, "transfer")["domains"][domain]["source_0"]["ap"]
                paired.append(
                    {
                        "model": model,
                        "domain": domain,
                        "train": int(n),
                        "source_only_ap": source,
                        **{
                            k + "_median": median(r[k]["ap"] for r in rs)
                            for k in ["local", "corrected"]
                        },
                        "median_paired_difference": median(
                            r["corrected"]["ap"] - r["local"]["ap"] for r in rs
                        ),
                        "wins_over_local": sum(
                            r["corrected"]["ap"] > r["local"]["ap"] for r in rs
                        ),
                        "wins_over_source": sum(
                            r["corrected"]["ap"] > source for r in rs
                        ),
                        **{
                            k + "_pass_at_5": sum(r[k]["q05"] is not None for r in rs)
                            for k in ["local", "corrected"]
                        },
                    }
                )
        if model == "nano":
            for key, info in read(model, "pe").items():
                add("prompt", key, 4000, info["runs"])
                if "avg" in info:
                    add("prompt_avg", key, 4000, [info["avg"]])
    save("all_points", raw)
    flatten_routers()
    save("summary", totals)
    save("transfer", paired)
    print(len(raw), len(totals), len(paired))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA)
    DATA = parser.parse_args().data
    summarize()
