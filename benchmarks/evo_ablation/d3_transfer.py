"""A shared analytic readout and domain-specific residual correction with no backbone update."""

import json
import time
from pathlib import Path

if __package__:
    from . import d3_readouts as exp
else:
    import d3_readouts as exp

cap = exp.cap
curve = exp.curve
LABELS = (0, 20, 80, 400)


def solve(x, y, penalty=1.0):
    """Return the L2-regularized primal vector via the smaller linear system."""
    import torch

    if x.shape[0] <= x.shape[1]:
        gram = x @ x.T
        gram.diagonal().add_(penalty)
        return x.T @ torch.linalg.solve(gram, y)
    gram = x.T @ x
    gram.diagonal().add_(penalty)
    return torch.linalg.solve(gram, x.T @ y)


def encode(x, mu, std):
    import torch

    fn = torch.nn.functional.normalize
    return fn(((fn(x.float(), dim=1) - mu) / std).clamp(-8, 8), dim=1)


def train(x, y):
    import torch

    u = torch.nn.functional.normalize(x.float(), dim=1)
    std, mu = torch.std_mean(u, 0, unbiased=False)
    std = std.clamp_min(1e-6)
    z = encode(x, mu, std)
    return {"mu": mu, "std": std, "w": solve(z, y)}


def apply(h, x):
    return encode(x, h["mu"], h["std"]) @ h["w"]


def adapt(source, x, y):
    if len(y) == 0:
        return source
    z = encode(x, source["mu"], source["std"])
    delta = solve(z, y - z @ source["w"])
    return {**source, "w": source["w"] + delta}


def evaluation(h, cache, parts, source_tau):
    import torch

    def prob(x):
        return torch.sigmoid(apply(h, x).double()).tolist()

    output = {k: prob(cache[k]) for k in ("cal", "test")}
    metrics = exp.scores(parts, output)
    test = curve.labels(parts["test"])
    if source_tau is not None:
        m = curve.measure(output["test"], test, source_tau, 0.8)
        metrics["source_threshold"] = {
            k: m[k] for k in ("tp", "fp", "precision", "recall", "qualified_recall")
        }
    metrics["subsample_cal"] = []
    for n in (100, 400, 800):
        a = output["cal"][:n]
        labels = curve.labels(parts["cal"][:n])
        tau = curve.select(a, labels, 0.8, target=0.05)
        m = curve.measure(output["test"], test, tau, 0.8, target=0.05)
        metrics["subsample_cal"].append(
            {
                "n": n,
                "tp": m["tp"],
                "fp": m["fp"],
                "p": m["projected_precision"],
                "r": m["qualified_recall"],
            }
        )
    return metrics


def main():
    import torch

    torch.set_num_threads(4)
    parser = cap.arguments()
    parser.add_argument("--save", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    schema, _ = exp.size.prepare(json.loads(args.pack.read_text()))
    domains = cap.partition(args.data, args.external)
    revision = Path(args.model_path).name
    dest = args.save / revision / "transfer"
    dest.mkdir(parents=True, exist_ok=True)
    cache = {}
    ys = {}
    for name, parts in domains.items():
        cache[name] = {}
        for k, rows in parts.items():
            folder = cap.root(args, schema, rows)
            chunks = [
                torch.load(folder / f"{i}.pt", weights_only=True, map_location="cpu")[
                    "last"
                ]
                for i in range(0, len(rows), 512)
            ]
            cache[name][k] = torch.cat(chunks)
            if len(rows) != len(cache[name][k]):
                raise ValueError("Row mismatch")
        ys[name] = (
            torch.tensor(curve.labels(parts["train"]), dtype=torch.float32) * 2 - 1
        )

    def fit(names, n):
        return train(
            torch.cat([cache[k]["train"][:n] for k in names]),
            torch.cat([ys[k][:n] for k in names]),
        )

    shared = fit(list(domains), 400)
    torch.save(shared, dest / "shared.pt")
    out = {"revision": revision, "domains": {}}
    for target, parts in domains.items():
        v = cache[target]
        other = [k for k in domains if k != target]
        source = fit(other, 400)
        cs = torch.cat([cache[k]["cal"][:800] for k in other])
        cy = curve.labels([row for k in other for row in domains[k]["cal"][:800]])
        tau = curve.select(torch.sigmoid(apply(source, cs).double()).tolist(), cy, 0.80)
        records = {"shared_1200": evaluation(shared, v, parts, None)}
        for n in LABELS:
            x = v["train"][:n]
            y = ys[target][:n]
            for method in ["source"] if n == 0 else ["local", "corrected"]:
                start = time.monotonic()
                h = train(x, y) if method == "local" else adapt(source, x, y)
                elapsed = time.monotonic() - start
                path = dest / f"{target}_{method}_{n}.pt"
                torch.save(h, path)
                model = torch.load(path, weights_only=True, map_location="cpu")
                records[f"{method}_{n}"] = {
                    "fit_seconds": elapsed,
                    **evaluation(model, v, parts, tau if method == "source" else None),
                }
        if target == "sccd":
            records["local_4000"] = evaluation(fit([target], 4000), v, parts, None)
        out["domains"][target] = records
        print(target, {k: round(v["ap"], 3) for k, v in records.items()}, flush=True)
    exp.curve.atomic_write(args.out, out)


if __name__ == "__main__":
    main()
