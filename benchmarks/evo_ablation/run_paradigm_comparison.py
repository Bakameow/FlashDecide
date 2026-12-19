#!/usr/bin/env python3
"""Multi-paradigm thesis comparison on the exact same held-out test split:

1. ``zero_shot_d3``      : vllm-sr/d3-mini zero-shot baseline
2. Evolved instructions/descriptions selected by validation F1, with and
   without positive-slope Platt calibration (fit only on the adaptation pool).
3. Linear probes fit on the pool or on the larger pool + validation set.
4. Optional direct LLM review and fixed-budget offline cascade replays.
Legacy JSON files provide descriptions only. Reuse only with the same split.
"""

from __future__ import annotations

if __package__:
    from .reliability import mean_score_ece, split_fingerprint
else:
    from reliability import mean_score_ece, split_fingerprint

import argparse
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "packages/flashdecide-protocol/src"))
sys.path.insert(0, str(REPO_ROOT / "packages/flashdecide-evo/src"))

from flashdecide_evo.backends.local_d3_backend import LocalD3TransformersBackend  # noqa: E402
from flashdecide_evo.calibration import ImportanceWeightedFBetaCalibrator  # noqa: E402
from flashdecide_evo.data import (  # noqa: E402
    JevBenchJsonlLoader,
    JevBenchTaskSpec,
    StratifiedPoolManager,
    deterministic_order,
)
from flashdecide_evo.pareto.metrics import (  # noqa: E402
    expected_calibration_error,
    f_beta,
    precision_recall_fpr,
    tie_aware_auroc,
)
from flashdecide_evo.runner.cli import load_domain_pack  # noqa: E402
from flashdecide_protocol import LabeledSample, TypedOptionSchema  # noqa: E402


def _metrics(
    probs: Sequence[float],
    labels: Sequence[bool],
    tau: float,
    *,
    beta: float = 1.0,
) -> Dict[str, float]:
    preds = [float(p) > tau for p in probs]
    prec, rec, fpr = precision_recall_fpr(labels, preds)
    f1 = f_beta(prec, rec, beta=beta)
    has_both = any(labels) and any(not y for y in labels)
    auroc = tie_aware_auroc(probs, labels) if has_both else 0.5
    ece = mean_score_ece(probs, labels)
    brier = sum((float(p) - (1.0 if y else 0.0)) ** 2 for p, y in zip(probs, labels)) / max(1, len(probs))
    return {
        "eval_tau": round(float(tau), 4),
        "test_f1": round(f1, 4),
        "test_precision": round(prec, 4),
        "test_recall": round(rec, 4),
        "test_fpr": round(fpr, 4),
        "test_auroc": round(auroc, 4),
        "test_ece": round(ece, 4),
        "legacy_ece_midpoint": round(expected_calibration_error(probs, labels), 4),
        "test_brier": round(brier, 4),
    }


def _balanced_subset(samples: Sequence[LabeledSample], max_total: int, seed: int) -> List[LabeledSample]:
    if max_total <= 0 or len(samples) <= max_total:
        return list(samples)
    ordered = deterministic_order(samples, seed, "thesis_subset")
    pos = [s for s in ordered if s.is_positive]
    neg = [s for s in ordered if not s.is_positive]
    half = max_total // 2
    take_pos = min(len(pos), half)
    take_neg = min(len(neg), max_total - take_pos)
    if take_pos + take_neg < max_total:
        take_pos = min(len(pos), max_total - take_neg)
    return pos[:take_pos] + neg[:take_neg]


def _extract_hidden_states(
    backend: LocalD3TransformersBackend,
    schema: TypedOptionSchema,
    samples: Sequence[LabeledSample],
):
    """Extract final-token fp32 hidden states [N, D] via d3_runtime backbone/encoder."""
    import torch

    rt = backend._d3_runtime
    render_schema = backend._schema_for_render(schema)
    seqs = [
        backend._encode_prompt(backend.renderer.render(s.text, render_schema).full_text)
        for s in samples
    ]
    rows = []
    t0 = time.perf_counter()
    for start in range(0, len(seqs), backend.batch_size):
        chunk = seqs[start : start + backend.batch_size]
        width = max(len(s) for s in chunk)
        ids = torch.full((len(chunk), width), rt.pad_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), width), dtype=torch.long)
        for i, seq in enumerate(chunk):
            ids[i, width - len(seq) :] = torch.as_tensor(seq, dtype=torch.long)
            mask[i, width - len(seq) :] = 1
        ids = ids.to(rt.device, non_blocking=True)
        mask = mask.to(rt.device, non_blocking=True)
        with torch.inference_mode():
            if rt.encoder is not None:
                embeds = rt.backbone.get_input_embeddings()(ids)
                hidden = rt.encoder(embeds, mask)[:, -1].float()
            else:
                hidden = rt.backbone(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state[:, -1].float()
            rows.append(hidden.cpu())
    elapsed = time.perf_counter() - t0
    return torch.cat(rows, dim=0), elapsed


def _train_linear_probe(
    x_train,
    y_train: Sequence[bool],
    x_test,
    *,
    init_weight=None,
    epochs: int = 200,
    lr: float = 1e-2,
    weight_decay: float = 0.05,
    seed: int = 42,
) -> Tuple[List[float], float, float]:
    """Train L2-regularized binary logistic probe initialized from d3 readout direction."""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    xt = x_train.to(device)
    yt = torch.tensor([1.0 if y else 0.0 for y in y_train], dtype=torch.float32, device=device)
    xte = x_test.to(device)

    head = nn.Linear(xt.shape[1], 1, bias=True).to(device)
    if init_weight is not None:
        with torch.no_grad():
            head.weight.copy_(init_weight.to(device).view(1, -1))
            head.bias.zero_()
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(epochs):
        opt.zero_grad()
        logits = head(xt).squeeze(-1)
        loss = loss_fn(logits, yt)
        loss.backward()
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t0

    with torch.inference_mode():
        t_inf = time.perf_counter()
        probs = torch.sigmoid(head(xte).squeeze(-1)).cpu().tolist()
        if device.type == "cuda":
            torch.cuda.synchronize()
        inf_ms = 1000.0 * (time.perf_counter() - t_inf) / max(1, len(probs))
    return [float(p) for p in probs], train_s, inf_ms


def _llm_direct_call(
    base_url: str,
    model: str,
    api_key: str,
    schema: TypedOptionSchema,
    sample: LabeledSample,
) -> Dict[str, Any]:
    desc_lines = "\n".join(
        f"- {k}: {schema.option_descriptions[k]}" for k in schema.option_keys
    )
    pos_keys = ", ".join(schema.positive_keys)
    system = (
        "You are a precise structured content classifier. "
        "Return STRICT JSON: {\"prob_positive\": <float in [0,1]>, \"label\": <one option key>}. "
        f"Positive option key(s): {pos_keys}."
    )
    user = (
        f"Task:\n{schema.task_instruction}\n\n"
        f"Options:\n{desc_lines}\n\n"
        f"Text:\n{sample.text[:1500]}"
    )
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "max_tokens": 64,
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return {"prob": 0.5, "tokens": 0, "latency_ms": (time.perf_counter() - t0) * 1000.0, "ok": False}
    lat_ms = (time.perf_counter() - t0) * 1000.0
    usage = payload.get("usage") or {}
    toks = int(usage.get("total_tokens", 0) or 0)
    content = payload["choices"][0]["message"]["content"]
    try:
        parsed = json.loads(content)
        if "prob_positive" in parsed:
            p = float(parsed["prob_positive"])
        else:
            p = 1.0 if str(parsed.get("label", "")) in set(schema.positive_keys) else 0.0
        p = min(max(p, 0.0), 1.0)
    except Exception:
        p = 0.5
        return {"prob": p, "tokens": toks, "latency_ms": lat_ms, "ok": False}
    return {"prob": p, "tokens": toks, "latency_ms": lat_ms, "ok": True}


def _cascade_replay(scores, threshold, labels, reviews, fraction, model_ms):
    """Replay a hard count budget. Failed reviews fall back to S1 but still cost time."""
    n = len(scores)
    if not n or len(labels) != n or len(reviews) != n or not 0 <= fraction <= 1:
        raise ValueError("Invalid review budget or unaligned replay rows")
    order = sorted(range(n), key=lambda i: abs(scores[i] - threshold))
    selected = order[:int(n * fraction)]
    mixed = list(scores)
    pred = [p > threshold for p in scores]
    failed = 0
    for i in selected:
        if reviews[i]["ok"]:
            mixed[i] = reviews[i]["prob"]
            pred[i] = mixed[i] > 0.5
        else:
            failed += 1
    precision, recall, fpr = precision_recall_fpr(labels, pred)
    # Ranking and calibration use mixed probabilities. Each branch makes
    # decisions with its own threshold, so overwrite single-threshold metrics.
    return {
        **_metrics(mixed, labels, threshold),
        "test_f1": round(f_beta(precision, recall), 4),
        "test_precision": round(precision, 4),
        "test_recall": round(recall, 4),
        "test_fpr": round(fpr, 4),
        "timing": "offline_replay",
        "infer_ms": round(model_ms + sum(reviews[i]["latency_ms"] for i in selected) / n, 2),
        "tok_per_1k": round(1000 * sum(reviews[i]["tokens"] for i in selected) / n),
        "escalated_n": len(selected),
        "review_failures": failed,
    }


def _platt(pool_probs, labels):
    """Regularized Platt fit on pool only. Positive slope preserves ranking."""
    import torch

    def logit(p):
        p = min(max(float(p), 1e-7), 1 - 1e-7)
        return math.log(p / (1 - p))

    if (len(pool_probs) != len(labels) or set(labels) != {0, 1}
            or any(not 0 <= p <= 1 for p in pool_probs)):
        raise ValueError("Need matching pool scores and both labels")
    x = torch.tensor(list(map(logit, pool_probs)), dtype=torch.float64)
    y = torch.tensor(labels, dtype=torch.float64)
    params = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([params], max_iter=50, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        a = torch.nn.functional.softplus(params[0]) + 1e-6
        b = params[1]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(a * x + b, y)
        loss = loss + 0.001 * ((a - 1)**2 + b**2)
        loss.backward()
        return loss

    optimizer.step(closure)
    a = torch.nn.functional.softplus(params[0]).item() + 1e-6
    b = params[1].item()

    def transform(p):
        if p <= 0 or p >= 1:
            return min(1.0, max(0.0, float(p)))
        z = a * (math.log(p) - math.log1p(-p)) + b
        return 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))

    return transform, a, b


def _eval_d3_schema(
    backend: LocalD3TransformersBackend,
    schema: TypedOptionSchema,
    pool: Sequence[LabeledSample],
    test: Sequence[LabeledSample],
    eval_prior: float,
) -> Tuple[List[float], float, float]:
    pool_eval = backend.evaluate_schema(schema, pool)
    tau = ImportanceWeightedFBetaCalibrator(target_prior=eval_prior, beta=1.0).select_threshold(
        pool, pool_eval
    )
    t0 = time.perf_counter()
    test_eval = backend.evaluate_schema(schema, test)
    ms = 1000.0 * (time.perf_counter() - t0) / max(1, len(test))
    probs = [float(test_eval.per_sample[s.sample_id].target_prob) for s in test]
    return probs, tau, ms


def _select_best_evolved_schema(
    base_schema: TypedOptionSchema, prev_json: Path | None, *,
    expected_split: str, allow_legacy: bool = False,
) -> Tuple[TypedOptionSchema, str]:
    if prev_json is None:
        return base_schema, "zero_shot"
    rows = json.loads(prev_json.read_text(encoding="utf-8"))
    candidates = [r for r in rows if r.get("method") in ("patent_baseline", "full_thesis", "search_thesis") and r.get("evolved_descriptions")]
    if not candidates:
        raise ValueError("No evolved descriptions in supplied artifact")
    for row in candidates:
        fingerprint = row.get("split_sha256")
        if fingerprint is None and allow_legacy:
            continue
        if fingerprint != expected_split:
            raise ValueError("Missing or mismatched split fingerprint. Rebuild the artifact.")
    if not all(isinstance(r.get("val_f1"), (int, float)) and 0 <= r["val_f1"] <= 1 for r in candidates):
        raise ValueError("Finite val_f1 required for schema selection")
    best = max(candidates, key=lambda r: (float(r["val_f1"]), r["method"] == "full_thesis"))
    return base_schema.with_revision(
        option_descriptions=best["evolved_descriptions"],
        task_instruction=best.get("evolved_instruction"),
    ), str(best["method"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--allow-legacy", action="store_true",
                        help="Exploratory only: allow artifacts without a split fingerprint")
    parser.add_argument("--prev-json", default=None, help="JSON from run_thesis_eval.py to reuse evolved descriptions")
    parser.add_argument("--openai-base-url", default="https://api.deepseek.com")
    parser.add_argument("--openai-model", default="deepseek-chat")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--max-samples", type=int, default=1000)
    parser.add_argument("--test-fraction", type=float, default=0.40)
    parser.add_argument("--pool-size", type=int, default=160)
    parser.add_argument("--anchor-size", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--llm-workers", type=int, default=16)
    parser.add_argument("--skip-llm-direct", action="store_true")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    pack = load_domain_pack(args.pack)
    loader = JevBenchJsonlLoader(
        JevBenchTaskSpec(
            positive_labels=tuple(pack.get("positive_labels", ())),
            state_fields=tuple(pack.get("state_fields", ())),
            instruction=pack.get("task_instruction"),
            schema_id=str(pack["initial_schema"].get("schema_id", "pack_schema")),
        )
    )
    all_samples, _ = loader.load_with_schema(args.data)
    subset = _balanced_subset(all_samples, args.max_samples, args.seed)
    base_schema = TypedOptionSchema.from_dict(pack["initial_schema"])
    eval_prior = float(pack.get("eval_prior", 0.5))

    manager = StratifiedPoolManager(seed=args.seed)
    splits = manager.split_dataset(
        subset,
        round_idx=0,
        pool_size=min(args.pool_size, max(8, len(subset) // 2)),
        anchor_size=min(args.anchor_size, max(4, len(subset) // 8)),
        num_val_folds=3,
        test_fraction=args.test_fraction,
    )
    splits.assert_hygiene()
    test_labels = [bool(s.is_positive) for s in splits.test]
    print(f"Dataset={pack['pack_id']} | pool={len(splits.pool)} val={len(splits.val)} test={len(splits.test)}", flush=True)

    results: List[Dict[str, Any]] = []

    # 1. Evolved d3 schema (reuses descriptions from run_thesis_eval JSON if provided)
    evolved_schema, evo_src = _select_best_evolved_schema(
        base_schema, Path(args.prev_json) if args.prev_json else None,
        expected_split=split_fingerprint(splits), allow_legacy=args.allow_legacy,
    )
    backend = LocalD3TransformersBackend(args.model_path, device="cuda", batch_size=8)
    zs_probs, zs_tau, zs_ms = _eval_d3_schema(backend, base_schema, splits.pool, splits.test, eval_prior)
    results.append({"method": "zero_shot_d3", **_metrics(zs_probs, test_labels, zs_tau), "adapt_s": 0.0, "infer_ms": round(zs_ms, 2), "tok_per_1k": 0})
    print(f"[done] zero_shot_d3: F1={results[-1]['test_f1']:.4f} AUROC={results[-1]['test_auroc']:.4f} ms={zs_ms:.1f}", flush=True)

    # Log the measured model latency once for identical prompts, never a cache-hit time.
    reused = evolved_schema.content_fingerprint() == base_schema.content_fingerprint()
    if reused:
        evo_probs, evo_tau, evo_ms = zs_probs, zs_tau, zs_ms
    else:
        evo_probs, evo_tau, evo_ms = _eval_d3_schema(
            backend, evolved_schema, splits.pool, splits.test, eval_prior
        )
    results.append({"method": f"evolved_d3({evo_src})", **_metrics(evo_probs, test_labels, evo_tau), "reused_zero_shot": reused, "infer_ms": round(evo_ms, 2), "tok_per_1k": 0})
    print(f"[done] evolved_d3({evo_src}): F1={results[-1]['test_f1']:.4f} AUROC={results[-1]['test_auroc']:.4f} ms={evo_ms:.1f}", flush=True)

    pool_scores = backend.evaluate_schema(evolved_schema, splits.pool).per_sample
    fit_start = time.perf_counter()
    transform, slope, bias = _platt(
        [pool_scores[s.sample_id].target_prob for s in splits.pool],
        [bool(s.is_positive) for s in splits.pool],
    )
    fit_s = time.perf_counter() - fit_start
    start = time.perf_counter()
    calibrated = list(map(transform, evo_probs))
    calibrated_ms = evo_ms + 1000 * (time.perf_counter() - start) / len(evo_probs)
    calibrated_tau = transform(evo_tau)
    changed = sum((p > evo_tau) != (q > calibrated_tau) for p, q in zip(evo_probs, calibrated))
    results.append({
        "method": f"platt_d3({evo_src})",
        **_metrics(calibrated, test_labels, calibrated_tau),
        "changed_predictions": changed, "calibration_s": fit_s, "infer_ms": round(calibrated_ms, 4),
        "timing": "model_plus_cpu_transform", "tok_per_1k": 0,
        "slope": slope, "bias": bias, "n_pool": len(splits.pool), "n_test": len(test_labels),
    })

    # 2. Supervised Linear Probe on frozen d3-mini hidden states
    print("Extracting frozen d3-mini hidden states for linear probe ...", flush=True)
    x_pool, t_ext_pool = _extract_hidden_states(backend, base_schema, splits.pool)
    x_val, t_ext_val = _extract_hidden_states(backend, base_schema, splits.val)
    x_test, t_ext_test = _extract_hidden_states(backend, base_schema, splits.test)
    import torch

    rt = backend._d3_runtime
    pos_idx = [i for i, k in enumerate(base_schema.option_keys) if k in set(base_schema.positive_keys)]
    neg_idx = [i for i, k in enumerate(base_schema.option_keys) if k not in set(base_schema.positive_keys)]
    init_w = rt.readout[pos_idx].float().mean(dim=0) - rt.readout[neg_idx].float().mean(dim=0)

    # 2a. Same-budget probe (pool only = 160 labeled samples)
    pool_labels = [bool(s.is_positive) for s in splits.pool]
    p1_probs, p1_train_s, _ = _train_linear_probe(x_pool, pool_labels, x_test, init_weight=init_w, seed=args.seed)
    results.append({
        "method": f"linear_probe_{len(splits.pool)}",
        **_metrics(p1_probs, test_labels, 0.5),
        "adapt_s": round(t_ext_pool + p1_train_s, 2),
        "infer_ms": round(1000.0 * t_ext_test / max(1, len(splits.test)), 2),
        "tok_per_1k": 0,
    })
    print(f"[done] linear_probe_{len(splits.pool)}: F1={results[-1]['test_f1']:.4f} AUROC={results[-1]['test_auroc']:.4f} ECE={results[-1]['test_ece']:.4f} adapt_s={results[-1]['adapt_s']:.1f}", flush=True)

    # 2b. Supervised upper-bound probe (pool + val = ~600 labeled samples)
    x_pv = torch.cat([x_pool, x_val], dim=0)
    y_pv = pool_labels + [bool(s.is_positive) for s in splits.val]
    p2_probs, p2_train_s, _ = _train_linear_probe(x_pv, y_pv, x_test, init_weight=init_w, seed=args.seed)
    results.append({
        "method": f"linear_probe_{len(y_pv)}",
        **_metrics(p2_probs, test_labels, 0.5),
        "adapt_s": round(t_ext_pool + t_ext_val + p2_train_s, 2),
        "infer_ms": round(1000.0 * t_ext_test / max(1, len(splits.test)), 2),
        "tok_per_1k": 0,
    })
    print(f"[done] linear_probe_{len(y_pv)}: F1={results[-1]['test_f1']:.4f} AUROC={results[-1]['test_auroc']:.4f} ECE={results[-1]['test_ece']:.4f} adapt_s={results[-1]['adapt_s']:.1f}", flush=True)

    # 3. Direct LLM Review (DeepSeek) + Hybrid Gray-Zone Cascade
    api_key = os.environ.get(args.api_key_env)
    if not args.skip_llm_direct and api_key:
        print(f"Running direct LLM review ({args.openai_model}) on {len(splits.test)} test samples (workers={args.llm_workers}) ...", flush=True)
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=args.llm_workers) as pool_exec:
            llm_out = list(
                pool_exec.map(
                    lambda s: _llm_direct_call(args.openai_base_url, args.openai_model, api_key, base_schema, s),
                    splits.test,
                )
            )
        wall_s = time.perf_counter() - t0
        llm_probs = [o["prob"] for o in llm_out]
        total_tok = sum(o["tokens"] for o in llm_out)
        avg_lat_ms = sum(o["latency_ms"] for o in llm_out) / max(1, len(llm_out))
        tok_per_1k = int(round(1000.0 * total_tok / max(1, len(llm_out))))
        ok_cnt = sum(1 for o in llm_out if o["ok"])
        results.append({
            "method": f"llm_direct({args.openai_model})",
            **_metrics(llm_probs, test_labels, 0.5),
            "adapt_s": 0.0,
            "infer_ms": round(avg_lat_ms, 2),
            "wall_s": round(wall_s, 2),
            "tok_per_1k": tok_per_1k,
            "ok_rate": round(ok_cnt / max(1, len(llm_out)), 4),
        })
        print(f"[done] llm_direct: F1={results[-1]['test_f1']:.4f} AUROC={results[-1]['test_auroc']:.4f} lat={avg_lat_ms:.0f}ms tok/1k={tok_per_1k}", flush=True)

        # Hybrid Gray-Zone Cascade: escalate top r% closest to evo_tau (zero test-label leakage!)
        for prefix, scores, threshold, model_ms in (
            ("", evo_probs, evo_tau, evo_ms), ("platt_", calibrated, calibrated_tau, calibrated_ms)
        ):
            for frac in (0.05, 0.10, 0.20):
                method = f"{prefix}cascade_{int(frac * 100)}pct"
                metrics = _cascade_replay(scores, threshold, test_labels, llm_out, frac, model_ms)
                results.append({"method": method, **metrics})
                print(f"[done] {method}: F1={metrics['test_f1']:.4f} "
                      f"AUROC={metrics['test_auroc']:.4f} tok/1k={metrics['tok_per_1k']}", flush=True)

    header = f"{'method':<26} {'test_F1':>8} {'AUROC':>7} {'ECE':>7} {'ms/imp':>8} {'tok/1k':>9}"
    print("\n" + header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['method']:<26} {r['test_f1']:>8.4f} {r['test_auroc']:>7.4f} "
            f"{r['test_ece']:>7.4f} {r.get('infer_ms', 0.0):>8.1f} {r.get('tok_per_1k', 0):>9d}"
        )

    split_id = split_fingerprint(splits)
    for row in results:
        row.update(split_sha256=split_id, allow_legacy=args.allow_legacy, pack_id=pack["pack_id"], seed=args.seed, n_pool=len(splits.pool),
                   n_val=len(splits.val), n_test=len(splits.test))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nWrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
