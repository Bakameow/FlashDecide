#!/usr/bin/env python3
"""Track 5 micro-benchmark: FusedOptionReadout vs full-vocab LMHead + Softmax.

Measures end-to-end readout latency and estimated HBM traffic for:

- ``naive``  : fp32-upcast RMSNorm -> [N, V] full-vocab matmul -> index-slice
               -> temperature softmax (the pre-optimization path);
- ``fused``  : the fused Triton kernel (single hidden-row read, in-register
               fp32 RMSNorm, |C|-row gather, online safe-softmax);
- ``reference``: the pure PyTorch fused path (portability / CPU tier).

HBM accounting is weight-read dominated: the naive path streams the whole
``[V, D]`` matrix, the fused path only ``|C|`` rows.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "packages/flashdecide-protocol/src"))
sys.path.insert(0, str(REPO_ROOT / "packages/flashdecide-accel/src"))


def _time_callable(fn, iters: int, warmup: int, use_cuda: bool):
    for _ in range(warmup):
        fn()
    if use_cuda:
        import torch

        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / iters  # ms
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) * 1e3 / iters


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=None, help="cuda or cpu (default: auto)")
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--readouts", type=int, default=256, help="N readout rows")
    parser.add_argument("--json-out", default=None, help="optional JSON results file")
    args = parser.parse_args()

    import torch

    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)
    use_cuda = device.type == "cuda"

    from flashdecide_accel.ops.fused_readout import (
        FusedOptionReadoutOp,
        full_vocab_readout_baseline,
        reference_fused_option_readout,
        triton_is_available,
    )

    torch.manual_seed(0)
    dtype = torch.bfloat16 if use_cuda else torch.float32
    elem = torch.tensor([], dtype=dtype).element_size()

    rows = [
        # (vocab_rows V, hidden D, options C)
        (151936, 2560, 2),
        (151936, 2560, 3),
        (151936, 4096, 8),
        (248320, 4096, 2),
        (255, 2560, 2),  # dedicated d3 readout.safetensors vs its own full sweep
        (255, 4096, 8),
    ]

    results = []
    header = f"{'V':>7} {'D':>5} {'C':>2} {'naive ms':>10} {'fused ms':>10} {'speedup':>8} {'HBM naive->fused':>22}"
    print(header)
    print("-" * len(header))
    for vocab, dim, c_opts in rows:
        n = args.readouts
        hidden = (torch.randn(n, dim, device=device) / dim**0.5).to(dtype)
        weight = (torch.randn(vocab, dim, device=device) / dim**0.5).to(dtype)
        norm_w = (torch.randn(dim, device=device) * 0.02 + 1.0).to(dtype)
        ids = torch.randint(0, vocab, (n, c_opts), device=device)
        temps = 0.7 + 0.6 * torch.rand(n, device=device)

        op = FusedOptionReadoutOp()
        fused_ok = triton_is_available(device)

        naive_ms = _time_callable(
            lambda: full_vocab_readout_baseline(
                hidden, ids, weight, norm_w,
                norm_add_unit_offset=True, temperatures=temps,
            ),
            args.iters, args.warmup, use_cuda,
        )
        if fused_ok:
            fused_ms = _time_callable(
                lambda: op(hidden, ids, weight, norm_w,
                           norm_add_unit_offset=True, temperatures=temps),
                args.iters, args.warmup, use_cuda,
            )
        else:
            fused_ms = _time_callable(
                lambda: reference_fused_option_readout(
                    hidden, ids, weight, norm_w,
                    norm_add_unit_offset=True, temperatures=temps,
                ),
                args.iters, args.warmup, use_cuda,
            )
        ref_ms = _time_callable(
            lambda: reference_fused_option_readout(
                hidden, ids, weight, norm_w,
                norm_add_unit_offset=True, temperatures=temps,
            ),
            max(5, args.iters // 5), max(2, args.warmup // 2), use_cuda,
        )

        # Correctness spot-check against the reference oracle.
        probs_ref, logits_ref = reference_fused_option_readout(
            hidden, ids, weight, norm_w, norm_add_unit_offset=True, temperatures=temps
        )
        probs_x, _ = (
            op(hidden, ids, weight, norm_w, norm_add_unit_offset=True, temperatures=temps)
            if fused_ok
            else (probs_ref, logits_ref)
        )
        max_err = float((probs_x.float() - probs_ref.float()).abs().max())

        bytes_naive = (vocab * dim * elem) + (n * vocab * 4) + (n * dim * elem)
        bytes_fused = (c_opts * dim * elem * n) + (n * dim * elem)
        speedup = naive_ms / fused_ms if fused_ms > 0 else float("inf")

        print(
            f"{vocab:>7} {dim:>5} {c_opts:>2} {naive_ms:>10.3f} {fused_ms:>10.3f} "
            f"{speedup:>7.1f}x {bytes_naive/1e6:>10.1f}MB -> {bytes_fused/1e3:>8.1f}KB"
            f"  (|dp-ref|={max_err:.1e}, ref {ref_ms:.3f}ms, triton={fused_ok})"
        )
        results.append({
            "V": vocab, "D": dim, "C": c_opts, "N": n,
            "naive_ms": naive_ms, "fused_ms": fused_ms, "reference_ms": ref_ms,
            "speedup": speedup, "hbm_bytes_naive": bytes_naive,
            "hbm_bytes_fused": bytes_fused, "max_prob_err_vs_reference": max_err,
            "triton_used": fused_ok, "dtype": str(dtype),
        })

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, indent=2))
        print(f"\nWrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
