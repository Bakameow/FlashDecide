#!/usr/bin/env python3
"""Track 6 micro-benchmark: pruned vs full last-layer forward.

Builds a ``d3``-shaped final decoder layer (``Qwen3.5`` full-attention layer
31: hidden 2560/4096, head_dim 256, GQA, q/k head-norm, sigmoid output gate,
``(1 + w)`` RMSNorm, SwiGLU) and compares:

- ``full``: unpruned bidirectional (``noncausal_full_attention``) forward via
  memory-efficient SDPA — the realistic ``O(L^2)`` serving baseline;
- ``pruned``: 3-zone pruned forward with a single readout per sequence —
  KV-only on context, ``1 x L`` sparse-query attention + MLP at readouts.

Also validates numerical equivalence of the readout rows (<2e-2 bf16).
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
sys.path.insert(0, str(REPO_ROOT / "tests/track6_last_layer_prune"))


def _time(fn, iters: int, warmup: int):
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seqs", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--hidden", type=int, default=2560, choices=[2560, 4096])
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    import torch

    from flashdecide_accel.ops.last_layer_prune import (
        LastLayerReadoutPruner,
        classify_last_layer_zones,
        estimate_last_layer_cost,
    )
    from mocks import MockDecoderLayer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: CUDA unavailable; benchmarking CPU reference paths only.")
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    hidden = args.hidden
    # d3 full-attention layer: head_dim 256, q(+gate) width 2*H*256.
    h_q, h_kv, head_dim = 16, 4, 256
    intermediate = 9728 if hidden == 2560 else 15616
    torch.manual_seed(0)
    layer = MockDecoderLayer(
        hidden, h_q, h_kv, head_dim,
        intermediate=intermediate, add_unit_offset=True, gated=True, qk_norm=True,
    ).to(device=device, dtype=dtype)

    n_seqs, seq_len = args.seqs, args.seq_len
    total = n_seqs * seq_len
    cu = [i * seq_len for i in range(n_seqs + 1)]
    readouts = [cu[s + 1] - 1 for s in range(n_seqs)]
    h = torch.randn(total, hidden, device=device, dtype=dtype)
    pos = torch.tensor(list(range(seq_len)) * n_seqs, device=device)

    plan = classify_last_layer_zones(
        total_tokens=total, cu_seqlens=cu, readout_flat_indices=readouts,
        bidirectional_readout=True,  # d3 layer 31 is a full-attention layer
    )
    cost = estimate_last_layer_cost(plan, hidden)
    pruner = LastLayerReadoutPruner(use_triton=(device == "cuda"))

    full_ms = _time(lambda: layer.forward_sdpa(h, pos, bidirectional=True), args.iters, args.warmup)
    pruned_ms = _time(
        lambda: pruner.forward_pruned(
            layer, h, plan, position_ids=pos, bidirectional=True,
            norm_add_unit_offset=True,
        ),
        args.iters,
        args.warmup,
    )

    # Correctness: readout rows must match the full forward.
    with torch.no_grad():
        full_out = layer.forward_sdpa(h, pos, bidirectional=True)
        pruned_out = pruner.forward_pruned(
            layer, h, plan, position_ids=pos, bidirectional=True, norm_add_unit_offset=True
        )
        err = max(
            float((pruned_out[r].detach().float() - full_out[r].detach().float()).abs().max())
            for r in readouts
        )

    attn_flops_full = n_seqs * seq_len * seq_len * head_dim * h_q * 2
    attn_flops_pruned = n_seqs * seq_len * head_dim * h_q * 2  # 1 x L per readout
    print(f"device={device} dtype={dtype} hidden={hidden} H_q={h_q} H_kv={h_kv} d={head_dim}")
    print(f"sequences={n_seqs} x len={seq_len} (total {total} tokens), readouts={n_seqs}")
    print(f"full  layer forward : {full_ms:9.3f} ms")
    print(f"pruned layer forward: {pruned_ms:9.3f} ms  -> speedup {full_ms / pruned_ms:7.1f}x")
    print(
        f"attention FLOPs: {attn_flops_full / 1e9:8.2f} G -> {attn_flops_pruned / 1e6:8.2f} M "
        f"({attn_flops_full / attn_flops_pruned:.0f}x reduction, O(L^2)->O(L))"
    )
    print(
        f"token accounting  : zone1(KV-only)={cost['zone1_tokens']:.0f} "
        f"zone2(full)={cost['zone2_tokens']:.0f} zone3(skipped)={cost['zone3_tokens']:.0f}; "
        f"estimated layer FLOPs {cost['estimated_speedup']:.1f}x reduction"
    )
    print(f"max |pruned - full| at readout rows: {err:.3e}")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "device": device, "dtype": str(dtype), "hidden": hidden,
            "seqs": n_seqs, "seq_len": seq_len,
            "full_ms": full_ms, "pruned_ms": pruned_ms,
            "speedup": full_ms / pruned_ms,
            "attn_flops_full": attn_flops_full, "attn_flops_pruned": attn_flops_pruned,
            "readout_max_err": err, **cost,
        }, indent=2))
        print(f"Wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
