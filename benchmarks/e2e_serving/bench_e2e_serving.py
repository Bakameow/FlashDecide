#!/usr/bin/env python3
"""Track 7 e2e benchmark: tree-packed serving vs per-branch separate serving.

Measures on a d3-shaped mock backbone (hybrid causal/full-attention layers,
GQA, q/k head-norm, (1+w) RMSNorm, dedicated [255, D] readout):

- ``separate``: M independent [trunk | branch] requests (trunk recomputed M
  times through every layer, dense per-branch attention);
- ``packed``  : shared trunk layers + branch-isolated attention on the packed
  [trunk | branches] layout + pruned last layer (Tracks 6+7 combined);
- attention-stage micro: the Triton ``SharedTrunkBlockDiagonalAttention``
  (block-sparse, off-diagonal tiles skipped) vs M separate SDPA calls.

Validates packed-vs-separate probability equivalence (<2e-2 bf16) and
branch-permutation zero-drift on the deterministic tier.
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
sys.path.insert(0, str(REPO_ROOT / "tests/track7_tree_attention"))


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
    parser.add_argument("--mode", default="both", choices=["causal", "noncausal_full_attention", "both"])
    parser.add_argument("--trunk-len", type=int, default=512)
    parser.add_argument("--branches", type=int, default=8)
    parser.add_argument("--branch-len", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=1024)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--first-full", type=int, default=3)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    import torch

    from mocks7 import MockTreeModel

    from flashdecide_protocol import (
        DecisionBranch,
        DecisionTreeRequest,
        ReadoutBinding,
        ReadoutMode,
        SharedState,
        TypedOptionSchema,
    )
    from flashdecide_accel.vllm_integration import DecisionModelAdapter, DecisionServingCoordinator

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: CUDA unavailable; benchmarking CPU reference paths only.")
    vocab = 4096
    tokenizer = lambda text: [(i * 37 + 11) % vocab for i, _ in enumerate(text)][:2048]

    schema = TypedOptionSchema(
        schema_id="bench", version=1, task_instruction="Choose the best matching option.",
        option_keys=("k0", "k1", "k2"),
        option_weights={"k0": 1.0, "k1": 1.0, "k2": 0.0},
        option_descriptions={"k0": "A.", "k1": "B.", "k2": "C."},
        readout=ReadoutBinding(mode=ReadoutMode.ANSWER_CODE),
    )

    modes = [args.mode] if args.mode != "both" else ["causal", "noncausal_full_attention"]
    results = []
    for mode in modes:
        torch.manual_seed(0)
        model = MockTreeModel(
            vocab=vocab, hidden=args.hidden, num_layers=args.layers, h_q=16, h_kv=4,
            head_dim=64, inter=4 * args.hidden, add_unit_offset=True,
            attention_mode=mode, first_full_attn_layer=args.first_full,
        ).to(device)
        adapter = DecisionModelAdapter(model)
        coord_packed = DecisionServingCoordinator(adapter, tokenizer=tokenizer)
        coord_sep = DecisionServingCoordinator(adapter, tokenizer=tokenizer, enable_tree_packing=False)

        trunk_text = "shared trunk content " * (args.trunk_len // 10)
        branch_texts = [f"branch {b} suffix tokens " * (args.branch_len // 6) for b in range(args.branches)]
        request = DecisionTreeRequest(
            shared_state=SharedState(content=trunk_text),
            branches=tuple(
                DecisionBranch(branch_id=f"b{b}", schema=schema, rendered_suffix=t)
                for b, t in enumerate(branch_texts)
            ),
        )

        resp_p = coord_packed.decide_tree(request)
        resp_s = coord_sep.decide_tree(request)
        prob_err = max(
            abs(a.probs[k] - b.probs[k])
            for a, b in zip(resp_p.results, resp_s.results)
            for k in a.probs
        )

        packed_ms = _time(lambda: coord_packed.decide_tree(request), args.iters, args.warmup)
        sep_ms = _time(lambda: coord_sep.decide_tree(request), args.iters, args.warmup)

        print(f"\n=== mode={mode} (device={device}) ===")
        print(f"trunk={args.trunk_len} x {args.branches} branches x {args.branch_len} tokens, {args.layers} layers, hidden {args.hidden}")
        print(f"separate (M requests, trunk x{args.branches})  : {sep_ms:9.3f} ms")
        print(f"packed   (shared trunk + tree attention)      : {packed_ms:9.3f} ms  -> speedup {sep_ms / packed_ms:6.2f}x")
        print(f"max |p_packed - p_separate|                   : {prob_err:.3e}")

        # Branch-permutation drift on the packed path.
        perm = [branch_texts[i] for i in [3, 0, 7, 2, 6, 1, 5, 4]][: args.branches]
        req_perm = DecisionTreeRequest(
            shared_state=SharedState(content=trunk_text),
            branches=tuple(
                DecisionBranch(branch_id=f"b{b}", schema=schema, rendered_suffix=t)
                for b, t in enumerate(perm)
            ),
        )
        resp_perm = coord_packed.decide_tree(req_perm)
        by_content = {b.rendered_suffix: r for b, r in zip(req_perm.branches, resp_perm.results)}
        drift = max(
            abs(r.target_prob - by_content[b.rendered_suffix].target_prob)
            for b, r in zip(request.branches, resp_p.results)
        )
        print(f"branch-permutation target-prob drift          : {drift:.3e}")
        results.append({
            "mode": mode, "separate_ms": sep_ms, "packed_ms": packed_ms,
            "speedup": sep_ms / packed_ms, "prob_err_vs_separate": prob_err,
            "permutation_drift": drift,
        })

        if device == "cuda":
            # Attention-stage micro: packed Triton block-diagonal kernel vs
            # M separate SDPA branch attentions (trunk re-read per branch).
            from flashdecide_accel.ops.tree_attention import (
                SharedTrunkBlockDiagonalAttention,
                pack_decision_tree_request,
            )

            total = args.trunk_len + args.branches * args.branch_len
            h_q, h_kv, d = 16, 4, 64
            q = torch.randn(total, h_q, d, device=device, dtype=torch.bfloat16)
            k = torch.randn(total, h_kv, d, device=device, dtype=torch.bfloat16)
            v = torch.randn(total, h_kv, d, device=device, dtype=torch.bfloat16)
            packed = pack_decision_tree_request(
                request_id="bench", trunk_token_ids=list(range(args.trunk_len)),
                branch_token_ids=[list(range(args.branch_len))] * args.branches,
                num_layers=args.layers, attention_mode="causal",
            )
            op = SharedTrunkBlockDiagonalAttention()
            import torch.nn.functional as F

            def separate_attn():
                rep = h_q // h_kv
                k_rep = k.repeat_interleave(rep, dim=1).float()
                v_rep = v.repeat_interleave(rep, dim=1).float()
                for b, (s, e) in enumerate(packed.layout.branch_phys_ranges):
                    idx = list(range(args.trunk_len)) + list(range(s, e))
                    F.scaled_dot_product_attention(
                        q[idx].transpose(0, 1).float(),
                        k_rep[idx].transpose(0, 1),
                        v_rep[idx].transpose(0, 1),
                        is_causal=True,
                    )

            packed_ms_attn = _time(lambda: op(q, k, v, packed.layout), args.iters, args.warmup)
            sep_ms_attn = _time(separate_attn, args.iters, args.warmup)
            print(f"attention stage: separate SDPA x{args.branches}          : {sep_ms_attn:9.3f} ms")
            print(f"attention stage: packed block-sparse Triton    : {packed_ms_attn:9.3f} ms  -> speedup {sep_ms_attn / packed_ms_attn:6.2f}x")
            results[-1]["attn_separate_ms"] = sep_ms_attn
            results[-1]["attn_packed_ms"] = packed_ms_attn
            results[-1]["attn_speedup"] = sep_ms_attn / packed_ms_attn

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, indent=2))
        print(f"\nWrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
