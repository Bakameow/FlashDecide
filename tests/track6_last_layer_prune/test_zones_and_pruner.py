"""Track 6 acceptance tests (zones + pruner + sparse attention).

Verifies (per docs/AGENT_TASKS.md Track 6):
- exact mathematical equivalence on two distinct mini architectures (MHA and
  GQA ``H_q=8, H_kv=2``): pruned last-layer output at ``readout_flat_indices``
  matches the unpruned full-sequence forward within ``1e-6`` (fp32) /
  ``1e-3`` (bf16);
- Prefix-Cache invariance: KV written during the pruned forward matches the
  unpruned layer K/V bit-for-bit;
- mixed batches: autoregressive tokens (marked as readouts) keep full
  compute and identical outputs; Zone-3 trailing tokens are fully skipped;
- the Triton sparse-query kernel matches the PyTorch reference on CUDA.
"""

from __future__ import annotations

import unittest

try:
    import torch

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False

if HAS_TORCH:
    from flashdecide_accel import PruningZone
    from flashdecide_accel.ops.last_layer_prune import (
        FlatKVCache,
        LastLayerReadoutPruner,
        classify_last_layer_zones,
        estimate_last_layer_cost,
        expand_cacheable_blocks,
        reference_sparse_query_attention,
    )
    from flashdecide_accel.ops.last_layer_prune.sparse_query_attn import (
        TRITON_AVAILABLE,
    )
    try:
        from .mocks import MockDecoderLayer
    except ImportError:  # direct module execution from inside the directory
        from mocks import MockDecoderLayer

CUDA_AVAILABLE = HAS_TORCH and torch.cuda.is_available()


@unittest.skipUnless(HAS_TORCH, "torch is required for pruning tests")
class TestZoneClassification(unittest.TestCase):
    def test_causal_zones_single_sequence(self) -> None:
        plan = classify_last_layer_zones(
            total_tokens=20, cu_seqlens=[0, 20], readout_flat_indices=[19]
        )
        self.assertEqual(plan.zone2_indices, (19,))
        self.assertEqual(plan.zone1_indices, tuple(range(19)))
        self.assertEqual(plan.zone3_indices, ())

    def test_causal_zones_trailing_tokens_and_cache_blocks(self) -> None:
        # Two sequences: [0, 12) with readout at 5 (trailing 6..11) and
        # [12, 30) with readout at 29; kv_keep adds block-aligned cache tokens.
        keep = expand_cacheable_blocks([0, 12, 30], cacheable_prefix_lengths=[0, 16], block_size=8)
        self.assertEqual(keep, tuple(range(12, 28)))
        plan = classify_last_layer_zones(
            total_tokens=30, cu_seqlens=[0, 12, 30],
            readout_flat_indices=[5, 29], kv_keep_flat_indices=keep,
        )
        self.assertEqual(plan.zone2_indices, (5, 29))
        # Seq 0: 0..4 visible, 6..11 trailing; seq 1: 12..28 visible-or-cacheable.
        self.assertEqual(
            plan.zone_of_token[0:5],
            (PruningZone.VISIBLE_OR_CACHEABLE_CONTEXT,) * 5,
        )
        self.assertEqual(
            plan.zone_of_token[6:12],
            (PruningZone.TRAILING_REDUNDANT,) * 6,
        )
        self.assertEqual(
            plan.zone_of_token[12:29],
            (PruningZone.VISIBLE_OR_CACHEABLE_CONTEXT,) * 17,
        )
        self.assertEqual(plan.kv_compute_indices, tuple(range(0, 6)) + tuple(range(12, 30)))

    def test_bidirectional_mode_keeps_whole_sequence(self) -> None:
        plan = classify_last_layer_zones(
            total_tokens=10, cu_seqlens=[0, 10], readout_flat_indices=[9],
            bidirectional_readout=True,
        )
        self.assertEqual(plan.zone1_indices, tuple(range(9)))
        self.assertEqual(plan.zone3_indices, ())

    def test_readoutless_sequence_is_all_zone3(self) -> None:
        plan = classify_last_layer_zones(
            total_tokens=12, cu_seqlens=[0, 6, 12], readout_flat_indices=[5]
        )
        self.assertEqual(plan.zone3_indices, tuple(range(6, 12)))

    def test_cost_estimate(self) -> None:
        plan = classify_last_layer_zones(
            total_tokens=1000, cu_seqlens=[0, 1000], readout_flat_indices=[999]
        )
        cost = estimate_last_layer_cost(plan, hidden=2560)
        self.assertAlmostEqual(cost["zone1_tokens"], 999.0)
        self.assertAlmostEqual(cost["zone2_tokens"], 1.0)
        self.assertGreater(cost["estimated_speedup"], 4.5)  # ~ (10*1000)/(2*999+10)


def _build_layer(variant: str, hidden: int = 64, seed: int = 0) -> "torch.nn.Module":
    torch.manual_seed(seed)
    if variant == "mha":
        return MockDecoderLayer(hidden, num_q_heads=8, num_kv_heads=8, head_dim=8)
    if variant == "gqa":
        return MockDecoderLayer(hidden, num_q_heads=8, num_kv_heads=2, head_dim=8)
    if variant == "d3_style":
        # GQA + q/k head-norm + sigmoid output gate + (1 + w) RMSNorm.
        return MockDecoderLayer(
            hidden, num_q_heads=8, num_kv_heads=2, head_dim=8,
            add_unit_offset=True, gated=True, qk_norm=True,
        )
    raise ValueError(variant)


def _run_equivalence(self, variant: str, dtype: torch.dtype, device: str, tol: float) -> None:
    torch.manual_seed(1234)
    layer = _build_layer(variant).to(device=device, dtype=dtype)
    total = 40
    cu = [0, 17, 40]
    readouts = [16, 39]  # readout = last token of each sequence (d3 pooling="last")
    h = torch.randn(total, 64, device=device, dtype=dtype)
    pos = torch.tensor(list(range(17)) + list(range(23)), device=device)

    full, _, _ = layer.forward_with_states(h, pos, bidirectional=False)
    plan = classify_last_layer_zones(
        total_tokens=total, cu_seqlens=cu, readout_flat_indices=readouts
    )
    pruned = LastLayerReadoutPruner(use_triton=False).forward_pruned(
        layer, h, plan, position_ids=pos,
        norm_add_unit_offset=variant == "d3_style",
    )
    for r in readouts:
        err = float((pruned[r].float() - full[r].float()).abs().max())
        self.assertLess(err, tol, f"{variant}/{dtype}/{device} readout {r}: {err}")


@unittest.skipUnless(HAS_TORCH, "torch is required for pruning tests")
class TestPrunerEquivalence(unittest.TestCase):
    def _both_devices(self, variant: str, dtype: torch.dtype, tol: float, cuda_tol: float) -> None:
        _run_equivalence(self, variant, dtype, "cpu", tol)
        if CUDA_AVAILABLE:
            _run_equivalence(self, variant, dtype, "cuda", cuda_tol)

    def test_mha_fp32(self) -> None:
        self._both_devices("mha", torch.float32, 1e-6, 1e-5)

    def test_gqa_fp32(self) -> None:
        self._both_devices("gqa", torch.float32, 1e-6, 1e-5)

    def test_d3_style_gated_qk_norm_fp32(self) -> None:
        self._both_devices("d3_style", torch.float32, 1e-6, 1e-5)

    def test_mha_bf16(self) -> None:
        self._both_devices("mha", torch.bfloat16, 1e-3, 1e-2)

    def test_bidirectional_readout_last_token(self) -> None:
        # noncausal_full_attention: layer attends bidirectionally; readouts are
        # final tokens so the pruned KV-only zone covers the whole sequence.
        torch.manual_seed(7)
        layer = _build_layer("gqa", seed=7)
        total = 24
        h = torch.randn(total, 64)
        pos = torch.tensor(list(range(total)))
        full, _, _ = layer.forward_with_states(h, pos, bidirectional=True)
        plan = classify_last_layer_zones(
            total_tokens=total, cu_seqlens=[0, total], readout_flat_indices=[total - 1],
            bidirectional_readout=True,
        )
        self.assertEqual(plan.zone3_indices, ())
        pruned = LastLayerReadoutPruner(use_triton=False).forward_pruned(
            layer, h, plan, position_ids=pos, bidirectional=True
        )
        self.assertLess(float((pruned[-1] - full[-1]).abs().max()), 1e-6)

    def test_kv_cache_bit_for_bit_and_zone3_untouched(self) -> None:
        torch.manual_seed(11)
        layer = _build_layer("gqa", seed=11)
        total = 30
        h = torch.randn(total, 64)
        pos = torch.tensor(list(range(6)) + list(range(24)))  # seqs [0,6) & [6,30)
        readouts = [5, 20]  # second sequence has trailing tokens 21..29
        full, k_full, v_full = layer.forward_with_states(h, pos, bidirectional=False)
        plan = classify_last_layer_zones(
            total_tokens=total, cu_seqlens=[0, 6, 30], readout_flat_indices=readouts
        )
        self.assertEqual(plan.zone3_indices, tuple(range(21, 30)))
        cache = FlatKVCache(total, layer.self_attn.num_kv_heads, layer.self_attn.head_dim)
        pruner = LastLayerReadoutPruner(use_triton=False)
        pruned = pruner.forward_pruned(layer, h, plan, position_ids=pos, kv_cache=cache)

        computed = plan.kv_compute_indices
        self.assertTrue(torch.equal(cache.k_cache[list(computed)], k_full[list(computed)]))
        self.assertTrue(torch.equal(cache.v_cache[list(computed)], v_full[list(computed)]))
        # Zone-3 rows were never written (still zero).
        self.assertTrue(torch.all(cache.k_cache[list(plan.zone3_indices)] == 0))
        self.assertLess(float((pruned[readouts[1]] - full[readouts[1]]).abs().max()), 1e-6)

    def test_mixed_batch_autoregressive_token_untouched(self) -> None:
        # Decision prefill [0, 12) with readout at 11; decode sequence [12, 14)
        # whose CURRENT token 13 is marked as a readout (its hidden feeds the
        # next-token logits); the decision token logits stay untouched.
        torch.manual_seed(13)
        layer = _build_layer("mha", seed=13)
        h = torch.randn(14, 64)
        pos = torch.tensor(list(range(12)) + [0, 1])
        full, _, _ = layer.forward_with_states(h, pos, bidirectional=False)
        plan = classify_last_layer_zones(
            total_tokens=14, cu_seqlens=[0, 12, 14], readout_flat_indices=[11, 13]
        )
        # Decode sequence keeps its context KV (Zone 1) + full compute at 13.
        self.assertIn(12, plan.zone1_indices)
        self.assertIn(13, plan.zone2_indices)
        pruned = LastLayerReadoutPruner(use_triton=False).forward_pruned(
            layer, h, plan, position_ids=pos
        )
        for r in (11, 13):
            self.assertLess(float((pruned[r] - full[r]).abs().max()), 1e-6)


@unittest.skipUnless(HAS_TORCH, "torch is required for pruning tests")
class TestSparseQueryAttention(unittest.TestCase):
    def test_reference_gqa_matches_dense(self) -> None:
        torch.manual_seed(21)
        total, h_q, h_kv, d = 33, 8, 2, 16
        q = torch.randn(3, h_q, d)
        k = torch.randn(total, h_kv, d)
        v = torch.randn(total, h_kv, d)
        readouts = [10, 32, 5]
        cu = [0, 15, 33]
        out = reference_sparse_query_attention(q, k, v, readouts, cu)

        # Dense oracle: causal mask per readout.
        rep = h_q // h_kv
        k_rep = k.repeat_interleave(rep, dim=1)
        v_rep = v.repeat_interleave(rep, dim=1)
        for i, r in enumerate(readouts):
            seq_start = next(a for a, b in zip(cu, cu[1:]) if a <= r < b)
            keys = k_rep[seq_start : r + 1].float().transpose(0, 1)
            vals = v_rep[seq_start : r + 1].float().transpose(0, 1)
            scores = torch.einsum("hd,hld->hl", q[i].float(), keys) / d**0.5
            probs = torch.softmax(scores, dim=-1)
            dense = torch.einsum("hl,hld->hd", probs, vals)
            self.assertTrue(torch.allclose(out[i].float(), dense, atol=1e-6))

    def test_bidirectional_vis_ends_at_r_max(self) -> None:
        torch.manual_seed(23)
        total, h_q, h_kv, d = 20, 4, 4, 8
        q = torch.randn(2, h_q, d)
        k = torch.randn(total, h_kv, d)
        v = torch.randn(total, h_kv, d)
        readouts = [7, 19]
        cu = [0, 20]
        out = reference_sparse_query_attention(
            q, k, v, readouts, cu, bidirectional=True
        )
        rep = 1
        k_rep, v_rep = k, v
        for i, r in enumerate(readouts):
            vis_end = 19 + 1  # r_max of the sequence
            keys = k_rep[:vis_end].float().transpose(0, 1)
            vals = v_rep[:vis_end].float().transpose(0, 1)
            scores = torch.einsum("hd,hld->hl", q[i].float(), keys) / d**0.5
            probs = torch.softmax(scores, dim=-1)
            dense = torch.einsum("hl,hld->hd", probs, vals)
            self.assertTrue(torch.allclose(out[i].float(), dense, atol=1e-6))

    @unittest.skipUnless(CUDA_AVAILABLE and TRITON_AVAILABLE, "requires CUDA + Triton")
    def test_triton_kernel_matches_reference(self) -> None:
        from flashdecide_accel.ops.last_layer_prune import (
            SparseQueryGatherAttention,
            prepare_sparse_query_bounds,
        )

        torch.manual_seed(29)
        device = "cuda"
        total, h_q, h_kv, d = 257, 8, 2, 64
        readouts = [50, 128, 256, 33, 200]
        q = torch.randn(len(readouts), h_q, d, device=device)
        k = torch.randn(total, h_kv, d, device=device)
        v = torch.randn(total, h_kv, d, device=device)
        cu = [0, 90, 200, 257]
        op = SparseQueryGatherAttention(use_triton=True)
        for bidirectional in (False, True):
            ref = reference_sparse_query_attention(
                q, k, v, readouts, cu, bidirectional=bidirectional
            )
            tri = op(q, k, v, readouts, cu, bidirectional=bidirectional)
            self.assertLess(float((tri.float() - ref.float()).abs().max()), 1e-5)

            # Verify 100% CUDAGraph capture & replay with precomputed_vis_bounds
            bounds = prepare_sparse_query_bounds(
                readouts, cu, total, bidirectional=bidirectional, device=device
            )
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                _ = op(q, k, v, precomputed_vis_bounds=bounds)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                tri_g = op(q, k, v, precomputed_vis_bounds=bounds)
            g.replay()
            self.assertLess(float((tri_g.float() - ref.float()).abs().max()), 1e-5)


if __name__ == "__main__":
    unittest.main()
