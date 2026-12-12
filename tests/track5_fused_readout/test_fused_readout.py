"""Track 5 acceptance tests: FusedOptionReadout & OptionSpanReadout.

Verifies (per docs/AGENT_TASKS.md Track 5):
- numerical equivalence against the full-vocab ``[N, V]`` RMSNorm + MatMul +
  index-slice + temperature softmax path: ``max |p_fused - p_full| < 1e-6``
  (fp32) and ``< 1e-3`` (bf16/fp16) across ``|C| in {2, 3, 8}`` with ``-1``
  padding;
- ``(1 + weight)`` vs plain ``weight`` RMSNorm parameterization;
- temperature semantics (probs use ``z/T``, raw_logits are pre-temperature);
- padding slots carry ``0.0`` prob / ``-inf`` logit and rows sum to 1;
- the Triton kernel matches the reference on CUDA nodes;
- the CPU suite runs cleanly via the PyTorch reference when Triton/CUDA are
  absent (auto-fallback), and everything skips gracefully without torch.
"""

from __future__ import annotations

import unittest

try:
    import torch
    from torch import Tensor

    HAS_TORCH = True
except ImportError:  # pragma: no cover - CPU CI without torch
    HAS_TORCH = False

if HAS_TORCH:
    from flashdecide_accel.ops.fused_readout import (
        FusedOptionReadoutOp,
        FusedSpanPoolReadoutOp,
        TRITON_AVAILABLE,
        build_padded_span_tensors,
        full_vocab_readout_baseline,
        reference_fused_option_readout,
        reference_rmsnorm,
        reference_span_pool_readout,
        tp_hidden_sharded_option_readout,
        tp_vocab_sharded_option_readout,
    )

CUDA_AVAILABLE = HAS_TORCH and torch.cuda.is_available()


def _make_case(n_readout: int, n_opts: int, dim: int, rows: int, seed: int, dtype: torch.dtype):
    """Deterministic test tensors with unit-scale logits (fp32-tight tolerances)."""
    gen = torch.Generator().manual_seed(seed)
    hidden = torch.randn(n_readout, dim, generator=gen, dtype=torch.float32)
    hidden = (hidden / dim**0.5).to(dtype)  # keep dot magnitudes ~O(1)
    weight = (torch.randn(rows, dim, generator=gen) / dim**0.5).to(dtype)
    norm_w = (torch.randn(dim, generator=gen) * 0.02 + 1.0).to(dtype)
    ids = torch.randint(0, rows, (n_readout, n_opts), generator=gen)
    # Deterministic -1 padding on the last slot of even rows.
    for n in range(n_readout):
        if n % 2 == 1:
            ids[n, n_opts - 1] = -1
    temps = 0.5 + torch.rand(n_readout, generator=gen)
    return hidden, ids, weight, norm_w, temps


@unittest.skipUnless(HAS_TORCH, "torch is required for fused readout tests")
class TestFusedOptionReadoutEquivalence(unittest.TestCase):
    def _check_equivalence(self, dtype: torch.dtype, tol: float) -> None:
        for device in (["cpu"] + (["cuda"] if CUDA_AVAILABLE else [])):
            for n_opts in (2, 3, 8):
                hidden, ids, weight, norm_w, temps = _make_case(
                    n_readout=13, n_opts=n_opts, dim=256, rows=4096, seed=1000 + n_opts, dtype=torch.float32
                )
                hidden, ids = hidden.to(device), ids.to(device)
                weight, norm_w = weight.to(device), norm_w.to(device)
                temps = temps.to(device)
                hidden_d, weight_d = hidden.to(dtype), weight.to(dtype)
                norm_d = norm_w.to(dtype)

                for add_offset in (False, True):
                    probs_f, logits_f = reference_fused_option_readout(
                        hidden_d, ids, weight_d, norm_d,
                        norm_add_unit_offset=add_offset, temperatures=temps,
                    )
                    probs_full, logits_full = full_vocab_readout_baseline(
                        hidden_d, ids, weight_d, norm_d,
                        norm_add_unit_offset=add_offset, temperatures=temps,
                    )
                    self.assertLess(float((probs_f - probs_full).abs().max()), tol)
                    # Logit-level agreement (gathered-row dot vs full GEMM column):
                    # same fp32 math, different BLAS reduction orders.
                    logit_tol = 1e-5 if dtype == torch.float32 else 1e-2
                    self.assertLess(
                        float((logits_f[valid_mask] - logits_full[valid_mask]).abs().max())
                        if (valid_mask := (ids >= 0)).any()
                        else 0.0,
                        logit_tol,
                    )
                    # Invariants: valid softmax rows; padding zeroed.
                    valid = ids >= 0
                    sums = probs_f.sum(-1)
                    self.assertTrue(torch.allclose(sums, torch.ones_like(sums), atol=1e-6))
                    self.assertTrue(torch.all(probs_f[~valid] == 0.0))
                    self.assertTrue(torch.all(logits_f[~valid] == float("-inf")))

    def test_fp32_equivalence_below_1e_6(self) -> None:
        self._check_equivalence(torch.float32, 1e-6)

    def test_bf16_equivalence_below_1e_3(self) -> None:
        self._check_equivalence(torch.bfloat16, 1e-3)

    def test_fp16_equivalence_below_1e_3(self) -> None:
        self._check_equivalence(torch.float16, 1e-3)

    def test_rmsnorm_unit_offset_parameterization(self) -> None:
        x = torch.randn(7, 64)
        w = torch.randn(64)
        y_std = reference_rmsnorm(x, w, eps=1e-6, add_unit_offset=False)
        y_d3 = reference_rmsnorm(x, w, eps=1e-6, add_unit_offset=True)
        inv_rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        rms = x * inv_rms
        self.assertTrue(torch.allclose(y_std, rms * w, atol=1e-6))
        self.assertTrue(torch.allclose(y_d3, rms * (1.0 + w), atol=1e-6))

    def test_temperature_semantics_and_raw_logits(self) -> None:
        hidden, ids, weight, norm_w, _ = _make_case(5, 3, 128, 512, 7, torch.float32)
        temps = torch.full((5,), 2.0)
        probs, logits = reference_fused_option_readout(
            hidden, ids, weight, norm_w, temperatures=temps
        )
        probs_t1, _ = reference_fused_option_readout(
            hidden, ids, weight, norm_w, temperatures=1.0
        )
        # probs == softmax(raw_logits / T): recompute manually from raw_logits.
        scaled = logits / temps.reshape(-1, 1)
        manual = torch.softmax(scaled.masked_fill(ids < 0, float("-inf")), dim=-1)
        self.assertTrue(torch.allclose(probs, manual, atol=1e-6))
        # Higher temperature flattens the distribution (entropy increases).
        entropy_t2 = -(probs.clamp_min(1e-12).log() * probs).sum(-1)
        entropy_t1 = -(probs_t1.clamp_min(1e-12).log() * probs_t1).sum(-1)
        self.assertTrue(torch.all(entropy_t2 >= entropy_t1 - 1e-6))

    def test_option_count_two_through_eight_and_d3_row_convention(self) -> None:
        # d3 readout.safetensors convention: option_token_ids == arange(|C|) into [255, D].
        gen = torch.Generator().manual_seed(42)
        dim, rows = 128, 255
        for n_opts in (2, 3, 4, 5, 8):
            hidden = (torch.randn(4, dim, generator=gen) / dim**0.5).bfloat16()
            weight = (torch.randn(rows, dim, generator=gen) / dim**0.5).bfloat16()
            norm_w = torch.ones(dim).bfloat16()
            ids = torch.arange(n_opts).reshape(1, n_opts).expand(4, n_opts).contiguous()
            probs, logits = reference_fused_option_readout(
                hidden, ids, weight, norm_w, norm_add_unit_offset=True
            )
            probs_full, _ = full_vocab_readout_baseline(
                hidden, ids, weight, norm_w, norm_add_unit_offset=True
            )
            self.assertLess(float((probs - probs_full).abs().max()), 1e-3)


@unittest.skipUnless(HAS_TORCH, "torch is required for fused readout tests")
class TestSpanPoolReadout(unittest.TestCase):
    def test_reference_span_pool_matches_manual(self) -> None:
        gen = torch.Generator().manual_seed(11)
        total, dim, n, c_max = 40, 64, 3, 3
        hidden = torch.randn(total, dim, generator=gen)
        weight = torch.randn(c_max + 1, dim, generator=gen)
        norm_w = torch.randn(dim, generator=gen)
        spans = [
            [(0, 4), (5, 9), None],        # readout 0: one padded option
            [(9, 20), (20, 33), (33, 40)],  # readout 1: full
            [(2, 2 + 15), None, None],      # readout 2
        ]
        bounds, rows, c_out = build_padded_span_tensors(spans)
        self.assertEqual(c_out, 3)
        self.assertEqual(bounds.shape, (3, 3, 2))
        self.assertTrue(torch.all(bounds[0, 2] == -1))

        temps = torch.tensor([1.0, 1.5, 0.8])
        probs, logits = reference_span_pool_readout(
            hidden, bounds, rows, weight, norm_w, temperatures=temps, pooling="mean"
        )
        # Manual oracle for readout 1, option 2 (span (33, 40), row id 2).
        xn = reference_rmsnorm(hidden, norm_w)
        pooled = xn[33:40].mean(0)
        expected = torch.dot(pooled, weight[2])
        self.assertAlmostEqual(float(logits[1, 2]), float(expected), places=5)
        manual = torch.softmax(
            (logits / temps.reshape(-1, 1)).masked_fill(
                (bounds[..., 0] < 0) | (bounds[..., 1] <= bounds[..., 0]), float("-inf")
            ), dim=-1
        )
        self.assertTrue(torch.allclose(probs, manual, atol=1e-6))
        # Padded slots.
        self.assertEqual(float(probs[0, 2]), 0.0)
        self.assertEqual(float(logits[0, 2]), float("-inf"))

    def test_sum_pooling_variant(self) -> None:
        gen = torch.Generator().manual_seed(13)
        hidden = torch.randn(20, 32, generator=gen)
        weight = torch.randn(3, 32, generator=gen)
        norm_w = torch.randn(32, generator=gen)
        spans = [[(0, 5), (5, 12), (12, 20)]]
        bounds, rows, _ = build_padded_span_tensors(spans)
        _, logits_mean = reference_span_pool_readout(hidden, bounds, rows, weight, norm_w)
        _, logits_sum = reference_span_pool_readout(
            hidden, bounds, rows, weight, norm_w, pooling="sum"
        )
        lens = torch.tensor([5.0, 7.0, 8.0])
        ratio = logits_sum[0] / logits_mean[0]
        self.assertTrue(torch.allclose(ratio, lens, rtol=1e-4))


@unittest.skipUnless(HAS_TORCH, "torch is required for fused readout tests")
class TestOpDispatch(unittest.TestCase):
    def test_auto_fallback_on_cpu_and_native_forced(self) -> None:
        op = FusedOptionReadoutOp()
        hidden, ids, weight, norm_w, temps = _make_case(6, 3, 96, 1024, 21, torch.float32)
        probs_auto, logits_auto = op(hidden, ids, weight, norm_w, temperatures=temps)
        probs_ref, logits_ref = op.forward_native(hidden, ids, weight, norm_w, temperatures=temps)
        self.assertTrue(torch.equal(probs_auto, probs_ref))
        self.assertTrue(torch.equal(logits_auto, logits_ref))

    def test_deterministic_repeat(self) -> None:
        hidden, ids, weight, norm_w, temps = _make_case(4, 8, 64, 256, 5, torch.float32)
        op = FusedOptionReadoutOp(use_triton=False)
        a = op(hidden, ids, weight, norm_w, temperatures=temps)
        b = op(hidden, ids, weight, norm_w, temperatures=temps)
        self.assertTrue(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))

    def test_prenormed_none_norm_weight(self) -> None:
        hidden, ids, weight, norm_w, temps = _make_case(8, 4, 128, 512, 91, torch.float32)
        x_norm = reference_rmsnorm(hidden, norm_w, add_unit_offset=True)
        op = FusedOptionReadoutOp(use_triton=False)
        p_fused, l_fused = op(hidden, ids, weight, norm_w, norm_add_unit_offset=True, temperatures=temps)
        p_pre, l_pre = op(x_norm, ids, weight, None, temperatures=temps)
        self.assertLess(float((p_fused - p_pre).abs().max()), 1e-6)
        valid = ids >= 0
        self.assertLess(float((l_fused[valid] - l_pre[valid]).abs().max()), 1e-5)

    def test_tp_vocab_and_hidden_sharding_tp2_tp4(self) -> None:
        hidden, ids, weight, norm_w, temps = _make_case(10, 5, 128, 1024, 99, torch.float32)
        p_single, l_single = reference_fused_option_readout(
            hidden, ids, weight, norm_w, norm_add_unit_offset=True, temperatures=temps
        )
        valid = ids >= 0
        for tp_size in (2, 4):
            # 1. Vocab-sharded TP simulation
            v_chunk = weight.shape[0] // tp_size
            partial_logits: list[Tensor] = []
            # Collect per-rank partial logits via simulated all_reduce
            rank_partials: list[Tensor] = []
            for rank in range(tp_size):
                v_start = rank * v_chunk
                v_end = v_start + v_chunk
                w_shard = weight[v_start:v_end]
                in_shard = (ids >= v_start) & (ids < v_end)
                local_ids = torch.where(in_shard, ids - v_start, torch.full_like(ids, -1))
                _, loc_raw = reference_fused_option_readout(
                    hidden, local_ids, w_shard, norm_w, norm_add_unit_offset=True, temperatures=1.0
                )
                rank_partials.append(torch.where(in_shard, loc_raw, torch.zeros_like(loc_raw)))
            summed = sum(rank_partials)
            for rank in range(tp_size):
                v_start = rank * v_chunk
                v_end = v_start + v_chunk
                p_tp, l_tp = tp_vocab_sharded_option_readout(
                    hidden, ids, weight[v_start:v_end], norm_w,
                    vocab_start=v_start, vocab_end=v_end, total_vocab_size=weight.shape[0],
                    norm_add_unit_offset=True, temperatures=temps,
                    all_reduce_fn=lambda _t, s=summed: s,
                )
                self.assertLess(float((p_tp - p_single).abs().max()), 1e-6)
                self.assertLess(float((l_tp[valid] - l_single[valid]).abs().max()), 1e-5)

            # 2. Hidden-sharded TP simulation
            d_chunk = hidden.shape[1] // tp_size
            sq_sum_total = sum(
                hidden[:, r * d_chunk : (r + 1) * d_chunk].float().pow(2).sum(dim=-1, keepdim=True)
                for r in range(tp_size)
            )
            rstd = torch.rsqrt(sq_sum_total / float(hidden.shape[1]) + 1e-6)
            dot_partials = []
            safe_ids = ids.clamp(min=0)
            for r in range(tp_size):
                sl = slice(r * d_chunk, (r + 1) * d_chunk)
                x_s = (hidden[:, sl].float() * rstd) * (1.0 + norm_w[sl].float())
                w_s = weight[:, sl].float()[safe_ids.reshape(-1)].view(10, 5, d_chunk)
                dot_partials.append(torch.einsum("ncd,nd->nc", w_s, x_s))
            dot_sum = sum(dot_partials)
            calls = [sq_sum_total, dot_sum]
            idx_box = [0]

            def _mock_hidden_reduce(_t: Tensor) -> Tensor:
                res = calls[idx_box[0]]
                idx_box[0] += 1
                return res

            p_htp, l_htp = tp_hidden_sharded_option_readout(
                hidden[:, :d_chunk], ids, weight[:, :d_chunk], norm_w[:d_chunk],
                total_hidden_size=hidden.shape[1], norm_add_unit_offset=True,
                temperatures=temps, all_reduce_fn=_mock_hidden_reduce,
            )
            self.assertLess(float((p_htp - p_single).abs().max()), 1e-6)
            self.assertLess(float((l_htp[valid] - l_single[valid]).abs().max()), 1e-5)


@unittest.skipUnless(
    HAS_TORCH and CUDA_AVAILABLE and TRITON_AVAILABLE,
    "Triton kernels require a CUDA node",
)
class TestTritonKernels(unittest.TestCase):
    def test_triton_option_readout_matches_reference(self) -> None:
        from flashdecide_accel.ops.fused_readout import triton_fused_option_readout

        device = "cuda"
        torch.cuda.manual_seed_all(0)
        for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 1e-2)):
            for n_opts in (2, 3, 8):
                hidden, ids, weight, norm_w, temps = _make_case(
                    64, n_opts, 512, 8192, 3000 + n_opts, torch.float32
                )
                hidden, ids = hidden.to(device), ids.to(device)
                weight, norm_w, temps = weight.to(device), norm_w.to(device), temps.to(device)
                probs_ref, logits_ref = reference_fused_option_readout(
                    hidden.to(dtype), ids, weight.to(dtype), norm_w.to(dtype),
                    norm_add_unit_offset=True, temperatures=temps,
                )
                probs_t, logits_t = triton_fused_option_readout(
                    hidden.to(dtype), ids, weight.to(dtype), norm_w.to(dtype),
                    norm_add_unit_offset=True, temperatures=temps,
                )
                self.assertLess(float((probs_t - probs_ref).abs().max()), tol)
                valid = ids >= 0
                self.assertLess(float((logits_t[valid] - logits_ref[valid]).abs().max()), tol * 10)
                self.assertTrue(torch.all(probs_t[~valid] == 0.0))

    def test_triton_large_dim_d3_shapes(self) -> None:
        # d3-mini hidden 2560 / d3-flash 4096 with the [255, D] readout matrix.
        from flashdecide_accel.ops.fused_readout import triton_fused_option_readout

        device = "cuda"
        for dim in (2560, 4096):
            gen = torch.Generator().manual_seed(dim)
            hidden = (torch.randn(32, dim, generator=gen) / dim**0.5).bfloat16().to(device)
            weight = (torch.randn(255, dim, generator=gen) / dim**0.5).bfloat16().to(device)
            norm_w = (torch.randn(dim, generator=gen) * 0.02 + 1.0).bfloat16().to(device)
            ids = torch.arange(4, device=device).reshape(1, 4).expand(32, 4).contiguous()
            probs_ref, logits_ref = reference_fused_option_readout(
                hidden, ids, weight, norm_w, norm_add_unit_offset=True
            )
            probs_t, logits_t = triton_fused_option_readout(
                hidden, ids, weight, norm_w, norm_add_unit_offset=True
            )
            self.assertLess(float((probs_t - probs_ref).abs().max()), 1e-2)
            self.assertLess(float((logits_t - logits_ref).abs().max()), 5e-2)

    def test_triton_span_pool_matches_reference(self) -> None:
        from flashdecide_accel.ops.fused_readout import triton_span_pool_readout

        device = "cuda"
        gen = torch.Generator().manual_seed(77)
        total, dim = 320, 256
        hidden = torch.randn(total, dim, generator=gen).to(device)
        weight = torch.randn(5, dim, generator=gen).to(device)
        norm_w = torch.randn(dim, generator=gen).to(device)
        spans = [[(i * 16, i * 16 + 10), (i * 16 + 10, i * 16 + 16), None] for i in range(6)]
        bounds, rows, _ = build_padded_span_tensors(spans, device=device)
        temps = 0.7 + 0.5 * torch.rand(6, generator=gen).to(device)
        probs_ref, logits_ref = reference_span_pool_readout(
            hidden, bounds, rows, weight, norm_w, temperatures=temps
        )
        probs_t, logits_t = triton_span_pool_readout(
            hidden, bounds, rows, weight, norm_w, temperatures=temps
        )
        self.assertLess(float((probs_t - probs_ref).abs().max()), 1e-5)
        valid = bounds[..., 0] >= 0
        self.assertLess(float((logits_t[valid] - logits_ref[valid]).abs().max()), 1e-4)

    def test_dispatch_uses_triton_on_cuda(self) -> None:
        device = "cuda"
        op = FusedOptionReadoutOp()  # auto
        hidden, ids, weight, norm_w, temps = _make_case(16, 3, 1024, 4096, 9, torch.float32)
        tensors = [t.to(device) for t in (hidden, ids, weight, norm_w, temps)]
        probs, logits = op(*tensors[:4], temperatures=tensors[4])
        probs_ref, logits_ref = op.forward_native(*tensors[:4], temperatures=tensors[4])
        self.assertLess(float((probs - probs_ref).abs().max()), 1e-5)
        valid = tensors[1] >= 0
        self.assertLess(float((logits[valid] - logits_ref[valid]).abs().max()), 1e-4)

    def test_triton_cudagraph_and_extreme_low_temp_mask(self) -> None:
        device = "cuda"
        op = FusedOptionReadoutOp(use_triton=True)
        hidden, ids, weight, norm_w, _ = _make_case(8, 4, 2560, 255, 105, torch.bfloat16)
        hidden, ids = hidden.to(device), ids.to(device)
        weight, norm_w = weight.to(device), norm_w.to(device)
        tiny_temps = torch.full((8,), 1e-5, device=device, dtype=torch.float32)

        # Warmup on side stream before CUDAGraph capture
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            _ = op(hidden, ids, weight, norm_w, norm_add_unit_offset=True, temperatures=tiny_temps)
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            probs_g, logits_g = op(
                hidden, ids, weight, norm_w, norm_add_unit_offset=True, temperatures=tiny_temps
            )
        g.replay()
        probs_ref, _ = op.forward_native(
            hidden, ids, weight, norm_w, norm_add_unit_offset=True, temperatures=tiny_temps
        )
        self.assertTrue(torch.all(probs_g[ids < 0] == 0.0))
        self.assertTrue(torch.allclose(probs_g.sum(-1), torch.ones(8, device=device), atol=1e-5))
        self.assertLess(float((probs_g - probs_ref).abs().max()), 1e-3)


if __name__ == "__main__":
    unittest.main()
