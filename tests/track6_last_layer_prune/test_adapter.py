"""Track 6 acceptance tests: DecisionModelAdapter end-to-end.

Verifies that the adapter's pruned ``forward_decision`` (embed → N-1 standard
layers → pruned last layer → fused readout) is numerically identical to the
unpruned path on mock mini-transformers — MHA & GQA, causal &
``noncausal_full_attention`` (d3-style hybrid with ``first_full_attn_layer``),
dedicated ``[255, D]`` readout matrix vs ``lm_head`` — and that the frozen
``DecisionForwardMetadata`` sidecar is assembled correctly.
"""

from __future__ import annotations

import unittest

try:
    import torch

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False

if HAS_TORCH:
    try:
        # The adapter integrates Track 5's fused readout op; standalone
        # track-6 checkouts (without feat/track-5) skip these tests gracefully.
        from flashdecide_accel.vllm_integration import DecisionModelAdapter

        HAS_ADAPTER = True
    except ImportError:
        HAS_ADAPTER = False
    try:
        from .mocks import MockModel
    except ImportError:  # direct module execution from inside the directory
        from mocks import MockModel

CUDA_AVAILABLE = HAS_TORCH and torch.cuda.is_available()


def _run(self, device: str, mode: str, tol: float, use_triton: bool = False) -> None:
    torch.manual_seed(100 + len(mode))
    model = MockModel(
        vocab=99,
        hidden=64,
        num_layers=3,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=8,
        intermediate=128,
        add_unit_offset=(mode == "d3"),
        gated=(mode == "d3"),
        qk_norm=(mode == "d3"),
        attention_mode="noncausal_full_attention" if mode in ("d3", "noncausal") else "causal",
        first_full_attn_layer=2 if mode == "d3" else 1,
    ).to(device)
    gen = torch.Generator(device="cpu").manual_seed(5)
    seqs = [
        [int(torch.randint(0, 99, (1,), generator=gen).item()) for _ in range(L)]
        for L in (14, 9, 21)
    ]
    input_ids = torch.tensor([t for s in seqs for t in s], device=device)
    cu = [0, 14, 23, 44]
    readouts = [13, 22, 43]
    option_ids = torch.arange(4).reshape(1, 4).expand(3, 4).contiguous().to(device)
    temps = torch.tensor([1.0, 1.3, 0.8], device=device)

    adapter = DecisionModelAdapter(model, use_triton=use_triton)
    if mode == "d3":
        self.assertTrue(adapter.norm_add_unit_offset)
        self.assertTrue(adapter.dedicated_readout)
        self.assertEqual(adapter.attention_mode, "noncausal_full_attention")

    probs_pruned, logits_pruned = adapter.forward_decision(
        input_ids, cu, readouts, option_ids, temperatures=temps
    )
    probs_full, logits_full = adapter.forward_decision(
        input_ids, cu, readouts, option_ids, temperatures=temps,
        enable_last_layer_pruning=False,
    )
    self.assertLess(float((probs_pruned - probs_full).abs().max()), tol)
    self.assertLess(float((logits_pruned[option_ids >= 0] - logits_full[option_ids >= 0]).abs().max()), tol)

    # Row-wise manual oracle through the mock's own full forward.
    pos = torch.tensor(list(range(14)) + list(range(9)) + list(range(21)), device=device)
    bidirectional_from = adapter.first_full_attn_layer if mode != "causal_mock" else 99
    if mode == "noncausal":
        bidirectional_from = 1
    h = model.full_forward(input_ids, pos, bidirectional_from=bidirectional_from)
    from flashdecide_accel.ops.fused_readout import reference_fused_option_readout

    probs_oracle, _ = reference_fused_option_readout(
        h[readouts], option_ids, model.readout_weight.to(device), model.norm.weight.to(device),
        norm_add_unit_offset=adapter.norm_add_unit_offset, temperatures=temps,
    )
    self.assertLess(float((probs_pruned - probs_oracle).abs().max()), tol)


@unittest.skipUnless(HAS_TORCH, "torch is required for adapter tests")
@unittest.skipUnless(HAS_TORCH and HAS_ADAPTER, "torch + Track 5 readout required")
class TestDecisionModelAdapter(unittest.TestCase):
    def test_gqa_causal_cpu(self) -> None:
        _run(self, "cpu", "causal_mock", 1e-6)

    def test_mha_noncausal_cpu(self) -> None:
        _run(self, "cpu", "noncausal", 1e-6)

    def test_d3_style_hybrid_cpu(self) -> None:
        _run(self, "cpu", "d3", 1e-6)

    def test_d3_style_hybrid_bf16_cpu(self) -> None:
        torch.manual_seed(3)
        # bf16 end-to-end: build model in fp32, cast weights, run hidden fp32-path
        # (adapter readout always fp32) with 1e-3 tolerance on probs.
        _run_bf16(self)

    def test_d3_style_gpu(self) -> None:
        if not CUDA_AVAILABLE:
            self.skipTest("CUDA unavailable")
        _run(self, "cuda", "d3", 1e-5)

    def test_d3_style_gpu_triton(self) -> None:
        if not CUDA_AVAILABLE:
            self.skipTest("CUDA unavailable")
        _run(self, "cuda", "d3", 1e-4, use_triton=True)

    def test_build_metadata_contract(self) -> None:
        torch.manual_seed(0)
        model = MockModel(vocab=9, hidden=32, num_layers=2, num_q_heads=4, num_kv_heads=4, head_dim=8)
        adapter = DecisionModelAdapter(model)
        meta = adapter.build_metadata(
            total_tokens=20,
            cu_seqlens=[0, 8, 20],
            readout_flat_indices=[7, 19],
            padded_option_token_ids=[(0, 1, 2, 3), (0, 1, -1, -1)],
            kv_keep_flat_indices=(8, 9),
        )
        self.assertEqual(meta.total_tokens, 20)
        self.assertEqual(meta.num_readouts, 2)
        self.assertEqual(meta.max_options, 4)
        self.assertEqual(meta.readout_flat_indices, (7, 19))
        self.assertEqual(meta.kv_keep_flat_indices, (8, 9))
        self.assertEqual(meta.padded_option_token_ids[1], (0, 1, -1, -1))


def _run_bf16(self) -> None:
    device = "cpu"
    torch.manual_seed(77)
    model = MockModel(
        vocab=50, hidden=64, num_layers=2, num_q_heads=8, num_kv_heads=2, head_dim=8,
        intermediate=128, add_unit_offset=True, gated=True, qk_norm=True,
        attention_mode="noncausal_full_attention", first_full_attn_layer=1,
    ).to(device)
    model = model.to(torch.bfloat16)
    gen = torch.Generator().manual_seed(6)
    ids = torch.tensor([int(torch.randint(0, 50, (1,), generator=gen).item()) for _ in range(12)], device=device)
    cu = [0, 5, 12]
    readouts = [4, 11]
    option_ids = torch.arange(3).reshape(1, 3).expand(2, 3).contiguous()

    adapter = DecisionModelAdapter(model)
    probs_pruned, _ = adapter.forward_decision(ids, cu, readouts, option_ids)
    probs_full, _ = adapter.forward_decision(
        ids, cu, readouts, option_ids, enable_last_layer_pruning=False
    )
    self.assertLess(float((probs_pruned - probs_full).abs().max()), 1e-3)


if __name__ == "__main__":
    unittest.main()
