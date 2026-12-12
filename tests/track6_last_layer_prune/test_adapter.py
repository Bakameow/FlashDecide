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

    with torch.no_grad():
        probs_pruned, logits_pruned = adapter.forward_decision(
            input_ids, cu, readouts, option_ids, temperatures=temps
        )
        probs_full, logits_full = adapter.forward_decision(
            input_ids, cu, readouts, option_ids, temperatures=temps,
            enable_last_layer_pruning=False,
        )
        self.assertLess(float((probs_pruned.detach() - probs_full.detach()).abs().max()), tol)
        self.assertLess(
            float((logits_pruned.detach()[option_ids >= 0] - logits_full.detach()[option_ids >= 0]).abs().max()),
            tol,
        )

        # Row-wise manual oracle through the mock's own full forward.
        pos = torch.tensor(list(range(14)) + list(range(9)) + list(range(21)), device=device)
        bidirectional_from = adapter.first_full_attn_layer if mode != "causal_mock" else 99
        if mode == "noncausal":
            bidirectional_from = 1
        h = model.full_forward(input_ids, pos, bidirectional_from=bidirectional_from)
        try:
            from flashdecide_accel.ops.fused_readout import reference_fused_option_readout

            probs_oracle, _ = reference_fused_option_readout(
                h[readouts], option_ids, model.readout_weight.to(device), model.norm.weight.to(device),
                norm_add_unit_offset=adapter.norm_add_unit_offset, temperatures=temps,
            )
            self.assertLess(float((probs_pruned.detach() - probs_oracle.detach()).abs().max()), tol)
        except ImportError:
            pass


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

    def test_real_hf_qwen3_5_and_llama_portability(self) -> None:
        try:
            from transformers.models.llama.configuration_llama import LlamaConfig
            from transformers.models.llama.modeling_llama import LlamaForCausalLM
            from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
            from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
        except ImportError:
            self.skipTest("transformers with Qwen3_5 / Llama not installed")

        device = "cuda" if CUDA_AVAILABLE else "cpu"
        # 1. Real Qwen3_5TextModel (d3 hybrid 3x linear_attention + 1x gated full_attention + (1+w) RMSNorm + M-RoPE)
        torch.manual_seed(42)
        q_cfg = Qwen3_5TextConfig(
            vocab_size=256,
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=64,
            linear_value_head_dim=64,
            layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            partial_rotary_factor=0.25,
            rope_parameters={"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25, "mrope_interleaved": True, "mrope_section": [3, 3, 2]},
        )
        q_model = Qwen3_5TextModel(q_cfg).to(device=device, dtype=torch.float32).eval()
        readout_w = torch.randn(255, 256, device=device, dtype=torch.float32) * 0.05
        q_adapter = DecisionModelAdapter(
            q_model, readout_weight=readout_w, attention_mode="noncausal_full_attention"
        )
        ids = torch.randint(0, 256, (18,), device=device)
        cu = [0, 7, 18]
        ro = [6, 17]
        opt_ids = torch.tensor([[0, 1, 2], [0, 1, -1]], device=device)
        with torch.no_grad():
            p_pruned, l_pruned = q_adapter.forward_decision(ids, cu, ro, opt_ids)
            p_full, l_full = q_adapter.forward_decision(
                ids, cu, ro, opt_ids, enable_last_layer_pruning=False
            )
        self.assertLess(float((p_pruned - p_full).abs().max()), 1e-5)
        self.assertLess(float((l_pruned[opt_ids >= 0] - l_full[opt_ids >= 0]).abs().max()), 1e-4)

        # 2. Real LlamaForCausalLM (unwraps .model + uses .lm_head, standard RMSNorm, causal GQA)
        l_cfg = LlamaConfig(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        l_model = LlamaForCausalLM(l_cfg).to(device=device, dtype=torch.float32).eval()
        l_adapter = DecisionModelAdapter(l_model)
        self.assertFalse(l_adapter.norm_add_unit_offset)
        self.assertFalse(l_adapter.dedicated_readout)
        opt_vocab_ids = torch.tensor([[10, 20, 30], [15, 25, -1]], device=device)
        with torch.no_grad():
            lp_pruned, ll_pruned = l_adapter.forward_decision(ids, cu, ro, opt_vocab_ids)
            lp_full, ll_full = l_adapter.forward_decision(
                ids, cu, ro, opt_vocab_ids, enable_last_layer_pruning=False
            )
        self.assertLess(float((lp_pruned - lp_full).abs().max()), 1e-5)
        self.assertLess(float((ll_pruned[opt_vocab_ids >= 0] - ll_full[opt_vocab_ids >= 0]).abs().max()), 1e-4)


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
    with torch.no_grad():
        probs_pruned, _ = adapter.forward_decision(ids, cu, readouts, option_ids)
        probs_full, _ = adapter.forward_decision(
            ids, cu, readouts, option_ids, enable_last_layer_pruning=False
        )
    self.assertLess(float((probs_pruned.detach() - probs_full.detach()).abs().max()), 1e-3)


if __name__ == "__main__":
    unittest.main()
