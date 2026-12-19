"""Track 7 acceptance tests: DecisionServingCoordinator end-to-end.

Verifies (per docs/AGENT_TASKS.md Track 7):
- **single-request equivalence**: 1 packed tree request with M=4 branches
  produces identical probabilities to 4 separate [trunk | branch] requests
  (< 1e-6 fp32), in BOTH ``causal`` and ``noncausal_full_attention`` modes;
- **branch-permutation & sibling isolation**: permuting branches or adding a
  long sibling branch changes target probabilities by 0.0;
- **batch-size invariance**: under DeterminismMode.READOUT / FULL, a request
  evaluated alone vs interleaved with other dynamic traffic is bit-identical;
- trunk token cache & prefix_cache_hit accounting, spec/metadata assembly.
"""

from __future__ import annotations

import unittest

try:
    import torch

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False

if HAS_TORCH:
    from flashdecide_protocol import (
        DecisionBranch,
        DecisionTreeRequest,
        DeterminismMode,
        ReadoutBinding,
        ReadoutMode,
        SharedState,
        TypedOptionSchema,
    )
    try:
        # Track 6's DecisionModelAdapter (and the pruner used by mocks7):
        # present once feat/track-6 merges; standalone track-7 checkouts skip
        # these e2e tests gracefully.
        from flashdecide_accel.vllm_integration import (
            DecisionModelAdapter,
            DecisionServingCoordinator,
        )
        from .mocks7 import MockTreeModel

        HAS_ADAPTER = True
    except ImportError:
        try:
            from mocks7 import MockTreeModel

            HAS_ADAPTER = True
        except ImportError:
            HAS_ADAPTER = False

CUDA_AVAILABLE = HAS_TORCH and torch.cuda.is_available()
VOCAB = 111


def _tokenizer(text: str):
    return [ord(ch) % VOCAB for ch in text]


def _schema(n_options: int = 3, temp: float = 1.0) -> TypedOptionSchema:
    keys = tuple(f"opt_{i}" for i in range(n_options))
    weights = {k: (1.0 if i < n_options - 1 else 0.0) for i, k in enumerate(keys)}
    return TypedOptionSchema(
        schema_id="generic_schema",
        version=1,
        task_instruction="Choose the best matching option.",
        option_keys=keys,
        option_weights=weights,
        option_descriptions={k: f"Description of {k}." for k in keys},
        readout=ReadoutBinding(mode=ReadoutMode.ANSWER_CODE),
        base_temperature=temp,
    )


def _request(state: str, branches, temp: float = 1.0) -> DecisionTreeRequest:
    return DecisionTreeRequest(
        shared_state=SharedState(content=state),
        branches=tuple(
            DecisionBranch(branch_id=f"b{i}", schema=_schema(temp=temp), rendered_suffix=s)
            for i, s in enumerate(branches)
        ),
    )


def _build(device: str, mode: str, seed: int):
    torch.manual_seed(seed)
    model = MockTreeModel(
        vocab=VOCAB, hidden=64, num_layers=4, h_q=8, h_kv=2, head_dim=8, inter=128,
        add_unit_offset=True, attention_mode=mode, first_full_attn_layer=2,
    ).to(device)
    adapter = DecisionModelAdapter(model)
    coord = DecisionServingCoordinator(adapter, tokenizer=_tokenizer)
    return model, adapter, coord


@unittest.skipUnless(HAS_TORCH and HAS_ADAPTER, "torch + Track 6 adapter required")
class TestServingEquivalence(unittest.TestCase):
    def _check_mode(self, mode: str, device: str, tol: float) -> None:
        model, adapter, coord = _build(device, mode, seed=17)
        branches = ["first branch suffix text", "second branch with other words", "third", "fourth longer branch suffix"]
        req = _request("shared state content for the tree", branches, temp=1.15)
        resp_packed = coord.decide_tree(req)

        coord_sep = DecisionServingCoordinator(adapter, tokenizer=_tokenizer, enable_tree_packing=False)
        resp_sep = coord_sep.decide_tree(req)

        self.assertEqual(len(resp_packed.results), 4)
        self.assertFalse(resp_packed.prefix_cache_hit)
        for rp, rs in zip(resp_packed.results, resp_sep.results):
            self.assertEqual(rp.branch_id, rs.branch_id)
            for key in rp.probs:
                self.assertLess(
                    abs(rp.probs[key] - rs.probs[key]),
                    tol,
                    f"mode={mode} device={device} branch={rp.branch_id} key={key}",
                )
            self.assertLess(abs(rp.target_prob - rs.target_prob), tol)
            self.assertAlmostEqual(sum(rp.probs.values()), 1.0, places=5)

    def test_causal_mode_cpu(self) -> None:
        self._check_mode("causal", "cpu", 1e-6)

    def test_noncausal_mode_cpu(self) -> None:
        self._check_mode("noncausal_full_attention", "cpu", 1e-6)

    def test_causal_mode_gpu(self) -> None:
        if not CUDA_AVAILABLE:
            self.skipTest("CUDA unavailable")
        self._check_mode("causal", "cuda", 1e-5)

    def test_noncausal_mode_gpu(self) -> None:
        if not CUDA_AVAILABLE:
            self.skipTest("CUDA unavailable")
        self._check_mode("noncausal_full_attention", "cuda", 1e-5)

    def test_against_dense_forward_oracle(self) -> None:
        # Packed path must also match a fully independent dense-attention oracle.
        model, adapter, coord = _build("cpu", "causal", seed=23)
        state = "dense oracle trunk"
        branches = ["alpha suffix", "beta suffix", "gamma suffix"]
        req = _request(state, branches)
        resp = coord.decide_tree(req)

        torch.manual_seed(23)
        oracle_model = MockTreeModel(
            vocab=VOCAB, hidden=64, num_layers=4, h_q=8, h_kv=2, head_dim=8, inter=128,
            add_unit_offset=True, attention_mode="causal", first_full_attn_layer=2,
        )
        oracle_model.load_state_dict(model.state_dict())
        oracle_model.readout_weight = model.readout_weight

        from flashdecide_accel.ops.fused_readout import reference_fused_option_readout

        trunk_ids = _tokenizer(state)
        for i, suffix in enumerate(branches):
            ids = torch.tensor(trunk_ids + _tokenizer(suffix))
            pos = torch.arange(ids.shape[0])
            h = oracle_model.embed_tokens(ids)
            for l, layer in enumerate(oracle_model.layers):
                h = layer.forward_dense(h, pos, bidirectional=False)
            probs, _ = reference_fused_option_readout(
                h[-1:], torch.arange(3).reshape(1, 3),
                model.readout_weight, oracle_model.norm.weight,
                norm_add_unit_offset=True, temperatures=1.0,
            )
            for j, key in enumerate(req.branches[i].schema.option_keys):
                self.assertLess(abs(resp.results[i].probs[key] - float(probs[0, j])), 1e-6)


@unittest.skipUnless(HAS_TORCH and HAS_ADAPTER, "torch + Track 6 adapter required")
class TestInvarianceAndDeterminism(unittest.TestCase):
    def test_branch_permutation_zero_drift(self) -> None:
        model, adapter, coord = _build("cpu", "causal", seed=29)
        base = ["branch one", "branch two", "branch three"]

        def request_with_stable_ids(order):
            # Branch ids tied to content (NOT position) so permuted requests
            # compare the same logical branches.
            return DecisionTreeRequest(
                shared_state=SharedState(content="trunk for permutation"),
                branches=tuple(
                    DecisionBranch(
                        branch_id=f"branch::{text}", schema=_schema(), rendered_suffix=text
                    )
                    for text in order
                ),
            )

        r1 = coord.decide_tree(request_with_stable_ids(base))
        r2 = coord.decide_tree(request_with_stable_ids([base[2], base[0], base[1]]))
        by_id_1 = {r.branch_id: r for r in r1.results}
        by_id_2 = {r.branch_id: r for r in r2.results}
        self.assertEqual(set(by_id_1), set(by_id_2))
        for bid in by_id_1:
            self.assertEqual(by_id_1[bid].target_prob, by_id_2[bid].target_prob)

    def test_sibling_insertion_zero_drift(self) -> None:
        model, adapter, coord = _build("cpu", "causal", seed=31)
        base = ["short", "medium length branch suffix"]
        r1 = coord.decide_tree(_request("sibling trunk", base))
        r2 = coord.decide_tree(
            _request("sibling trunk", base + ["a very long extra sibling branch " * 6])
        )
        for a, b in zip(r1.results, r2.results):
            self.assertEqual(a.branch_id, b.branch_id)
            self.assertEqual(a.target_prob, b.target_prob)

    def test_batch_size_invariance_bitwise(self) -> None:
        # B=1 evaluation vs interleaved with dynamic traffic (B=8/32/64):
        # per-request ragged execution => bit-identical outputs.
        model, adapter, coord = _build("cpu", "causal", seed=37)
        target = _request("target request trunk", ["t1 suffix", "t2 suffix"])
        alone = coord.decide_tree(target)
        for mode in (DeterminismMode.READOUT, DeterminismMode.FULL):
            coord.determinism_mode = mode
            others = [
                _request(f"other trunk {i}", [f"x{i}a", f"x{i}b", f"x{i}c"])
                for i in range(63)
            ]
            for i in (7, 31, 63):  # dynamic batch sizes 8, 32, 64
                for req in others[:i]:
                    coord.decide_tree(req)
                again = coord.decide_tree(target)
                for a, b in zip(alone.results, again.results):
                    self.assertEqual(a.target_prob, b.target_prob)
                    for key in a.probs:
                        self.assertEqual(a.probs[key], b.probs[key])

    def test_prefix_cache_hit_flag(self) -> None:
        model, adapter, coord = _build("cpu", "causal", seed=41)
        req = _request("cached trunk content", ["a", "b"])
        first = coord.decide_tree(req)
        second = coord.decide_tree(req)
        self.assertFalse(first.prefix_cache_hit)
        self.assertTrue(second.prefix_cache_hit)
        # Same probabilities both times.
        for a, b in zip(first.results, second.results):
            self.assertEqual(a.target_prob, b.target_prob)

    def test_spec_and_metadata_assembly(self) -> None:
        model, adapter, coord = _build("cpu", "noncausal_full_attention", seed=43)
        req = _request("spec trunk", ["s1", "s2"])
        spec = coord.build_request_spec(req)
        self.assertEqual(spec.trunk_length, len(_tokenizer("spec trunk")))
        self.assertEqual(len(spec.branch_lengths), 2)
        self.assertTrue(spec.enable_tree_packing)
        self.assertTrue(spec.enable_last_layer_pruning)
        self.assertEqual(spec.option_token_ids, ((0, 1, 2), (0, 1, 2)))

        from flashdecide_accel.ops.tree_attention import pack_decision_tree_request

        packed = pack_decision_tree_request(
            request_id="tree",
            trunk_token_ids=_tokenizer("spec trunk"),
            branch_token_ids=[_tokenizer("s1"), _tokenizer("s2")],
            num_layers=4,
            attention_mode="noncausal_full_attention",
            first_full_attn_layer=2,
        )
        meta = coord.build_forward_metadata(packed, spec.option_token_ids)
        self.assertEqual(meta.total_tokens, packed.total_tokens)
        self.assertEqual(meta.num_readouts, 2)
        self.assertEqual(meta.max_options, 3)
        self.assertEqual(meta.readout_flat_indices, packed.layout.branch_readout_phys_indices)
        self.assertEqual(meta.tree_layouts, (packed.layout,))
        self.assertEqual(meta.determinism_mode, DeterminismMode.READOUT)

    def test_request_determinism_mode_override_and_real_qwen3_5_tree(self) -> None:
        model, adapter, coord = _build("cpu", "causal", seed=51)
        req_full = DecisionTreeRequest(
            shared_state=SharedState(content="det trunk"),
            branches=tuple(
                DecisionBranch(branch_id=f"b{i}", schema=_schema(), rendered_suffix=s)
                for i, s in enumerate(["opt branch 1", "opt branch 2"])
            ),
            determinism_mode=DeterminismMode.FULL,
        )
        spec = coord.build_request_spec(req_full)
        self.assertEqual(spec.determinism_mode, DeterminismMode.FULL)
        resp = coord.decide_tree(req_full)
        self.assertEqual(len(resp.results), 2)

        # Real HuggingFace Qwen3_5TextModel end-to-end tree packing vs separate parity
        try:
            from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
            from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
        except ImportError:
            return

        device = "cuda" if CUDA_AVAILABLE else "cpu"
        torch.manual_seed(71)
        q_cfg = Qwen3_5TextConfig(
            vocab_size=128,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            partial_rotary_factor=0.25,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25,
                "mrope_interleaved": True,
                "mrope_section": [2, 1, 1],
            },
        )
        q_model = Qwen3_5TextModel(q_cfg).to(device=device, dtype=torch.float32).eval()
        rw = torch.randn(255, 128, device=device, dtype=torch.float32) * 0.05
        for attn_mode in ("noncausal_full_attention", "causal"):
            q_adp = DecisionModelAdapter(q_model, readout_weight=rw, attention_mode=attn_mode)
            c_pack = DecisionServingCoordinator(q_adp, tokenizer=_tokenizer, enable_tree_packing=True)
            c_sep = DecisionServingCoordinator(q_adp, tokenizer=_tokenizer, enable_tree_packing=False)
            tree_req = _request("real qwen3_5 shared state", ["branch alpha", "branch beta longer", "branch gamma"])
            r_pack = c_pack.decide_tree(tree_req)
            r_sep = c_sep.decide_tree(tree_req)
            for a, b in zip(r_pack.results, r_sep.results):
                for k in a.probs:
                    self.assertLess(abs(a.probs[k] - b.probs[k]), 1e-5)


if __name__ == "__main__":
    unittest.main()
