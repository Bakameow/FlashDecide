"""Track 7: ``DecisionServingCoordinator`` — end-to-end decision serving.

Translates a ``DecisionTreeRequest`` into packed forward metadata and a
``DecisionTreeResponse`` (compatible with Track 5's fused readout and Track
6's pruned last layer via ``DecisionForwardMetadata``):

1. tokenize the shared state once (in-memory trunk cache keyed by
   ``(cache_namespace, content sha256)`` — ``prefix_cache_hit`` on reuse);
2. pack ``[Trunk | Branch_1 | ... | Branch_M]`` via
   ``pack_decision_tree_request`` with the attention-mode-aware lossless
   trunk-sharing depth (``num_layers`` for causal, ``first_full_attn_layer``
   for ``noncausal_full_attention`` — docs/D3_VLLM_BASELINE.md §2.3);
3. execute the packed tree forward:
   - layers ``[0, fork)``: shared trunk computed ONCE (causal prefix,
     bit-identical across branches);
   - causal mode: remaining standard layers run on the packed tensor with
     tree-restarted logical positions (branch-isolated attention — the
     ``SharedTrunkBlockDiagonalAttention`` Triton kernel in a vLLM engine);
   - noncausal mode: layers ``[fork, L)`` materialize per-branch
     ``[trunk | branch_b]`` blocks with bidirectional attention;
   - the final layer always runs through the Track-6 pruner with the
     branch readout as the single Zone-2 token;
4. readout via the Track-5 fused op; per-branch probabilities, target
   aggregation (``schema.aggregate_target_prob``) and raw logits.

``decide_separate`` executes ``M`` independent ``[trunk | branch]`` requests
with a fully unpruned forward — the graceful-degradation path for vanilla
servers and the equivalence oracle for tests.
"""

from __future__ import annotations

import hashlib
from typing import Callable, Dict, List, Sequence, Tuple

import torch
from torch import Tensor

from flashdecide_protocol import (
    BranchDecisionResult,
    DecisionTreeRequest,
    DecisionTreeResponse,
    DeterminismMode,
)

from flashdecide_accel.metadata import DecisionForwardMetadata, DecisionRequestSpec

from ..ops.last_layer_prune.pruner import LastLayerReadoutPruner
from ..ops.last_layer_prune.zones import (
    LastLayerZonePlan,
    classify_last_layer_zones,
)
from ..ops.tree_attention.packing import PackedTreeBatch, pack_decision_tree_request
from .adapter import DecisionModelAdapter

__all__ = ["DecisionServingCoordinator"]


class _TrunkTokenCache:
    """Bounded trunk tokenization cache (prefix reuse accounting)."""

    def __init__(self, capacity: int = 1024) -> None:
        self.capacity = capacity
        self._store: Dict[Tuple[str, str], Tuple[int, ...]] = {}

    def get_or_tokenize(self, namespace: str, content: str, tokenize) -> Tuple[Tuple[int, ...], bool]:
        key = (namespace, hashlib.sha256(content.encode("utf-8")).hexdigest())
        if key in self._store:
            return self._store[key], True
        if len(self._store) >= self.capacity:
            self._store.pop(next(iter(self._store)))
        ids = tuple(int(t) for t in tokenize(content))
        self._store[key] = ids
        return ids, False


class DecisionServingCoordinator:
    """Request handler for ``/v1/decisions`` & ``/v1/systemone`` semantics."""

    def __init__(
        self,
        adapter: DecisionModelAdapter,
        *,
        tokenizer: Callable[[str], Sequence[int]] | None = None,
        determinism_mode: DeterminismMode = DeterminismMode.READOUT,
        enable_tree_packing: bool = True,
        enable_last_layer_pruning: bool = True,
        use_triton: bool | None = None,
        trunk_cache_capacity: int = 1024,
    ) -> None:
        self.adapter = adapter
        self.tokenizer = tokenizer
        self.determinism_mode = determinism_mode
        self.enable_tree_packing = enable_tree_packing
        self.enable_last_layer_pruning = enable_last_layer_pruning
        self._trunk_cache = _TrunkTokenCache(trunk_cache_capacity)
        self.pruner = LastLayerReadoutPruner(use_triton=use_triton)

    # ------------------------------------------------------------------ #
    def _tokenize(self, text: str) -> Tuple[int, ...]:
        if self.tokenizer is None:
            raise ValueError("A tokenizer callable is required to serve text requests.")
        return tuple(int(t) for t in self.tokenizer(text))

    def _branch_option_ids(self, branch) -> Tuple[int, ...]:
        if branch.option_token_ids is not None:
            return tuple(int(x) for x in branch.option_token_ids)
        if self.adapter.dedicated_readout:
            return tuple(range(len(branch.schema.option_keys)))
        raise ValueError(
            f"Branch {branch.branch_id!r} needs option_token_ids against the lm_head "
            "readout matrix (or a dedicated [Rows<=255] d3 readout weight)."
        )

    # ------------------------------------------------------------------ #
    def decide_tree(self, request: DecisionTreeRequest) -> DecisionTreeResponse:
        """Serve one shared-state request via tree packing (or degradation)."""
        if not request.branches:
            raise ValueError("DecisionTreeRequest carries no branches.")
        for branch in request.branches:
            if not branch.rendered_suffix:
                raise ValueError(
                    f"Branch {branch.branch_id!r} lacks rendered_suffix; render it first."
                )

        trunk_ids, cache_hit = self._trunk_cache.get_or_tokenize(
            request.shared_state.cache_namespace, request.shared_state.content, self.tokenizer
        )
        branch_ids = [self._tokenize(branch.rendered_suffix) for branch in request.branches]

        model = self.adapter.model
        num_layers = len(model.layers)
        packed = pack_decision_tree_request(
            request_id="tree",
            trunk_token_ids=trunk_ids,
            branch_token_ids=branch_ids,
            num_layers=num_layers,
            attention_mode=self.adapter.attention_mode,
            first_full_attn_layer=self.adapter.first_full_attn_layer,
        )

        option_ids = [self._branch_option_ids(b) for b in request.branches]
        temps = [float(b.schema.effective_temperature) for b in request.branches]

        use_packing = self.enable_tree_packing and len(request.branches) > 1
        if use_packing:
            probs_list, logits_list = self._packed_forward(packed, option_ids, temps)
        else:
            probs_list, logits_list = self._separate_forward(packed, option_ids, temps)

        results = []
        for branch, probs, logits in zip(request.branches, probs_list, logits_list):
            key_probs = {k: float(probs[i]) for i, k in enumerate(branch.schema.option_keys)}
            raw = None
            if request.return_raw_logits and logits is not None:
                raw = {k: float(logits[i]) for i, k in enumerate(branch.schema.option_keys)}
            results.append(
                BranchDecisionResult(
                    branch_id=branch.branch_id,
                    probs=key_probs,
                    target_prob=branch.schema.aggregate_target_prob(key_probs),
                    raw_logits=raw,
                )
            )
        readout_mode = request.branches[0].schema.readout.mode
        return DecisionTreeResponse(
            results=tuple(results),
            prefix_cache_hit=cache_hit,
            readout_mode=readout_mode,
        )

    # ------------------------------------------------------------------ #
    @staticmethod
    def _accepts_kwarg(func, name: str) -> bool:
        """Signature probe; unwraps ``nn.Module.__call__`` to the real forward."""
        import inspect

        target = getattr(func, "forward", func)
        for candidate in (target, func):
            try:
                if name in inspect.signature(candidate).parameters:
                    return True
            except (TypeError, ValueError):
                continue
        return False

    def _run_standard_layer(
        self,
        layer,
        h: Tensor,
        positions: Tensor,
        bidirectional: bool,
        branch_spans=None,
    ) -> Tensor:
        """Duck-typed layer call; ``branch_spans`` carries the tree layout to
        layers implementing packed branch-isolated attention (mock layers and
        engine-wrapped kernels); layers without the kwarg fall back."""
        if branch_spans is not None and self._accepts_kwarg(layer, "branch_spans"):
            return layer(
                h, position_ids=positions, bidirectional=bidirectional, branch_spans=branch_spans
            )
        return layer(h, position_ids=positions, bidirectional=bidirectional)

    def _pruned_last_layer(
        self, layer, h: Tensor, plan: LastLayerZonePlan, positions: Tensor, bidirectional: bool
    ) -> Tensor:
        if not self.enable_last_layer_pruning:
            return self._run_standard_layer(layer, h, positions, bidirectional)
        return self.pruner.forward_pruned(
            layer,
            h,
            plan,
            position_ids=positions,
            bidirectional=bidirectional,
            norm_add_unit_offset=self.adapter.norm_add_unit_offset,
        )

    def _packed_forward(
        self, packed: PackedTreeBatch, option_ids: List[Sequence[int]], temps: List[float]
    ) -> Tuple[List[Tensor], List[Tensor]]:
        model = self.adapter.model
        layers = list(model.layers)
        layout = packed.layout
        trunk_len = layout.trunk_len
        device = next(model.parameters()).device if any(True for _ in model.parameters()) else "cpu"

        flat_ids = torch.tensor(packed.flat_token_ids, dtype=torch.long, device=device)
        n_layers = len(layers)
        # Last layer is always executed by the pruner per branch.
        fork = min(packed.shared_trunk_max_layer, n_layers - 1)

        # ---- Stage 1: packed causal layers [0, fork). ----
        # Branch tokens attend [trunk | own prefix]; trunk rows are causally
        # branch-independent, so one packed pass computes the shared trunk
        # exactly once per layer (the KV-fork point in a real vLLM engine).
        h = model.embed_tokens(flat_ids)
        pos_packed = torch.tensor(layout.logical_rope_positions(), device=device)
        for l in range(fork):
            h = self._run_standard_layer(
                layers[l], h, pos_packed, bidirectional=False,
                branch_spans=layout.branch_phys_ranges,
            )

        results_p: List[Tensor] = []
        results_l: List[Tensor] = []
        noncausal = packed.attention_mode == "noncausal_full_attention"

        if noncausal:
            # ---- Stage 2 (noncausal): per-branch [trunk | branch] blocks for
            # every bidirectional full_attention layer (fork = first_full). ----
            for b, (b_start, b_end) in enumerate(layout.branch_phys_ranges):
                pos_b = torch.arange(trunk_len + (b_end - b_start), device=device)
                h_b = torch.cat([h[:trunk_len], h[b_start:b_end]], dim=0)
                for l in range(fork, n_layers - 1):
                    h_b = self._run_standard_layer(
                        layers[l], h_b, pos_b, bidirectional=(l >= self.adapter.first_full_attn_layer)
                    )
                plan = classify_last_layer_zones(
                    total_tokens=h_b.shape[0],
                    cu_seqlens=[0, h_b.shape[0]],
                    readout_flat_indices=[h_b.shape[0] - 1],
                    bidirectional_readout=True,
                )
                h_b = self._pruned_last_layer(
                    layers[-1], h_b, plan, pos_b, bidirectional=True
                )
                probs, logits = self._readout_branch(h_b[-1:], option_ids[b], temps[b])
                results_p.append(probs)
                results_l.append(logits)
        else:
            # ---- Stage 2 (causal): the pruned last layer materializes each
            # branch's [trunk | branch_b] sequence (contiguous visibility; a
            # real engine reuses the forked trunk KV instead of re-deriving). ----
            for b, (b_start, b_end) in enumerate(layout.branch_phys_ranges):
                pos_b = torch.arange(trunk_len + (b_end - b_start), device=device)
                h_b = torch.cat([h[:trunk_len], h[b_start:b_end]], dim=0)
                plan = classify_last_layer_zones(
                    total_tokens=h_b.shape[0],
                    cu_seqlens=[0, h_b.shape[0]],
                    readout_flat_indices=[h_b.shape[0] - 1],
                )
                h_b = self._pruned_last_layer(
                    layers[-1], h_b, plan, pos_b, bidirectional=False
                )
                probs, logits = self._readout_branch(h_b[-1:], option_ids[b], temps[b])
                results_p.append(probs)
                results_l.append(logits)
        return results_p, results_l

    def _separate_forward(
        self, packed: PackedTreeBatch, option_ids: List[Sequence[int]], temps: List[float]
    ) -> Tuple[List[Tensor], List[Tensor]]:
        """M independent [trunk | branch] requests with FULL unpruned layers."""
        model = self.adapter.model
        layers = list(model.layers)
        layout = packed.layout
        trunk_len = layout.trunk_len
        device = next(model.parameters()).device if any(True for _ in model.parameters()) else "cpu"
        flat_ids = torch.tensor(packed.flat_token_ids, dtype=torch.long, device=device)

        results_p: List[Tensor] = []
        results_l: List[Tensor] = []
        for b, (b_start, b_end) in enumerate(layout.branch_phys_ranges):
            ids_b = torch.cat([flat_ids[:trunk_len], flat_ids[b_start:b_end]])
            len_b = trunk_len + (b_end - b_start)
            pos_b = torch.arange(len_b, device=device)
            h = model.embed_tokens(ids_b)
            for l, layer in enumerate(layers[:-1]):
                h = self._run_standard_layer(
                    layer, h, pos_b,
                    bidirectional=(
                        packed.attention_mode == "noncausal_full_attention"
                        and l >= self.adapter.first_full_attn_layer
                    ),
                )
            bidir_last = packed.attention_mode == "noncausal_full_attention"
            h = self._run_standard_layer(layers[-1], h, pos_b, bidirectional=bidir_last)
            probs, logits = self._readout_branch(h[-1:], option_ids[b], temps[b])
            results_p.append(probs)
            results_l.append(logits)
        return results_p, results_l

    # ------------------------------------------------------------------ #
    def _readout_branch(
        self, hidden_row: Tensor, option_ids: Sequence[int], temperature: float
    ) -> Tuple[Tensor, Tensor]:
        ids = torch.tensor([list(option_ids)], dtype=torch.long, device=hidden_row.device)
        norm_mod = getattr(self.adapter.model, "norm", None)
        norm_weight = getattr(norm_mod, "weight", None)
        if norm_weight is None:
            norm_weight = torch.ones(hidden_row.shape[-1], device=hidden_row.device)
        probs, logits = self.adapter.readout_op(
            hidden_row,
            ids,
            self.adapter.weight.to(hidden_row.device),
            norm_weight.to(hidden_row.device),
            eps=self.adapter.readout_eps,
            norm_add_unit_offset=self.adapter.norm_add_unit_offset,
            temperatures=float(temperature),
        )
        return probs[0], logits[0]

    # ------------------------------------------------------------------ #
    def build_request_spec(self, request: DecisionTreeRequest) -> DecisionRequestSpec:
        """Assemble the frozen engine-side spec for one request."""
        trunk_ids, _ = self._trunk_cache.get_or_tokenize(
            request.shared_state.cache_namespace, request.shared_state.content, self.tokenizer
        )
        branch_ids = [self._tokenize(b.rendered_suffix) for b in request.branches]
        packed = pack_decision_tree_request(
            request_id="tree",
            trunk_token_ids=trunk_ids,
            branch_token_ids=branch_ids,
            num_layers=len(self.adapter.model.layers),
            attention_mode=self.adapter.attention_mode,
            first_full_attn_layer=self.adapter.first_full_attn_layer,
        )
        return DecisionRequestSpec(
            request_id="tree",
            readout_mode=request.branches[0].schema.readout.mode,
            option_token_ids=tuple(self._branch_option_ids(b) for b in request.branches),
            temperatures=tuple(float(b.schema.effective_temperature) for b in request.branches),
            branch_lengths=tuple(len(x) for x in branch_ids),
            trunk_length=len(trunk_ids),
            determinism_mode=self.determinism_mode,
            enable_last_layer_pruning=self.enable_last_layer_pruning,
            enable_fused_readout=True,
            enable_tree_packing=self.enable_tree_packing,
        )

    def build_forward_metadata(
        self, packed: PackedTreeBatch, option_ids: Sequence[Sequence[int]]
    ) -> DecisionForwardMetadata:
        layout = packed.layout
        return DecisionForwardMetadata(
            total_tokens=packed.total_tokens,
            num_readouts=len(layout.branch_phys_ranges),
            max_options=max(len(ids) for ids in option_ids),
            readout_flat_indices=layout.branch_readout_phys_indices,
            kv_keep_flat_indices=tuple(range(layout.trunk_len)),
            padded_option_token_ids=tuple(tuple(int(x) for x in ids) for ids in option_ids),
            tree_layouts=(layout,),
            determinism_mode=self.determinism_mode,
        )

    __call__ = decide_tree
