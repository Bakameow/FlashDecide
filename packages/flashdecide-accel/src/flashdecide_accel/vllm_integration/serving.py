"""Track 7: ``DecisionServingCoordinator`` — end-to-end decision serving.

Translates a ``DecisionTreeRequest`` into packed forward metadata and a
``DecisionTreeResponse``, enforcing ``DeterminismMode`` (per-request or
coordinator default) and supporting both duck-typed 2D mock models and real
3D HuggingFace / ``d3`` (``Qwen3_5TextModel``, ``LlamaForCausalLM``) backbones
via ``DecisionModelAdapter``.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, List, Sequence, Tuple

import torch
from torch import Tensor

from flashdecide_protocol import (
    BranchDecisionResult,
    DecisionTreeRequest,
    DecisionTreeResponse,
    DeterminismMode,
)

from flashdecide_accel.metadata import DecisionForwardMetadata, DecisionRequestSpec

from ..ops.tree_attention.determinism import (
    deterministic_readout_softmax,
    deterministic_scope,
)
from ..ops.tree_attention.packing import PackedTreeBatch, pack_decision_tree_request

try:
    from ..ops.last_layer_prune.pruner import LastLayerReadoutPruner
    from ..ops.last_layer_prune.zones import LastLayerZonePlan, classify_last_layer_zones
except ImportError:  # pragma: no cover - standalone Track 7 checkout before Track 6 merge
    LastLayerReadoutPruner = None  # type: ignore[assignment]
    LastLayerZonePlan = Any  # type: ignore[assignment,misc]
    classify_last_layer_zones = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from .adapter import DecisionModelAdapter

__all__ = ["DecisionServingCoordinator"]


@contextmanager
def _determinism_guard(all_rows_deterministic: bool) -> Iterator[None]:
    if not all_rows_deterministic:
        yield
        return
    prev_cudnn_det = torch.backends.cudnn.deterministic
    prev_cudnn_bench = torch.backends.cudnn.benchmark
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        yield
    finally:
        torch.backends.cudnn.deterministic = prev_cudnn_det
        torch.backends.cudnn.benchmark = prev_cudnn_bench


class _TrunkTokenCache:
    """Bounded trunk tokenization cache (prefix reuse accounting)."""

    def __init__(self, capacity: int = 1024) -> None:
        self.capacity = capacity
        self._store: Dict[Tuple[str, str], Tuple[int, ...]] = {}

    def get_or_tokenize(
        self, namespace: str, content: str, tokenize: Callable[[str], Sequence[int]]
    ) -> Tuple[Tuple[int, ...], bool]:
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
        adapter: "DecisionModelAdapter",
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
        self.pruner = (
            LastLayerReadoutPruner(use_triton=use_triton)
            if LastLayerReadoutPruner is not None
            else getattr(adapter, "pruner", None)
        )

    def _backbone(self) -> Any:
        return getattr(self.adapter, "backbone", self.adapter.model)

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

    def decide_tree(self, request: DecisionTreeRequest) -> DecisionTreeResponse:
        """Serve one shared-state request via tree packing (or degradation)."""
        if not request.branches:
            raise ValueError("DecisionTreeRequest carries no branches.")
        if self.tokenizer is None:
            raise ValueError("A tokenizer callable is required to serve text requests.")
        for branch in request.branches:
            if not branch.rendered_suffix:
                raise ValueError(
                    f"Branch {branch.branch_id!r} lacks rendered_suffix; render it first."
                )

        eff_det_mode = (
            request.determinism_mode
            if request.determinism_mode is not None
            else self.determinism_mode
        )
        readout_det, full_det = deterministic_scope(eff_det_mode)

        trunk_ids, cache_hit = self._trunk_cache.get_or_tokenize(
            request.shared_state.cache_namespace, request.shared_state.content, self.tokenizer
        )
        branch_ids = [self._tokenize(branch.rendered_suffix) for branch in request.branches]

        backbone = self._backbone()
        num_layers = len(backbone.layers)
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
        with torch.no_grad(), _determinism_guard(full_det):
            if use_packing:
                probs_list, logits_list = self._packed_forward(
                    packed, option_ids, temps, readout_deterministic=readout_det
                )
            else:
                probs_list, logits_list = self._separate_forward(
                    packed, option_ids, temps, readout_deterministic=readout_det
                )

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

    @staticmethod
    def _accepts_kwarg(func: Any, name: str) -> bool:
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
        layer: Any,
        h: Tensor,
        positions: Tensor,
        bidirectional: bool,
        branch_spans: Sequence[Tuple[int, int]] | None = None,
        trunk_len: int | None = None,
    ) -> Tensor:
        run_fn = getattr(self.adapter, "run_standard_layer", None)
        if callable(run_fn):
            return run_fn(
                layer,
                h,
                positions,
                bidirectional,
                branch_spans=branch_spans,
                trunk_len=trunk_len,
            )
        if branch_spans is not None and self._accepts_kwarg(layer, "branch_spans"):
            return layer(
                h,
                position_ids=positions,
                bidirectional=bidirectional,
                branch_spans=branch_spans,
            )
        return layer(h, position_ids=positions, bidirectional=bidirectional)

    def _layer_bidir(self, layer_idx: int, layer: Any) -> bool:
        if self.adapter.attention_mode != "noncausal_full_attention":
            return False
        if getattr(layer, "block_type", None) == "linear_attention":
            return False
        return layer_idx >= self.adapter.first_full_attn_layer

    def _pruned_last_layer(
        self,
        layer: Any,
        h: Tensor,
        plan: LastLayerZonePlan,
        positions: Tensor,
        bidirectional: bool,
    ) -> Tensor:
        if not self.enable_last_layer_pruning or self.pruner is None:
            return self._run_standard_layer(layer, h, positions, bidirectional)
        pe_fn = getattr(self.adapter, "compute_position_embeddings", None)
        pe = pe_fn(h, positions) if callable(pe_fn) else None
        kwargs: Dict[str, Any] = {
            "position_ids": positions,
            "bidirectional": bidirectional,
            "norm_eps": self.adapter.readout_eps,
            "norm_add_unit_offset": self.adapter.norm_add_unit_offset,
        }
        if pe is not None and self._accepts_kwarg(self.pruner.forward_pruned, "position_embeddings"):
            kwargs["position_embeddings"] = pe
        return self.pruner.forward_pruned(layer, h, plan, **kwargs)

    def _packed_forward(
        self,
        packed: PackedTreeBatch,
        option_ids: List[Sequence[int]],
        temps: List[float],
        *,
        readout_deterministic: bool = True,
    ) -> Tuple[List[Tensor], List[Tensor]]:
        backbone = self._backbone()
        layers = list(backbone.layers)
        layout = packed.layout
        trunk_len = layout.trunk_len
        device = next(backbone.parameters()).device if any(True for _ in backbone.parameters()) else "cpu"

        flat_ids = torch.tensor(packed.flat_token_ids, dtype=torch.long, device=device)
        n_layers = len(layers)
        fork = min(packed.shared_trunk_max_layer, n_layers - 1)

        # Stage 1: packed causal layers [0, fork) sharing trunk once.
        h = backbone.embed_tokens(flat_ids)
        pos_packed = torch.tensor(layout.logical_rope_positions(), dtype=torch.long, device=device)
        for l in range(fork):
            h = self._run_standard_layer(
                layers[l],
                h,
                pos_packed,
                bidirectional=False,
                branch_spans=layout.branch_phys_ranges,
                trunk_len=trunk_len,
            )

        results_p: List[Tensor] = []
        results_l: List[Tensor] = []
        noncausal = packed.attention_mode == "noncausal_full_attention"
        bidir_last = self._layer_bidir(n_layers - 1, layers[-1])

        for b, (b_start, b_end) in enumerate(layout.branch_phys_ranges):
            pos_b = torch.arange(trunk_len + (b_end - b_start), dtype=torch.long, device=device)
            h_b = torch.cat([h[:trunk_len], h[b_start:b_end]], dim=0)
            if noncausal:
                for l in range(fork, n_layers - 1):
                    h_b = self._run_standard_layer(
                        layers[l],
                        h_b,
                        pos_b,
                        bidirectional=self._layer_bidir(l, layers[l]),
                    )
            if classify_last_layer_zones is not None:
                plan = classify_last_layer_zones(
                    total_tokens=h_b.shape[0],
                    cu_seqlens=[0, h_b.shape[0]],
                    readout_flat_indices=[h_b.shape[0] - 1],
                    bidirectional_readout=bidir_last,
                )
                h_b = self._pruned_last_layer(
                    layers[-1], h_b, plan, pos_b, bidirectional=bidir_last
                )
            else:
                h_b = self._run_standard_layer(
                    layers[-1], h_b, pos_b, bidirectional=bidir_last
                )
            probs, logits = self._readout_branch(
                h_b[-1:], option_ids[b], temps[b], readout_deterministic=readout_deterministic
            )
            results_p.append(probs)
            results_l.append(logits)
        return results_p, results_l

    def _separate_forward(
        self,
        packed: PackedTreeBatch,
        option_ids: List[Sequence[int]],
        temps: List[float],
        *,
        readout_deterministic: bool = True,
    ) -> Tuple[List[Tensor], List[Tensor]]:
        """M independent [trunk | branch] requests with FULL unpruned layers."""
        backbone = self._backbone()
        layers = list(backbone.layers)
        layout = packed.layout
        trunk_len = layout.trunk_len
        device = next(backbone.parameters()).device if any(True for _ in backbone.parameters()) else "cpu"
        flat_ids = torch.tensor(packed.flat_token_ids, dtype=torch.long, device=device)

        results_p: List[Tensor] = []
        results_l: List[Tensor] = []
        for b, (b_start, b_end) in enumerate(layout.branch_phys_ranges):
            ids_b = torch.cat([flat_ids[:trunk_len], flat_ids[b_start:b_end]])
            len_b = trunk_len + (b_end - b_start)
            pos_b = torch.arange(len_b, dtype=torch.long, device=device)
            h = backbone.embed_tokens(ids_b)
            for l, layer in enumerate(layers[:-1]):
                h = self._run_standard_layer(
                    layer, h, pos_b, bidirectional=self._layer_bidir(l, layer)
                )
            bidir_last = self._layer_bidir(len(layers) - 1, layers[-1])
            h = self._run_standard_layer(layers[-1], h, pos_b, bidirectional=bidir_last)
            probs, logits = self._readout_branch(
                h[-1:], option_ids[b], temps[b], readout_deterministic=readout_deterministic
            )
            results_p.append(probs)
            results_l.append(logits)
        return results_p, results_l

    def _readout_branch(
        self,
        hidden_row: Tensor,
        option_ids: Sequence[int],
        temperature: float,
        *,
        readout_deterministic: bool = True,
    ) -> Tuple[Tensor, Tensor]:
        backbone = self._backbone()
        ids = torch.tensor([list(option_ids)], dtype=torch.long, device=hidden_row.device)
        norm_mod = getattr(backbone, "norm", None)
        norm_weight = getattr(norm_mod, "weight", None)
        if norm_weight is not None:
            norm_weight = norm_weight.to(hidden_row.device)
        probs, logits = self.adapter.readout_op(
            hidden_row,
            ids,
            self.adapter.weight.to(hidden_row.device),
            norm_weight,
            eps=self.adapter.readout_eps,
            norm_add_unit_offset=self.adapter.norm_add_unit_offset,
            temperatures=float(temperature),
        )
        if readout_deterministic and not hidden_row.is_cuda:
            # Pin CPU fallback path to the exact fixed-tile sequential fp32 reduction order
            valid = ids >= 0
            temps_t = torch.tensor([float(temperature)], device=hidden_row.device)
            probs = deterministic_readout_softmax(logits, temps_t, valid)
        return probs[0], logits[0]

    def build_request_spec(self, request: DecisionTreeRequest) -> DecisionRequestSpec:
        """Assemble the frozen engine-side spec for one request."""
        if self.tokenizer is None:
            raise ValueError("A tokenizer callable is required to build request specs.")
        trunk_ids, _ = self._trunk_cache.get_or_tokenize(
            request.shared_state.cache_namespace, request.shared_state.content, self.tokenizer
        )
        branch_ids = [self._tokenize(b.rendered_suffix) for b in request.branches]
        eff_det_mode = (
            request.determinism_mode
            if request.determinism_mode is not None
            else self.determinism_mode
        )
        return DecisionRequestSpec(
            request_id="tree",
            readout_mode=request.branches[0].schema.readout.mode,
            option_token_ids=tuple(self._branch_option_ids(b) for b in request.branches),
            temperatures=tuple(float(b.schema.effective_temperature) for b in request.branches),
            branch_lengths=tuple(len(x) for x in branch_ids),
            trunk_length=len(trunk_ids),
            determinism_mode=eff_det_mode,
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
