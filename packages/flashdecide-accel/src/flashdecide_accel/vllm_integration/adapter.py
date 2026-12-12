"""Track 6: ``DecisionModelAdapter`` — non-invasive model wrapping.

Wraps any duck-typed causal LM (HF ``Qwen2``/``Qwen3``/``Llama``
``CausalLM`` with ``lm_head``, or ``d3``-style ``Qwen3_5Model`` backbones with
a dedicated ``readout.safetensors`` ``[255, D]`` matrix, ``(1 + w)`` RMSNorm
and gated attention — see docs/D3_VLLM_BASELINE.md §2.3) **without copying
or monkey-patching model source files**:

1. ``embed_tokens`` + ``layers[:-1]`` execute untouched (vLLM's scheduler
   keeps full control of continuous batching);
2. only ``layers[-1]`` is executed through
   :class:`~flashdecide_accel.ops.last_layer_prune.pruner.LastLayerReadoutPruner`
   under a 3-zone plan, collapsing ``d3`` layer 31 from ``O(L^2)``
   bidirectional matrix attention to ``O(L)`` single-query attention and
   its FFN/projections from ``O(L)`` to ``O(N_readout)`` with 100%
   mathematical equivalence in both ``"causal"`` and
   ``"noncausal_full_attention"`` modes;
3. the final RMSNorm is fused into ``FusedOptionReadoutOp`` (norm happens in
   registers, never written back to HBM).

The ``forward_decision`` entry point is model-agnostic and runs on CPU mock
mini-transformers (unit tests) as well as GPU checkpoints (duck-typed
``model.embed_tokens``/``model.layers``/``model.norm`` protocol).
"""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
from torch import Tensor

from flashdecide_accel.metadata import DecisionForwardMetadata

from ..ops.fused_readout.op import FusedOptionReadoutOp
from ..ops.last_layer_prune.pruner import LastLayerReadoutPruner
from ..ops.last_layer_prune.zones import classify_last_layer_zones

__all__ = ["DecisionModelAdapter"]


def _detect_add_unit_offset(model) -> bool:
    flag = getattr(model, "rms_norm_add_unit_offset", None)
    if flag is not None:
        return bool(flag)
    config = getattr(model, "config", None)
    model_type = str(getattr(config, "model_type", "") or "")
    if "qwen3_5" in model_type or "qwen3.5" in model_type:
        return True
    cls = type(model).__name__
    return "Qwen3_5" in cls or "Qwen35" in cls


def _detect_attention_mode(model) -> str:
    mode = getattr(model, "attention_mode", None)
    if mode is None:
        config = getattr(model, "config", None)
        mode = getattr(config, "attention_mode", None) if config is not None else None
    if mode is None:
        decision_cfg = getattr(model, "decision_config", None)
        if isinstance(decision_cfg, dict):
            mode = decision_cfg.get("attention_mode")
    return str(mode) if mode else "causal"


def _detect_first_full_attn_layer(model) -> int:
    for source in (model, getattr(model, "config", None)):
        val = getattr(source, "first_full_attn_layer", None)
        if val is not None:
            return int(val)
    return 3  # d3 Qwen3.5 hybrid stack default (docs/D3_VLLM_BASELINE.md §2.3)


def _resolve_readout_weight(model, readout_weight: Tensor | None) -> Tuple[Tensor, bool]:
    """Return ``(weight, dedicated)`` for the readout matrix.

    ``dedicated=True`` marks the ``d3`` ``readout.safetensors`` ``[255, D]``
    convention where option index == row index.
    """
    if readout_weight is not None:
        return readout_weight, readout_weight.shape[0] <= 255
    candidate = getattr(model, "readout_weight", None)
    if candidate is None:
        readout_mod = getattr(model, "readout", None)
        if readout_mod is not None and hasattr(readout_mod, "weight"):
            candidate = readout_mod.weight
    if candidate is not None:
        return candidate, candidate.shape[0] <= 255
    lm_head = getattr(model, "lm_head", None)
    if lm_head is not None and hasattr(lm_head, "weight"):
        return lm_head.weight, False
    raise ValueError(
        "No readout weight found: pass readout_weight=... or expose "
        "model.readout.weight / model.lm_head.weight."
    )


class DecisionModelAdapter:
    """Non-invasive structured-decision forward for causal LMs."""

    def __init__(
        self,
        model,
        *,
        readout_weight: Tensor | None = None,
        readout_eps: float = 1e-6,
        norm_add_unit_offset: bool | None = None,
        attention_mode: str | None = None,
        use_triton: bool | None = None,
        kv_cache=None,
    ) -> None:
        if not hasattr(model, "layers") or not hasattr(model, "embed_tokens"):
            raise ValueError("model must expose `layers` and `embed_tokens`.")
        self.model = model
        self.weight, self.dedicated_readout = _resolve_readout_weight(model, readout_weight)
        self.readout_eps = readout_eps
        self.norm_add_unit_offset = (
            norm_add_unit_offset
            if norm_add_unit_offset is not None
            else _detect_add_unit_offset(model)
        )
        self.attention_mode = attention_mode if attention_mode is not None else _detect_attention_mode(model)
        if self.attention_mode not in ("causal", "noncausal_full_attention"):
            raise ValueError(
                f"attention_mode must be 'causal' or 'noncausal_full_attention', got {self.attention_mode!r}."
            )
        self.first_full_attn_layer = _detect_first_full_attn_layer(model)
        self.pruner = LastLayerReadoutPruner(use_triton=use_triton)
        self.readout_op = FusedOptionReadoutOp(use_triton=use_triton)
        self.kv_cache = kv_cache

    # ------------------------------------------------------------------ #
    def _layer_bidirectional(self, layer_idx: int) -> bool:
        if self.attention_mode != "noncausal_full_attention":
            return False
        return layer_idx >= self.first_full_attn_layer

    def _run_standard_layer(self, layer, h: Tensor, position_ids: Tensor, bidirectional: bool) -> Tensor:
        """Duck-typed full decoder-layer forward.

        Layers are called as ``layer(h, position_ids=..., bidirectional=...)``;
        mock layers implement this signature while HF-style modules wrapped
        by vLLM expose the equivalent through their own forward.
        """
        return layer(h, position_ids=position_ids, bidirectional=bidirectional)

    def forward_decision(
        self,
        input_ids: Tensor,
        cu_seqlens: Sequence[int],
        readout_flat_indices: Sequence[int],
        option_token_ids: Tensor,
        *,
        temperatures: Tensor | float | None = None,
        enable_last_layer_pruning: bool = True,
        kv_keep_flat_indices: Sequence[int] = (),
    ) -> Tuple[Tensor, Tensor]:
        """Ragged structured-decision forward returning ``(probs, raw_logits)``.

        Args:
            input_ids: ``[T]`` flat token ids of the ragged batch.
            cu_seqlens: ragged boundaries (``len == n_seqs + 1``).
            readout_flat_indices: readout token per sequence (``d3``
                ``pooling="last"`` → final token; mixed batches list the
                current decode token of autoregressive requests too).
            option_token_ids: ``[N_readout, C]`` rows into the readout matrix
                (``arange(|C|)`` for dedicated ``d3`` readout).
        """
        device = input_ids.device
        total = int(input_ids.shape[0])
        h = self.model.embed_tokens(input_ids)
        seq_of = [0] * total
        for s in range(len(cu_seqlens) - 1):
            for t in range(cu_seqlens[s], cu_seqlens[s + 1]):
                seq_of[t] = s
        position_ids = torch.tensor(
            [t - cu_seqlens[seq_of[t]] for t in range(total)], dtype=torch.long, device=device
        )

        layers = list(self.model.layers)
        for idx, layer in enumerate(layers[:-1]):
            h = self._run_standard_layer(layer, h, position_ids, self._layer_bidirectional(idx))

        bidirectional_last = self._layer_bidirectional(len(layers) - 1)
        if enable_last_layer_pruning:
            plan = classify_last_layer_zones(
                total_tokens=total,
                cu_seqlens=cu_seqlens,
                readout_flat_indices=readout_flat_indices,
                kv_keep_flat_indices=kv_keep_flat_indices,
                bidirectional_readout=bidirectional_last,
            )
            h = self.pruner.forward_pruned(
                layers[-1],
                h,
                plan,
                position_ids=position_ids,
                bidirectional=bidirectional_last,
                kv_cache=self.kv_cache,
                norm_add_unit_offset=self.norm_add_unit_offset,
            )
        else:
            h = self._run_standard_layer(
                layers[-1], h, position_ids, bidirectional_last
            )

        readout_idx = torch.as_tensor(list(readout_flat_indices), dtype=torch.long, device=device)
        hidden_ro = h[readout_idx]
        norm_mod = getattr(self.model, "norm", None)
        norm_weight = getattr(norm_mod, "weight", None)
        if norm_weight is None:
            norm_weight = torch.ones(hidden_ro.shape[1], device=device, dtype=hidden_ro.dtype)
        # Device-robustness: plain-tensor weights may lag behind a .to(device) move.
        weight = self.weight.to(device)
        norm_weight = norm_weight.to(device)
        return self.readout_op(
            hidden_ro,
            option_token_ids.to(device),
            weight,
            norm_weight.to(device),
            eps=self.readout_eps,
            norm_add_unit_offset=self.norm_add_unit_offset,
            temperatures=temperatures,
        )

    def build_metadata(
        self,
        total_tokens: int,
        cu_seqlens: Sequence[int],
        readout_flat_indices: Sequence[int],
        padded_option_token_ids: Sequence[Sequence[int]],
        *,
        kv_keep_flat_indices: Sequence[int] = (),
    ) -> DecisionForwardMetadata:
        """Assemble the frozen sidecar contract for engine-side integrations."""
        plan = classify_last_layer_zones(
            total_tokens=total_tokens,
            cu_seqlens=cu_seqlens,
            readout_flat_indices=readout_flat_indices,
            kv_keep_flat_indices=kv_keep_flat_indices,
            bidirectional_readout=self._layer_bidirectional(len(self.model.layers) - 1),
        )
        return DecisionForwardMetadata(
            total_tokens=total_tokens,
            num_readouts=len(readout_flat_indices),
            max_options=max(len(ids) for ids in padded_option_token_ids),
            readout_flat_indices=tuple(int(i) for i in readout_flat_indices),
            kv_keep_flat_indices=tuple(int(i) for i in kv_keep_flat_indices),
            padded_option_token_ids=tuple(tuple(int(x) for x in ids) for ids in padded_option_token_ids),
            has_mixed_autoregressive_requests=False,
        )

    __call__ = forward_decision
