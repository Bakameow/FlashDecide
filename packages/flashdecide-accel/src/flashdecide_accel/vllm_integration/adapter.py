"""Track 6: ``DecisionModelAdapter`` — non-invasive model wrapping.

Supports both:
- Real HuggingFace / vLLM backbones & CausalLMs (``Qwen3_5TextModel``,
  ``Qwen3_5Model``, ``D3Model``, ``Qwen3ForCausalLM``, ``Qwen2ForCausalLM``,
  ``LlamaForCausalLM``) with 3D ``[B, L, D]`` layer signatures, shared
  ``rotary_emb`` (including ``Qwen3_5`` 3D M-RoPE), hybrid ``linear_attention``
  + ``full_attention`` stacks, fused ``[2 * H_q * head_dim]`` gated ``q_proj``,
  and ``q_norm``/``k_norm`` ``nn.Module``s;
- Lightweight 2D duck-typed mini-transformer mocks used in CPU/GPU unit tests.
"""

from __future__ import annotations

import inspect
from typing import Any, Sequence, Tuple

import torch
from torch import Tensor

from flashdecide_accel.metadata import DecisionForwardMetadata

from ..ops.last_layer_prune.pruner import LastLayerReadoutPruner
from ..ops.last_layer_prune.zones import classify_last_layer_zones

try:
    from ..ops.fused_readout.op import FusedOptionReadoutOp
except ImportError:  # pragma: no cover - standalone fallback before Track 5 merge
    FusedOptionReadoutOp = None  # type: ignore[assignment]

__all__ = ["DecisionModelAdapter"]


def _fallback_readout(
    hidden_states: Tensor,
    option_token_ids: Tensor,
    vocab_weight: Tensor,
    norm_weight: Tensor | None,
    *,
    eps: float = 1e-6,
    norm_add_unit_offset: bool = False,
    temperatures: Tensor | float | None = None,
) -> Tuple[Tensor, Tensor]:
    x32 = hidden_states.float()
    if norm_weight is not None:
        rstd = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + eps)
        w = norm_weight.float()
        if norm_add_unit_offset:
            w = 1.0 + w
        x32 = (x32 * rstd) * w
    ids = option_token_ids.to(device=hidden_states.device, dtype=torch.long)
    valid = (ids >= 0) & (ids < vocab_weight.shape[0])
    safe_ids = torch.where(valid, ids, torch.zeros_like(ids))
    rows = vocab_weight.float()[safe_ids.reshape(-1)].view(
        hidden_states.shape[0], ids.shape[1], hidden_states.shape[1]
    )
    logits = torch.einsum("ncd,nd->nc", rows, x32)
    logits = torch.where(valid, logits, torch.full_like(logits, float("-inf")))
    if temperatures is None:
        t = torch.ones((hidden_states.shape[0], 1), device=hidden_states.device)
    elif isinstance(temperatures, (int, float)):
        t = torch.full((hidden_states.shape[0], 1), float(temperatures), device=hidden_states.device)
    else:
        t = temperatures.to(device=hidden_states.device, dtype=torch.float32).reshape(-1, 1)
    scaled = torch.where(valid, logits / t, torch.full_like(logits, float("-inf")))
    row_max = scaled.max(dim=-1, keepdim=True).values
    row_max = torch.where(torch.isinf(row_max), torch.zeros_like(row_max), row_max)
    exp = torch.where(valid, torch.exp(scaled - row_max), torch.zeros_like(scaled))
    probs = exp / exp.sum(dim=-1, keepdim=True).clamp_min(1e-38)
    return probs, logits


def _unwrap_backbone(model: Any) -> Any:
    """Resolve the inner text backbone exposing ``embed_tokens`` and ``layers``."""
    candidates = [
        model,
        getattr(model, "language_model", None),
        getattr(model, "model", None),
        getattr(getattr(model, "backbone", None), "language_model", None),
        getattr(model, "backbone", None),
        getattr(getattr(getattr(model, "runtime", None), "backbone", None), "language_model", None),
    ]
    for cand in candidates:
        if cand is not None and hasattr(cand, "layers") and hasattr(cand, "embed_tokens"):
            return cand
    raise ValueError(
        "model must expose `layers` and `embed_tokens` (directly or under `.model` / `.language_model`)."
    )


def _detect_add_unit_offset(model: Any, backbone: Any) -> bool:
    for obj in (model, backbone):
        flag = getattr(obj, "rms_norm_add_unit_offset", None)
        if flag is not None:
            return bool(flag)
        config = getattr(obj, "config", None)
        model_type = str(getattr(config, "model_type", "") or "")
        if "qwen3_5" in model_type or "qwen3.5" in model_type:
            return True
        cls = type(obj).__name__
        if "Qwen3_5" in cls or "Qwen35" in cls:
            return True
    norm_mod = getattr(backbone, "norm", None)
    if norm_mod is not None and "Qwen3_5" in type(norm_mod).__name__:
        return True
    return False


def _detect_attention_mode(model: Any, backbone: Any) -> str:
    for obj in (model, backbone):
        mode = getattr(obj, "attention_mode", None)
        if mode is not None:
            return str(mode)
        config = getattr(obj, "config", None)
        mode = getattr(config, "attention_mode", None) if config is not None else None
        if mode is not None:
            return str(mode)
        decision_cfg = getattr(obj, "decision_config", None)
        if isinstance(decision_cfg, dict) and decision_cfg.get("attention_mode"):
            return str(decision_cfg["attention_mode"])
    return "causal"


def _detect_first_full_attn_layer(model: Any, backbone: Any) -> int:
    for obj in (model, backbone, getattr(backbone, "config", None), getattr(model, "config", None)):
        if obj is None:
            continue
        val = getattr(obj, "first_full_attn_layer", None)
        if val is not None:
            return int(val)
        layer_types = getattr(obj, "layer_types", None)
        if isinstance(layer_types, (list, tuple)):
            for idx, kind in enumerate(layer_types):
                if kind == "full_attention":
                    return idx
    return 3


def _resolve_readout_weight(model: Any, backbone: Any, readout_weight: Tensor | None) -> Tuple[Tensor, bool]:
    if readout_weight is not None:
        return readout_weight, readout_weight.shape[0] <= 255
    for obj in (model, backbone, getattr(model, "runtime", None)):
        if obj is None:
            continue
        candidate = getattr(obj, "readout_weight", None)
        if candidate is None:
            readout_mod = getattr(obj, "readout", None)
            if isinstance(readout_mod, Tensor):
                candidate = readout_mod
            elif readout_mod is not None and hasattr(readout_mod, "weight"):
                candidate = readout_mod.weight
        if candidate is not None:
            return candidate, candidate.shape[0] <= 255
    for obj in (model, backbone):
        lm_head = getattr(obj, "lm_head", None)
        if lm_head is not None and hasattr(lm_head, "weight"):
            return lm_head.weight, False
    raise ValueError(
        "No readout weight found: pass readout_weight=... or expose "
        "model.readout.weight / model.lm_head.weight."
    )


def _accepts_kwarg(func: Any, name: str) -> bool:
    target = getattr(func, "forward", func)
    for candidate in (target, func):
        try:
            sig = inspect.signature(candidate)
            if name in sig.parameters:
                return True
        except (TypeError, ValueError):
            continue
    return False


class DecisionModelAdapter:
    """Non-invasive structured-decision forward for causal & hybrid LMs."""

    def __init__(
        self,
        model: Any,
        *,
        readout_weight: Tensor | None = None,
        readout_eps: float | None = None,
        norm_add_unit_offset: bool | None = None,
        attention_mode: str | None = None,
        use_triton: bool | None = None,
        kv_cache: Any = None,
    ) -> None:
        self.outer_model = model
        self.backbone = _unwrap_backbone(model)
        # Alias `self.model` to `self.backbone` for backwards-compatibility with callers inspecting `.layers`
        self.model = self.backbone
        self.weight, self.dedicated_readout = _resolve_readout_weight(
            model, self.backbone, readout_weight
        )
        norm_mod = getattr(self.backbone, "norm", None)
        inferred_eps = getattr(norm_mod, "eps", getattr(norm_mod, "variance_epsilon", 1e-6))
        self.readout_eps = float(inferred_eps if readout_eps is None else readout_eps)
        self.norm_add_unit_offset = (
            norm_add_unit_offset
            if norm_add_unit_offset is not None
            else _detect_add_unit_offset(model, self.backbone)
        )
        self.attention_mode = (
            attention_mode
            if attention_mode is not None
            else _detect_attention_mode(model, self.backbone)
        )
        if self.attention_mode not in ("causal", "noncausal_full_attention"):
            raise ValueError(
                f"attention_mode must be 'causal' or 'noncausal_full_attention', got {self.attention_mode!r}."
            )
        self.first_full_attn_layer = _detect_first_full_attn_layer(model, self.backbone)
        self.pruner = LastLayerReadoutPruner(use_triton=use_triton)
        self.readout_op = (
            FusedOptionReadoutOp(use_triton=use_triton)
            if FusedOptionReadoutOp is not None
            else _fallback_readout
        )
        self.kv_cache = kv_cache

    def _layer_bidirectional(self, layer_idx: int, layer: Any | None = None) -> bool:
        if self.attention_mode != "noncausal_full_attention":
            return False
        if layer is not None and getattr(layer, "block_type", None) == "linear_attention":
            return False
        return layer_idx >= self.first_full_attn_layer

    def compute_position_embeddings(
        self, h_2d: Tensor, position_ids_1d: Tensor
    ) -> Tuple[Tensor, Tensor] | None:
        """Compute ``(cos, sin)`` ``[1, T, rot_dim]`` when the backbone owns ``rotary_emb``."""
        rotary_emb = getattr(self.backbone, "rotary_emb", None)
        if rotary_emb is None or not callable(rotary_emb):
            return None
        h_3d = h_2d.unsqueeze(0)
        pos_2d = position_ids_1d.reshape(1, -1)
        cls_name = type(rotary_emb).__name__
        cfg = getattr(self.backbone, "config", None)
        rope_params = getattr(cfg, "rope_parameters", None) or getattr(cfg, "rope_scaling", None) or {}
        needs_mrope_3d = (
            "Qwen3_5" in cls_name
            or hasattr(rotary_emb, "mrope_section")
            or (isinstance(rope_params, dict) and "mrope_section" in rope_params)
        )
        if needs_mrope_3d:
            pos_3d = pos_2d.unsqueeze(0).expand(3, -1, -1)
            cos, sin = rotary_emb(h_3d, pos_3d)
        else:
            cos, sin = rotary_emb(h_3d, pos_2d)
        return cos, sin

    def _build_4d_additive_mask(
        self,
        seq_len: int,
        *,
        bidirectional: bool,
        dtype: torch.dtype,
        device: torch.device,
        branch_spans: Sequence[Tuple[int, int]] | None = None,
        trunk_len: int | None = None,
        positions: Tensor | None = None,
    ) -> Tensor:
        min_val = torch.finfo(dtype).min
        if branch_spans is None:
            if bidirectional:
                return torch.zeros((1, 1, seq_len, seq_len), dtype=dtype, device=device)
            causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))
            mask = torch.zeros((seq_len, seq_len), dtype=dtype, device=device)
            mask = mask.masked_fill(~causal, min_val)
            return mask.view(1, 1, seq_len, seq_len)

        t_len = trunk_len if trunk_len is not None else branch_spans[0][0]
        idx = torch.arange(seq_len, device=device)
        branch_id = torch.full((seq_len,), -1, dtype=torch.long, device=device)
        for b, (s, e) in enumerate(branch_spans):
            branch_id[s:e] = b
        bi = branch_id[:, None]
        bj = branch_id[None, :]
        allowed = torch.where(bi == -1, bj == -1, (bj == -1) | (bj == bi))
        if not bidirectional:
            pos = positions if positions is not None else idx
            allowed = allowed & (pos[None, :] <= pos[:, None])
        mask = torch.zeros((seq_len, seq_len), dtype=dtype, device=device)
        mask = mask.masked_fill(~allowed, min_val)
        return mask.view(1, 1, seq_len, seq_len)

    def run_standard_layer(
        self,
        layer: Any,
        h: Tensor,
        position_ids: Tensor,
        bidirectional: bool,
        *,
        cu_seqlens: Sequence[int] | None = None,
        branch_spans: Sequence[Tuple[int, int]] | None = None,
        trunk_len: int | None = None,
    ) -> Tensor:
        """Execute one non-final layer across both 2D mocks and 3D HuggingFace DecoderLayers."""
        # Path A: 2D duck-typed mock layers
        if _accepts_kwarg(layer, "bidirectional"):
            if branch_spans is not None and _accepts_kwarg(layer, "branch_spans"):
                return layer(
                    h,
                    position_ids=position_ids,
                    bidirectional=bidirectional,
                    branch_spans=branch_spans,
                )
            return layer(h, position_ids=position_ids, bidirectional=bidirectional)

        # Path B: Real 3D HuggingFace DecoderLayer (Qwen3_5, Qwen3, Qwen2, Llama)
        block_type = getattr(layer, "block_type", None)
        is_linear_recurrent = block_type == "linear_attention"

        # If tree-packed with branch_spans on a causal recurrent layer (e.g. Qwen3_5 Gated DeltaNet),
        # recurrent state must NOT bleed across branches: run trunk + each branch cleanly or per-[trunk|branch_b].
        if branch_spans is not None and is_linear_recurrent:
            t_len = trunk_len if trunk_len is not None else branch_spans[0][0]
            out = torch.empty_like(h)
            trunk_written = False
            for s, e in branch_spans:
                h_cat = torch.cat([h[:t_len], h[s:e]], dim=0)
                pos_cat = torch.cat([position_ids[:t_len], position_ids[s:e]], dim=0)
                pe_cat = self.compute_position_embeddings(h_cat, pos_cat)
                res_cat = self._call_hf_3d_layer(
                    layer, h_cat.unsqueeze(0), pos_cat.unsqueeze(0), pe_cat, attn_mask=None
                )
                if not trunk_written:
                    out[:t_len] = res_cat[0, :t_len]
                    trunk_written = True
                out[s:e] = res_cat[0, t_len:]
            return out

        # Ragged multi-sequence batch without branch_spans: run each sequence independently
        if cu_seqlens is not None and len(cu_seqlens) > 2 and branch_spans is None:
            chunks: list[Tensor] = []
            for a, b in zip(cu_seqlens[:-1], cu_seqlens[1:]):
                if b == a:
                    continue
                chunks.append(
                    self.run_standard_layer(
                        layer, h[a:b], position_ids[a:b], bidirectional
                    )
                )
            return torch.cat(chunks, dim=0) if chunks else h

        seq_len = h.shape[0]
        pe = self.compute_position_embeddings(h, position_ids)
        attn_mask = (
            None
            if is_linear_recurrent
            else self._build_4d_additive_mask(
                seq_len,
                bidirectional=bidirectional,
                dtype=h.dtype,
                device=h.device,
                branch_spans=branch_spans,
                trunk_len=trunk_len,
                positions=position_ids,
            )
        )
        res_3d = self._call_hf_3d_layer(
            layer, h.unsqueeze(0), position_ids.unsqueeze(0), pe, attn_mask=attn_mask
        )
        return res_3d[0]

    @staticmethod
    def _call_hf_3d_layer(
        layer: Any,
        h_3d: Tensor,
        pos_2d: Tensor,
        pe: Tuple[Tensor, Tensor] | None,
        attn_mask: Tensor | None,
    ) -> Tensor:
        kwargs: dict[str, Any] = {"attention_mask": attn_mask, "position_ids": pos_2d}
        if pe is not None and _accepts_kwarg(layer, "position_embeddings"):
            kwargs["position_embeddings"] = pe
        if _accepts_kwarg(layer, "use_cache"):
            kwargs["use_cache"] = False
        out = layer(h_3d, **kwargs)
        return out[0] if isinstance(out, tuple) else out

    # Alias for existing internal callers
    _run_standard_layer = run_standard_layer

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
        """Ragged structured-decision forward returning ``(probs, raw_logits)``."""
        device = input_ids.device
        total = int(input_ids.shape[0])
        h = self.backbone.embed_tokens(input_ids)
        seq_of = [0] * total
        for s in range(len(cu_seqlens) - 1):
            for t in range(cu_seqlens[s], cu_seqlens[s + 1]):
                seq_of[t] = s
        position_ids = torch.tensor(
            [t - cu_seqlens[seq_of[t]] for t in range(total)], dtype=torch.long, device=device
        )

        layers = list(self.backbone.layers)
        for idx, layer in enumerate(layers[:-1]):
            h = self.run_standard_layer(
                layer,
                h,
                position_ids,
                self._layer_bidirectional(idx, layer),
                cu_seqlens=cu_seqlens,
            )

        last_layer = layers[-1]
        bidirectional_last = self._layer_bidirectional(len(layers) - 1, last_layer)
        if enable_last_layer_pruning:
            plan = classify_last_layer_zones(
                total_tokens=total,
                cu_seqlens=cu_seqlens,
                readout_flat_indices=readout_flat_indices,
                kv_keep_flat_indices=kv_keep_flat_indices,
                bidirectional_readout=bidirectional_last,
            )
            pe_last = self.compute_position_embeddings(h, position_ids)
            h = self.pruner.forward_pruned(
                last_layer,
                h,
                plan,
                position_ids=position_ids,
                position_embeddings=pe_last,
                bidirectional=bidirectional_last,
                kv_cache=self.kv_cache,
                norm_eps=self.readout_eps,
                norm_add_unit_offset=self.norm_add_unit_offset,
            )
        else:
            h = self.run_standard_layer(
                last_layer,
                h,
                position_ids,
                bidirectional_last,
                cu_seqlens=cu_seqlens,
            )

        readout_idx = torch.as_tensor(list(readout_flat_indices), dtype=torch.long, device=device)
        hidden_ro = h[readout_idx]
        norm_mod = getattr(self.backbone, "norm", None)
        norm_weight = getattr(norm_mod, "weight", None)
        weight = self.weight.to(device)
        if norm_weight is not None:
            norm_weight = norm_weight.to(device)
        return self.readout_op(
            hidden_ro,
            option_token_ids.to(device),
            weight,
            norm_weight,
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
        classify_last_layer_zones(
            total_tokens=total_tokens,
            cu_seqlens=cu_seqlens,
            readout_flat_indices=readout_flat_indices,
            kv_keep_flat_indices=kv_keep_flat_indices,
            bidirectional_readout=self._layer_bidirectional(len(self.backbone.layers) - 1),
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
