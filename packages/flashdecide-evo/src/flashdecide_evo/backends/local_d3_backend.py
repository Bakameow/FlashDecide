"""Track 1 (optional): ``LocalD3TransformersBackend`` — local GPU System 1.

Supports both:

1. **Packaged ``d3`` checkpoints** (``vllm-sr/d3-mini``, ``vllm-sr/d3-flash``
   with ``decision_config.json`` + ``readout.safetensors``): delegates batched
   backbone + ``noncausal_full_attention`` / ``causal`` readout directly to
   ``D3Model.runtime.logits(sequences, counts)`` in FP32 while preserving the
   byte-exact ``d3-code-readout-v1`` prompt format and supporting schema-level
   temperature scaling;
2. **Generic HuggingFace CausalLMs / Backbones**: left-padded batched forward
   with final-token pooling (``last_hidden_state[:, -1]``) and FP32 dot-product
   against either ``readout.safetensors`` or single-token answer-code rows from
   ``lm_head.weight``.

Heavy imports are deferred so CPU-only CI tiers never import torch/transformers.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from flashdecide_protocol import (
    BackendCapabilities,
    BatchEvaluationResult,
    BranchDecisionResult,
    DecisionBackend,
    DecisionBranch,
    DecisionTreeRequest,
    DecisionTreeResponse,
    LayoutOrder,
    LabeledSample,
    ReadoutMode,
    SharedState,
    TypedOptionSchema,
)

from .renderers import AnswerCodePromptRenderer, D3_SYSTEM_MESSAGE, answer_code_for_index

__all__ = ["LocalD3TransformersBackend"]


class LocalD3TransformersBackend(DecisionBackend):
    """Local ``d3`` or generic HF CausalLM inference backend with batching & cache."""

    def __init__(
        self,
        model_path: str,
        *,
        device: str = "cuda",
        dtype: str = "bfloat16",
        template_id: str = "d3-code-readout-v1",
        batch_size: int = 8,
    ) -> None:
        try:
            import torch
            from safetensors.torch import load_file
            from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - CPU CI tier
            raise ImportError(
                "LocalD3TransformersBackend requires torch, transformers and safetensors."
            ) from exc

        if batch_size < 1:
            raise ValueError("batch_size must be >= 1.")

        self._torch = torch
        if str(device) == "cuda":
            idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
            device = f"cuda:{idx}"
        self.device = str(device)
        self.batch_size = int(batch_size)
        self.template_id = template_id
        self.renderer = AnswerCodePromptRenderer()
        self._cache: Dict[Tuple[str, str, str], BranchDecisionResult] = {}

        local_dir = Path(model_path).expanduser()
        is_local_d3 = local_dir.is_dir() and (local_dir / "decision_config.json").is_file()
        self._d3_runtime: Any = None
        self.readout_weight: Any = None
        self._uses_dedicated_readout = False
        self._checkpoint_temperature = 1.0

        torch_dtype = getattr(torch, dtype)
        loaded_model = None
        if is_local_d3 or not local_dir.exists():
            try:
                loaded_model = AutoModel.from_pretrained(
                    model_path,
                    trust_remote_code=True,
                    device=device,
                    batch_size=self.batch_size,
                )
            except TypeError:
                loaded_model = None

        if loaded_model is not None and getattr(loaded_model, "runtime", None) is not None:
            self.model = loaded_model
            self._d3_runtime = loaded_model.runtime
            self.tokenizer = self._d3_runtime.tokenizer
            self._uses_dedicated_readout = True
            self._checkpoint_temperature = float(getattr(self._d3_runtime, "temperature", 1.0))
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
            if getattr(self.tokenizer, "pad_token_id", None) is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            readout_path = local_dir / "readout.safetensors"
            config_path = local_dir / "decision_config.json"
            if readout_path.is_file():
                self.model = AutoModel.from_pretrained(
                    model_path,
                    dtype=torch_dtype,
                    trust_remote_code=True,
                ).to(device).eval()
                tensors = load_file(str(readout_path))
                self.readout_weight = tensors["weight"].to(device=device, dtype=torch.float32)
                self._uses_dedicated_readout = True
                if config_path.is_file():
                    cfg = json.loads(config_path.read_text(encoding="utf-8"))
                    self._checkpoint_temperature = float(cfg.get("temperature", 1.0))
            else:
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    dtype=torch_dtype,
                    trust_remote_code=True,
                ).to(device).eval()
                output_emb = self.model.get_output_embeddings()
                if output_emb is None or getattr(output_emb, "weight", None) is None:
                    raise ValueError(
                        f"Model under {model_path!r} exposes neither readout.safetensors nor output embeddings."
                    )
                self.readout_weight = output_emb.weight.detach().to(device=device, dtype=torch.float32)
                self._uses_dedicated_readout = False

    # ------------------------------------------------------------------ #
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            supports_tree_packing=False,
            supports_option_span_readout=False,
            returns_raw_option_logits=True,
            supports_readout_determinism=True,
        )

    # ------------------------------------------------------------------ #
    def _schema_for_render(self, schema: TypedOptionSchema) -> TypedOptionSchema:
        """Bind ``template_id`` when running against a dedicated ``d3`` model."""
        if (
            self._uses_dedicated_readout
            and self.template_id
            and schema.readout.template_id != self.template_id
        ):
            return replace(
                schema,
                readout=replace(schema.readout, template_id=self.template_id),
            )
        return schema

    def _encode_prompt(self, full_text: str) -> List[int]:
        """Convert rendered prompt text into chat-templated token IDs without duplicating system text."""
        prefix = f"{D3_SYSTEM_MESSAGE}\n\n"
        if full_text.startswith(prefix):
            system_msg = D3_SYSTEM_MESSAGE
            user_msg = full_text[len(prefix) :]
        else:
            system_msg = D3_SYSTEM_MESSAGE if self._uses_dedicated_readout else ""
            user_msg = full_text

        messages = []
        if system_msg:
            messages.append({"role": "system", "content": system_msg})
        messages.append({"role": "user", "content": user_msg})

        if hasattr(self.tokenizer, "apply_chat_template") and getattr(
            self.tokenizer, "chat_template", None
        ):
            try:
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        else:
            prompt = f"{system_msg}\n\n{user_msg}".strip()
        return list(self.tokenizer.encode(prompt, add_special_tokens=False))

    def _option_row_indices(self, schema: TypedOptionSchema) -> List[int]:
        n_opts = len(schema.option_keys)
        if self._uses_dedicated_readout:
            return list(range(n_opts))
        codes = schema.readout.answer_codes or {
            k: answer_code_for_index(i) for i, k in enumerate(schema.option_keys)
        }
        row_ids: List[int] = []
        for i, key in enumerate(schema.option_keys):
            code = codes.get(key, answer_code_for_index(i))
            toks = self.tokenizer.encode(code, add_special_tokens=False)
            if not toks:
                raise ValueError(f"Tokenizer produced empty token sequence for code {code!r}.")
            row_ids.append(int(toks[-1]))
        return row_ids

    def _batch_raw_logits(
        self, texts: Sequence[str], schemas: Sequence[TypedOptionSchema]
    ) -> List[Dict[str, float]]:
        if not texts:
            return []
        torch = self._torch
        sequences = [self._encode_prompt(t) for t in texts]
        counts = [len(s.option_keys) for s in schemas]

        out_dicts: List[Dict[str, float]] = []
        for start in range(0, len(sequences), self.batch_size):
            seq_chunk = sequences[start : start + self.batch_size]
            cnt_chunk = counts[start : start + self.batch_size]
            sch_chunk = schemas[start : start + self.batch_size]

            if self._d3_runtime is not None:
                logits_tensor = self._d3_runtime.logits(seq_chunk, cnt_chunk)
                rows_cpu = logits_tensor.detach().float().cpu().tolist()
                for row, schema in zip(rows_cpu, sch_chunk):
                    out_dicts.append(
                        {k: float(row[i]) for i, k in enumerate(schema.option_keys)}
                    )
            else:
                pad_id = int(getattr(self.tokenizer, "pad_token_id", None) or 0)
                width = max(len(s) for s in seq_chunk)
                ids = torch.full((len(seq_chunk), width), pad_id, dtype=torch.long)
                mask = torch.zeros((len(seq_chunk), width), dtype=torch.long)
                for idx, seq in enumerate(seq_chunk):
                    ids[idx, width - len(seq) :] = torch.as_tensor(seq, dtype=torch.long)
                    mask[idx, width - len(seq) :] = 1
                ids = ids.to(self.device)
                mask = mask.to(self.device)
                with torch.no_grad():
                    backbone = getattr(self.model, "model", None) or self.model
                    model_out = backbone(input_ids=ids, attention_mask=mask, use_cache=False)
                    hidden = model_out.last_hidden_state[:, -1].float()  # [B, D], already normed
                    for b_idx, schema in enumerate(sch_chunk):
                        row_idx = self._option_row_indices(schema)
                        w_rows = self.readout_weight[row_idx]  # [|C|, D] in float32
                        vec = (w_rows @ hidden[b_idx]).detach().cpu().tolist()
                        out_dicts.append(
                            {k: float(vec[i]) for i, k in enumerate(schema.option_keys)}
                        )
        return out_dicts

    def _build_branch_result(
        self,
        raw: Dict[str, float],
        schema: TypedOptionSchema,
        branch_id: str,
        with_raw: bool,
    ) -> BranchDecisionResult:
        temp = self._checkpoint_temperature * schema.effective_temperature
        values = [raw[k] / temp for k in schema.option_keys]
        top = max(values)
        exps = [math.exp(v - top) for v in values]
        total = sum(exps)
        probs = {k: exps[i] / total for i, k in enumerate(schema.option_keys)}
        return BranchDecisionResult(
            branch_id=branch_id,
            probs=probs,
            target_prob=schema.aggregate_target_prob(probs),
            raw_logits=raw if with_raw else None,
        )

    # ------------------------------------------------------------------ #
    def decide_tree(self, request: DecisionTreeRequest) -> DecisionTreeResponse:
        texts: List[str] = []
        schemas: List[TypedOptionSchema] = []
        for branch in request.branches:
            if branch.rendered_suffix is None:
                raise ValueError(f"Branch {branch.branch_id!r} lacks rendered_suffix.")
            texts.append(request.shared_state.content + branch.rendered_suffix)
            schemas.append(branch.schema)

        raw_list = self._batch_raw_logits(texts, schemas)
        results = [
            self._build_branch_result(
                raw,
                branch.schema,
                branch.branch_id,
                request.return_raw_logits,
            )
            for raw, branch in zip(raw_list, request.branches)
        ]
        return DecisionTreeResponse(
            results=tuple(results),
            prefix_cache_hit=False,
            readout_mode=(
                request.branches[0].schema.readout.mode
                if request.branches
                else ReadoutMode.ANSWER_CODE
            ),
        )

    def evaluate_schema(
        self,
        schema: TypedOptionSchema,
        samples: Sequence[LabeledSample],
        *,
        return_raw_logits: bool = True,
        layout_order: LayoutOrder = LayoutOrder.STATE_FIRST,
    ) -> BatchEvaluationResult:
        fingerprint = schema.content_fingerprint()
        render_schema = self._schema_for_render(schema)
        per_sample: Dict[str, BranchDecisionResult] = {}

        uncached_samples: List[LabeledSample] = []
        uncached_texts: List[str] = []
        seen_uncached: set[str] = set()

        for sample in samples:
            cache_key = (fingerprint, layout_order.value, sample.sample_id)
            cached = self._cache.get(cache_key)
            if cached is not None:
                per_sample[sample.sample_id] = (
                    cached
                    if return_raw_logits
                    else BranchDecisionResult(
                        branch_id=cached.branch_id,
                        probs=cached.probs,
                        target_prob=cached.target_prob,
                        raw_logits=None,
                    )
                )
            elif sample.sample_id not in seen_uncached:
                seen_uncached.add(sample.sample_id)
                rendered = self.renderer.render(sample.text, render_schema, layout_order)
                uncached_samples.append(sample)
                uncached_texts.append(rendered.trunk_text + rendered.branch_suffix_text)

        if uncached_samples:
            raw_list = self._batch_raw_logits(
                uncached_texts, [schema] * len(uncached_samples)
            )
            for sample, raw in zip(uncached_samples, raw_list):
                full_res = self._build_branch_result(
                    raw, schema, sample.sample_id, with_raw=True
                )
                cache_key = (fingerprint, layout_order.value, sample.sample_id)
                self._cache[cache_key] = full_res
                per_sample[sample.sample_id] = (
                    full_res
                    if return_raw_logits
                    else BranchDecisionResult(
                        branch_id=full_res.branch_id,
                        probs=full_res.probs,
                        target_prob=full_res.target_prob,
                        raw_logits=None,
                    )
                )

        return BatchEvaluationResult(
            schema_fingerprint=fingerprint,
            per_sample=per_sample,
        )
