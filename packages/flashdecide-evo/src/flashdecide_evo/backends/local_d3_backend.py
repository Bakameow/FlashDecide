"""Track 1 (optional): ``LocalD3TransformersBackend`` — local GPU System 1.

Loads a ``d3`` checkpoint (or any causal LM exposing ``embed_tokens`` /
``layers`` / ``norm`` plus a ``readout.safetensors`` matrix) via
``AutoModel(..., trust_remote_code=True)`` so Tracks 1–4 can run REAL
``d3-mini`` / ``d3-flash`` evolution on ``uburst_209`` before any vLLM
acceleration lands. Heavy imports are deferred; the backend raises a clear
error when torch/transformers are absent (CPU CI never imports it).

Readout numerics follow the frozen d3 contract: bf16 backbone, fp32
dot-product + temperature softmax, ``option_token_ids = arange(|C|)`` into
the ``[255, D]`` readout matrix, ``(1 + w)`` RMSNorm.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Sequence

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
    SharedState,
    TypedOptionSchema,
)

from .renderers import AnswerCodePromptRenderer, D3_SYSTEM_MESSAGE

__all__ = ["LocalD3TransformersBackend"]


class LocalD3TransformersBackend(DecisionBackend):
    """Local ``d3`` inference via transformers (optional GPU dependency)."""

    def __init__(
        self,
        model_path: str,
        *,
        device: str = "cuda",
        dtype: str = "bfloat16",
        template_id: str = "d3-code-readout-v1",
    ) -> None:
        try:
            import torch
            from safetensors.torch import load_file
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - CPU CI tier
            raise ImportError(
                "LocalD3TransformersBackend requires torch, transformers and safetensors."
            ) from exc
        self._torch = torch
        self.template_id = template_id
        self.renderer = AnswerCodePromptRenderer(system_message=D3_SYSTEM_MESSAGE)

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        torch_dtype = getattr(torch, dtype)
        self.model = AutoModel.from_pretrained(
            model_path, torch_dtype=torch_dtype, trust_remote_code=True
        ).to(device).eval()
        self.device = device

        readout_path = Path(model_path) / "readout.safetensors"
        config_path = Path(model_path) / "decision_config.json"
        if readout_path.exists():
            tensors = load_file(str(readout_path))
            self.readout_weight = tensors["weight"].to(device=device, dtype=torch.float32)
        else:
            lm_head = getattr(self.model, "lm_head", None)
            if lm_head is None:
                raise ValueError(f"No readout.safetensors or lm_head under {model_path}.")
            self.readout_weight = lm_head.weight.to(device=device, dtype=torch.float32)
        self.add_unit_offset = True
        if config_path.exists():
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
            self.add_unit_offset = bool(cfg.get("rms_norm_add_unit_offset", True))

    # ------------------------------------------------------------------ #
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            supports_tree_packing=False,
            supports_option_span_readout=False,
            returns_raw_option_logits=True,
            supports_readout_determinism=True,
        )

    # ------------------------------------------------------------------ #
    def _score(self, text: str, schema: TypedOptionSchema) -> Dict[str, float]:
        """Final-token readout: fp32 dot + temperature softmax (d3 contract)."""
        torch = self._torch
        messages = [
            {"role": "system", "content": D3_SYSTEM_MESSAGE},
            {"role": "user", "content": text},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        ids = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model(**ids)
            hidden = out.last_hidden_state[0, -1]  # pooling="last"
            norm_mod = getattr(self.model, "norm", None)
            weight = getattr(norm_mod, "weight", None)
            if weight is None:
                weight = torch.ones_like(hidden)
            x32 = hidden.float()
            x32 = x32 * torch.rsqrt(x32.pow(2).mean() + 1e-6)
            w = weight.float()
            if self.add_unit_offset:
                w = 1.0 + w
            n_opts = len(schema.option_keys)
            rows = self.readout_weight[:n_opts]  # arange(|C|) row convention
            logits = (rows @ x32 * w).tolist()
        temp = schema.effective_temperature
        return {key: float(logits[i]) for i, key in enumerate(schema.option_keys)}

    def _decide(self, text: str, schema: TypedOptionSchema, branch_id: str, with_raw: bool):
        raw = self._score(text, schema)
        temp = schema.effective_temperature
        values = [raw[k] / temp for k in schema.option_keys]
        top = max(values)
        exps = [pow(2.718281828459045, v - top) for v in values]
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
        results = []
        for branch in request.branches:
            if branch.rendered_suffix is None:
                raise ValueError(f"Branch {branch.branch_id!r} lacks rendered_suffix.")
            text = request.shared_state.content + branch.rendered_suffix
            results.append(
                self._decide(text, branch.schema, branch.branch_id, request.return_raw_logits)
            )
        return DecisionTreeResponse(
            results=tuple(results),
            prefix_cache_hit=False,
            readout_mode=request.branches[0].schema.readout.mode,
        )

    def evaluate_schema(
        self,
        schema: TypedOptionSchema,
        samples: Sequence[LabeledSample],
        *,
        return_raw_logits: bool = True,
        layout_order: LayoutOrder = LayoutOrder.STATE_FIRST,
    ) -> BatchEvaluationResult:
        per_sample = {}
        for sample in samples:
            rendered = self.renderer.render(sample.text, schema, layout_order)
            branch = DecisionBranch(
                branch_id=sample.sample_id, schema=schema, rendered_suffix=rendered.branch_suffix_text
            )
            request = DecisionTreeRequest(
                shared_state=SharedState(content=sample.text),
                branches=(branch,),
                return_raw_logits=return_raw_logits,
            )
            per_sample[sample.sample_id] = self.decide_tree(request).results[0]
        return BatchEvaluationResult(
            schema_fingerprint=schema.content_fingerprint(), per_sample=per_sample
        )
