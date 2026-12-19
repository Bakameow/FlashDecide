"""Track 1: ``DeterministicMockDecisionBackend`` — hash-based System 1 simulator.

Replaces a real decision model in unit/integration tests with a fully
deterministic keyword/feature-hash logit simulator: char 3-gram + word
unigram features are projected through SHA-256 into a fixed-width signed
vector, per-option weights are derived from the option KEY + DESCRIPTION
texts, and probabilities are a temperature softmax in float64. Revising an
option description therefore moves the probabilities — exactly what the
evolution loop needs to exercise.

Pure stdlib (hashlib/math) — no numpy, no torch, no network.
"""

from __future__ import annotations

import hashlib
import math
from typing import Dict, Mapping, Sequence, Tuple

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
    TypedOptionSchema,
)

from .renderers import AnswerCodePromptRenderer

__all__ = ["DeterministicMockDecisionBackend"]

_FEATURE_DIM = 512


def _token_bucket(token: str, salt: str) -> Tuple[int, float]:
    digest = hashlib.sha256(f"{salt}|{token}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "little") % _FEATURE_DIM
    sign = 1.0 if digest[4] & 1 else -1.0
    return bucket, sign


def _embed(text: str, salt: str) -> list[float]:
    vec = [0.0] * _FEATURE_DIM
    normalized = " ".join((text or "").lower().split())
    tokens: list[str] = normalized.split()
    grams = tokens + [
        normalized[i : i + 3] for i in range(max(0, len(normalized) - 2))
    ]
    for tok in tokens + grams:
        bucket, sign = _token_bucket(tok, salt)
        vec[bucket] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _bias(option_key: str) -> float:
    raw = int.from_bytes(hashlib.sha256(f"bias|{option_key}".encode()).digest()[:4], "little")
    return (raw / 0xFFFFFFFF - 0.5) * 0.05


class DeterministicMockDecisionBackend(DecisionBackend):
    """Deterministic System 1 backend for offline tests & benchmarks."""

    def __init__(self, *, renderer: AnswerCodePromptRenderer | None = None) -> None:
        self.renderer = renderer or AnswerCodePromptRenderer()
        self._cache: Dict[Tuple[str, str], BranchDecisionResult] = {}

    # ------------------------------------------------------------------ #
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            supports_tree_packing=True,
            supports_option_span_readout=False,
            returns_raw_option_logits=True,
            supports_readout_determinism=True,
        )

    # ------------------------------------------------------------------ #
    def score_text(self, text: str, schema: TypedOptionSchema) -> Dict[str, float]:
        """Raw (pre-temperature) option logits for one text under ``schema``.

        Two deterministic channels: (a) hashed n-gram embedding dot, and
        (b) a token-overlap term — description tokens literally present in
        the state raise that option's logit, so revising descriptions with
        discriminative vocabulary moves probabilities in a controllable,
        semantically meaningful direction.
        """
        state_emb = _embed(text, "state")
        state_tokens = set((text or "").lower().split())
        logits: Dict[str, float] = {}
        for key in schema.option_keys:
            description = schema.option_descriptions[key]
            option_emb = _embed(f"{key}: {description}", f"option:{key}")
            overlap = len(state_tokens & set(description.lower().split()))
            logits[key] = _dot(state_emb, option_emb) * 0.5 + _bias(key) + 1.0 * overlap
        return logits

    def decide_branch(
        self, rendered_text: str, schema: TypedOptionSchema
    ) -> BranchDecisionResult:
        raw = self.score_text(rendered_text, schema)
        temp = schema.effective_temperature
        values = [raw[k] / temp for k in schema.option_keys]
        top = max(values)
        exps = [math.exp(v - top) for v in values]
        total = sum(exps)
        probs = {k: exps[i] / total for i, k in enumerate(schema.option_keys)}
        return BranchDecisionResult(
            branch_id="single",
            probs=probs,
            target_prob=schema.aggregate_target_prob(probs),
            raw_logits=raw,
        )

    # ------------------------------------------------------------------ #
    def decide_tree(self, request: DecisionTreeRequest) -> DecisionTreeResponse:
        results = []
        for branch in request.branches:
            if branch.rendered_suffix is None:
                raise ValueError(
                    f"Branch {branch.branch_id!r} needs rendered_suffix; use a PromptRenderer first."
                )
            # The mock consumes the schema object directly and scores the
            # STATE text only (a real backend needs the full rendered prompt;
            # embedding both option descriptions here would drown the
            # overlap signal the evolution loop relies on).
            text = request.shared_state.content
            res = self.decide_branch(text, branch.schema)
            results.append(
                BranchDecisionResult(
                    branch_id=branch.branch_id,
                    probs=res.probs,
                    target_prob=res.target_prob,
                    raw_logits=res.raw_logits if request.return_raw_logits else None,
                )
            )
        return DecisionTreeResponse(
            results=tuple(results),
            prefix_cache_hit=False,
            readout_mode=request.branches[0].schema.readout.mode,
        )

    # ------------------------------------------------------------------ #
    def evaluate_schema(
        self,
        schema: TypedOptionSchema,
        samples: Sequence[LabeledSample],
        *,
        return_raw_logits: bool = True,
        layout_order: LayoutOrder = LayoutOrder.STATE_FIRST,
    ) -> BatchEvaluationResult:
        fingerprint = schema.content_fingerprint()
        per_sample: Dict[str, BranchDecisionResult] = {}
        from flashdecide_protocol import SharedState

        for sample in samples:
            cache_key = (fingerprint, sample.sample_id)
            cached = self._cache.get(cache_key)
            if cached is None:
                rendered = self.renderer.render(sample.text, schema, layout_order)
                branch = DecisionBranch(
                    branch_id=sample.sample_id,
                    schema=schema,
                    rendered_suffix=rendered.branch_suffix_text,
                )
                request = DecisionTreeRequest(
                    shared_state=SharedState(content=sample.text),
                    branches=(branch,),
                    return_raw_logits=return_raw_logits,
                )
                response = self.decide_tree(request)
                cached = response.results[0]
                self._cache[cache_key] = cached
            per_sample[sample.sample_id] = cached
        return BatchEvaluationResult(schema_fingerprint=fingerprint, per_sample=per_sample)
