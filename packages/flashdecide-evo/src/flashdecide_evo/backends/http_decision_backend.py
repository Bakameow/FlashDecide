"""Track 1: ``HttpDecisionBackend`` — capability-negotiating remote System 1.

Behavior:

- **capability negotiation**: ``capabilities()`` probes
  ``GET {base}/v1/capabilities`` (cached); a server advertising
  ``supports_tree_packing`` receives ONE ``DecisionTreeRequest`` against the
  ``/v1/decisions`` accelerated endpoint;
- **graceful degradation**: vanilla servers get one single-branch request
  per branch, issued CONCURRENTLY (bounded thread pool), reassembled in the
  original branch order — numerically identical results;
- **result caching**: in-memory ``(schema_fingerprint, sample_id)`` cache so
  repeated evaluations of one schema never re-hit the network.

Pure stdlib (urllib + concurrent.futures). Serialization helpers live here
because the protocol dataclasses are frozen without transport methods.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Mapping, Sequence

from flashdecide_protocol import (
    BackendCapabilities,
    BatchEvaluationResult,
    BranchDecisionResult,
    DecisionBackend,
    DecisionBranch,
    DecisionTreeRequest,
    DecisionTreeResponse,
    DeterminismMode,
    LayoutOrder,
    LabeledSample,
    ReadoutMode,
    SharedState,
    TypedOptionSchema,
)

__all__ = ["HttpDecisionBackend"]


def _request_to_dict(request: DecisionTreeRequest) -> Dict[str, Any]:
    return {
        "shared_state": {
            "content": request.shared_state.content,
            "cache_namespace": request.shared_state.cache_namespace,
        },
        "branches": [
            {
                "branch_id": b.branch_id,
                "schema": b.schema.to_dict(),
                "option_token_ids": list(b.option_token_ids) if b.option_token_ids else None,
                "rendered_suffix": b.rendered_suffix,
            }
            for b in request.branches
        ],
        "return_raw_logits": request.return_raw_logits,
        "determinism_mode": request.determinism_mode.value,
        "layout_order": request.layout_order.value,
    }


def _response_from_dict(payload: Mapping[str, Any]) -> DecisionTreeResponse:
    results = []
    for r in payload.get("results", []):
        raw = r.get("raw_logits")
        results.append(
            BranchDecisionResult(
                branch_id=str(r["branch_id"]),
                probs={str(k): float(v) for k, v in r.get("probs", {}).items()},
                target_prob=float(r.get("target_prob", 0.0)),
                raw_logits={str(k): float(v) for k, v in raw.items()} if raw else None,
            )
        )
    return DecisionTreeResponse(
        results=tuple(results),
        prefix_cache_hit=bool(payload.get("prefix_cache_hit", False)),
        readout_mode=ReadoutMode(payload.get("readout_mode", ReadoutMode.ANSWER_CODE.value)),
    )


class HttpDecisionBackend(DecisionBackend):
    """Remote decision backend with tree-packing negotiation & fallback."""

    def __init__(
        self,
        base_url: str,
        *,
        renderer=None,
        timeout: float = 30.0,
        max_workers: int = 8,
        capabilities_override: BackendCapabilities | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.renderer = renderer
        self.timeout = timeout
        self.max_workers = max_workers
        self._capabilities_override = capabilities_override
        self._capabilities: BackendCapabilities | None = None
        self._cache: Dict[tuple[str, str], BranchDecisionResult] = {}

    # ------------------------------------------------------------------ #
    def _http_json(self, method: str, path: str, payload: Mapping[str, Any] | None = None):
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            url, data=data, method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Cannot reach {url}: {exc.reason}") from exc

    # ------------------------------------------------------------------ #
    def capabilities(self) -> BackendCapabilities:
        if self._capabilities is None:
            if self._capabilities_override is not None:
                self._capabilities = self._capabilities_override
            else:
                try:
                    payload = self._http_json("GET", "/v1/capabilities")
                    self._capabilities = BackendCapabilities(
                        supports_tree_packing=bool(payload.get("supports_tree_packing", False)),
                        supports_option_span_readout=bool(payload.get("supports_option_span_readout", False)),
                        returns_raw_option_logits=bool(payload.get("returns_raw_option_logits", False)),
                        supports_readout_determinism=bool(payload.get("supports_readout_determinism", False)),
                    )
                except RuntimeError:
                    self._capabilities = BackendCapabilities()
        return self._capabilities

    # ------------------------------------------------------------------ #
    def decide_tree(self, request: DecisionTreeRequest) -> DecisionTreeResponse:
        caps = self.capabilities()
        if caps.supports_tree_packing or len(request.branches) == 1:
            return _response_from_dict(
                self._http_json("POST", "/v1/decisions", _request_to_dict(request))
            )
        # Degraded path: concurrent single-branch requests, original order kept.
        single_requests = [
            DecisionTreeRequest(
                shared_state=request.shared_state,
                branches=(branch,),
                return_raw_logits=request.return_raw_logits,
                determinism_mode=request.determinism_mode,
                layout_order=request.layout_order,
            )
            for branch in request.branches
        ]
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(single_requests))) as pool:
            responses = list(pool.map(lambda r: self.decide_tree(r), single_requests))
        results = [r.results[0] for r in responses]
        return DecisionTreeResponse(
            results=tuple(results),
            prefix_cache_hit=any(r.prefix_cache_hit for r in responses),
            readout_mode=responses[0].readout_mode if responses else ReadoutMode.ANSWER_CODE,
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
        if self.renderer is None:
            raise ValueError("HttpDecisionBackend needs a renderer for evaluate_schema.")
        fingerprint = schema.content_fingerprint()
        per_sample: Dict[str, BranchDecisionResult] = {}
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
                    shared_state=SharedState(content=rendered.trunk_text),
                    branches=(branch,),
                    return_raw_logits=return_raw_logits,
                    determinism_mode=DeterminismMode.READOUT,
                    layout_order=layout_order,
                )
                cached = self.decide_tree(request).results[0]
                self._cache[cache_key] = cached
            per_sample[sample.sample_id] = cached
        return BatchEvaluationResult(schema_fingerprint=fingerprint, per_sample=per_sample)
