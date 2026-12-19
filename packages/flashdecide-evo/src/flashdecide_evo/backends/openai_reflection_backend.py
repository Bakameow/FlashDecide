"""Track 1: System 2 reflection backends.

- ``OpenAICompatReflectionBackend``: any ``/v1/chat/completions`` endpoint
  (JSON mode) producing structured ``RevisionProposal`` payloads, with
  code-fence-tolerant parsing and one retry on malformed JSON;
- ``DeterministicMockReflectionBackend``: template-driven diagnose-and-revise
  and crossover for offline tests — option descriptions gain deterministic
  differentiating clauses derived from violation-pair vocabulary, so the
  mock both (a) moves System 1 probabilities and (b) exercises the
  edit-distance / KL trust-region machinery of Track 2.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from typing import Any, Mapping, Sequence

from flashdecide_protocol import (
    LabeledSample,
    PairDiagnosis,
    ReflectionBackend,
    RevisionProposal,
    TypedOptionSchema,
    ViolationPair,
)

__all__ = [
    "OpenAICompatReflectionBackend",
    "DeterministicMockReflectionBackend",
]


def _extract_json(text: str) -> Mapping[str, Any]:
    cleaned = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*(.+?)\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    brace_start = cleaned.find("{")
    brace_end = cleaned.rfind("}")
    if brace_start >= 0 and brace_end > brace_start:
        cleaned = cleaned[brace_start : brace_end + 1]
    return json.loads(cleaned)


def _proposal_from_dict(payload: Mapping[str, Any]) -> RevisionProposal:
    diagnoses = tuple(
        PairDiagnosis(
            neg_sample_id=str(d["neg_sample_id"]),
            pos_sample_id=str(d["pos_sample_id"]),
            pos_discriminative_evidence=str(d.get("pos_discriminative_evidence", "")),
            neg_false_trigger_cause=str(d.get("neg_false_trigger_cause", "")),
            proposed_clause_adjustment=str(d.get("proposed_clause_adjustment", "")),
        )
        for d in payload.get("diagnoses", [])
        if isinstance(d, Mapping) and "neg_sample_id" in d and "pos_sample_id" in d
    )
    schema_dict = payload.get("revised_schema") or payload.get("schema")
    if not isinstance(schema_dict, Mapping):
        if "option_keys" in payload and "option_descriptions" in payload:
            schema_dict = payload
        else:
            raise ValueError(
                f"Payload lacks a revised_schema object (got keys: {sorted(payload.keys())})."
            )
    revised = TypedOptionSchema.from_dict(schema_dict)
    return RevisionProposal(
        diagnoses=diagnoses,
        revised_schema=revised,
        rationale_summary=str(payload.get("rationale_summary", "")),
    )


class OpenAICompatReflectionBackend(ReflectionBackend):
    """System 2 over an OpenAI-compatible chat completions endpoint."""

    def __init__(
        self,
        base_url: str,
        *,
        model: str,
        api_key: str | None = None,
        timeout: float = 120.0,
        max_attempts: int = 2,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.reset_usage()

    def reset_usage(self) -> None:
        self.calls: int = 0
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.total_tokens: int = 0
        self.elapsed_seconds: float = 0.0

    def usage_summary(self) -> dict[str, float | int]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "elapsed_seconds": round(self.elapsed_seconds, 4),
        }

    # ------------------------------------------------------------------ #
    def _chat(self, system: str, user: str, *, json_mode: bool = True) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.2,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Reflection HTTP {exc.code}: {exc.read()[:300]!r}") from exc
        finally:
            self.elapsed_seconds += time.perf_counter() - t0
            self.calls += 1
        usage = payload.get("usage") or {}
        if isinstance(usage, Mapping):
            self.prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
            self.completion_tokens += int(usage.get("completion_tokens", 0) or 0)
            self.total_tokens += int(usage.get("total_tokens", 0) or 0)
        return payload["choices"][0]["message"]["content"]

    def _propose(self, system: str, user: str) -> RevisionProposal:
        last_error: Exception | None = None
        for _ in range(max(1, self.max_attempts)):
            try:
                return _proposal_from_dict(_extract_json(self._chat(system, user)))
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                last_error = exc
        raise ValueError(f"Reflection backend could not parse a proposal: {last_error}")

    # ------------------------------------------------------------------ #
    def diagnose_and_revise(
        self,
        current_schema: TypedOptionSchema,
        violation_pairs: Sequence[ViolationPair],
        batch_stats: Mapping[str, float | int],
        retry_feedback: str | None = None,
    ) -> RevisionProposal:
        system = (
            "You revise typed option schemas for a structured decision system. "
            "Return STRICT JSON: {\"diagnoses\": [{\"neg_sample_id\": str, "
            "\"pos_sample_id\": str, \"pos_discriminative_evidence\": str, "
            "\"neg_false_trigger_cause\": str, \"proposed_clause_adjustment\": str}], "
            "\"revised_schema\": <TypedOptionSchema JSON>, \"rationale_summary\": str}. "
            "Never rename, add, or remove option keys; only revise instruction and "
            "option descriptions. Generalize to domain-level decision criteria: "
            "NEVER quote specific sample words, phrases, nicknames, or anecdotal "
            "examples from the violation pairs, and keep each option description "
            "concise (<= 45 Chinese characters or <= 30 English words) to preserve "
            "low online inference latency."
        )
        user = json.dumps(
            {
                "current_schema": current_schema.to_dict(),
                "violation_pairs": [
                    {
                        "neg_sample_id": p.neg_sample.sample_id,
                        "neg_text": p.neg_sample.text[:500],
                        "pos_sample_id": p.pos_sample.sample_id,
                        "pos_text": p.pos_sample.text[:500],
                        "raw_margin": p.raw_margin,
                    }
                    for p in violation_pairs
                ],
                "batch_stats": dict(batch_stats),
                "retry_feedback": retry_feedback,
            },
            ensure_ascii=False,
        )
        return self._propose(system, user)

    def crossover(
        self,
        parent_a: TypedOptionSchema,
        parent_b: TypedOptionSchema,
        parent_a_scores: Sequence[float],
        parent_b_scores: Sequence[float],
        retry_feedback: str | None = None,
    ) -> RevisionProposal:
        self.calls += 1
        if tuple(parent_a.option_keys) != tuple(parent_b.option_keys):
            raise ValueError("Crossover requires schemas with identical option_keys.")
        system = (
            "You cross two typed option schemas. Return STRICT JSON: "
            "{\"diagnoses\": [], \"revised_schema\": <TypedOptionSchema JSON>, "
            "\"rationale_summary\": str}. Keep parent_a's exact schema_id, "
            "option_keys, option_weights, readout, base_temperature, and "
            "temp_scale_factor; per option, synthesize or choose the more "
            "discriminative parent description. Keep descriptions general (no "
            "quoted sample-specific anecdotes) and concise (<= 45 Chinese "
            "characters or <= 30 English words)."
        )
        user = json.dumps(
            {
                "parent_a": parent_a.to_dict(),
                "parent_b": parent_b.to_dict(),
                "parent_a_scores": list(parent_a_scores),
                "parent_b_scores": list(parent_b_scores),
                "retry_feedback": retry_feedback,
            },
            ensure_ascii=False,
        )
        return self._propose(system, user)


def _distinctive_terms(pos: LabeledSample, neg: LabeledSample, top: int = 3) -> list[str]:
    def tokens(text: str) -> Counter:
        return Counter(
            tok for tok in re.findall(r"[\w\u4e00-\u9fff]{2,}", (text or "").lower())
            if len(tok) >= 2
        )

    pos_counts = tokens(pos.text)
    neg_counts = tokens(neg.text)
    distinctive = [
        tok
        for tok, cnt in pos_counts.most_common()
        if cnt > neg_counts.get(tok, 0) and tok not in neg_counts
    ]
    return distinctive[:top] or [f"case:{pos.sample_id}"]


class DeterministicMockReflectionBackend(ReflectionBackend):
    """Offline deterministic System 2 (clause length is configurable)."""

    def __init__(self, *, clause_chars: int = 40) -> None:
        self.clause_chars = max(1, int(clause_chars))
        self.reset_usage()

    def reset_usage(self) -> None:
        self.calls: int = 0
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.total_tokens: int = 0
        self.elapsed_seconds: float = 0.0

    def usage_summary(self) -> dict[str, float | int]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "elapsed_seconds": round(self.elapsed_seconds, 4),
        }

    # ------------------------------------------------------------------ #
    def _revised_descriptions(
        self, schema: TypedOptionSchema, pairs: Sequence[ViolationPair], *, retry: bool
    ) -> dict[str, str]:
        clauses: dict[str, list[str]] = {key: [] for key in schema.option_keys}
        positive_keys = schema.positive_keys or list(schema.option_keys[:1])
        for i, pair in enumerate(pairs):
            terms = _distinctive_terms(pair.pos_sample, pair.neg_sample)
            clause = (
                f"Matches content about {'/'.join(terms)}."
                if not retry
                else f"Note {'/'.join(terms[:1])}."
            )
            if self.clause_chars and len(clause) > self.clause_chars and not retry:
                clause = clause[: self.clause_chars].rstrip() + "."
            target_key = positive_keys[i % len(positive_keys)]
            clauses[target_key].append(clause)
        return {
            key: (schema.option_descriptions[key] + " " + " ".join(parts)).strip()
            if (parts := clauses[key])
            else schema.option_descriptions[key]
            for key in schema.option_keys
        }

    # ------------------------------------------------------------------ #
    def diagnose_and_revise(
        self,
        current_schema: TypedOptionSchema,
        violation_pairs: Sequence[ViolationPair],
        batch_stats: Mapping[str, float | int],
        retry_feedback: str | None = None,
    ) -> RevisionProposal:
        self.calls += 1
        retry = retry_feedback is not None
        descriptions = self._revised_descriptions(current_schema, violation_pairs, retry=retry)
        diagnoses = tuple(
            PairDiagnosis(
                neg_sample_id=p.neg_sample.sample_id,
                pos_sample_id=p.pos_sample.sample_id,
                pos_discriminative_evidence="; ".join(_distinctive_terms(p.pos_sample, p.neg_sample)),
                neg_false_trigger_cause=f"Over-broad description triggered on sample {p.neg_sample.sample_id}.",
                proposed_clause_adjustment="Narrow the positive option with the evidence clause.",
            )
            for p in violation_pairs
        )
        revised = current_schema.with_revision(
            option_descriptions=descriptions,
            temp_scale_factor=current_schema.temp_scale_factor,
        )
        return RevisionProposal(
            diagnoses=diagnoses,
            revised_schema=revised,
            rationale_summary=("retry-revision: minimal clause" if retry else "clause-revision from violation pairs"),
        )

    # ------------------------------------------------------------------ #
    def crossover(
        self,
        parent_a: TypedOptionSchema,
        parent_b: TypedOptionSchema,
        parent_a_scores: Sequence[float],
        parent_b_scores: Sequence[float],
        retry_feedback: str | None = None,
    ) -> RevisionProposal:
        self.calls += 1
        if tuple(parent_a.option_keys) != tuple(parent_b.option_keys):
            raise ValueError("Crossover requires identical option_keys.")
        mean_a = sum(parent_a_scores) / max(1, len(parent_a_scores))
        mean_b = sum(parent_b_scores) / max(1, len(parent_b_scores))
        base, other = (parent_a, parent_b) if mean_a >= mean_b else (parent_b, parent_a)
        descriptions = {
            key: base.option_descriptions[key] for key in base.option_keys
        }
        # Deterministic per-option complement: take the lower-scoring parent's
        # description for the option whose descriptions differ most in length.
        diffs = sorted(
            base.option_keys,
            key=lambda k: abs(len(base.option_descriptions[k]) - len(other.option_descriptions[k])),
            reverse=True,
        )
        if diffs:
            descriptions[diffs[0]] = other.option_descriptions[diffs[0]]
        revised = base.with_revision(option_descriptions=descriptions)
        return RevisionProposal(
            diagnoses=(),
            revised_schema=revised,
            rationale_summary=f"crossover(base={'a' if mean_a >= mean_b else 'b'})",
        )
