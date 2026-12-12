"""Domain-agnostic typed option schemas and serialization contracts.

FROZEN CONTRACT FILE: Do not add domain-specific keywords or modify public
field signatures without an Architect-approved RFC.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import json
from typing import Any, Mapping


class ReadoutMode(str, Enum):
    """Supported System 1 non-autoregressive readout modes."""

    ANSWER_CODE = "answer_code"
    OPTION_SPAN = "option_span"


@dataclass(frozen=True)
class ReadoutBinding:
    """Decouples prompt verbalizer/span mechanics from the evolution algorithm."""

    mode: ReadoutMode = ReadoutMode.ANSWER_CODE
    answer_codes: Mapping[str, str] | None = None
    template_id: str = "chatml_decision_v1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "answer_codes": dict(self.answer_codes) if self.answer_codes is not None else None,
            "template_id": self.template_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReadoutBinding:
        codes = data.get("answer_codes")
        return cls(
            mode=ReadoutMode(data.get("mode", ReadoutMode.ANSWER_CODE.value)),
            answer_codes=dict(codes) if codes is not None else None,
            template_id=str(data.get("template_id", "chatml_decision_v1")),
        )


@dataclass(frozen=True)
class TypedOptionSchema:
    """Generalized typed option schema m = (I, C, w, {d_k}, R, T_c, alpha_m).

    Supports binary moderation, multi-class multi-positive aggregation,
    graded severity risk weights w_k in [0, 1], and arbitrary classification
    or routing tasks without domain hardcoding.
    """

    schema_id: str
    version: int
    task_instruction: str
    option_keys: tuple[str, ...]
    option_weights: Mapping[str, float]
    option_descriptions: Mapping[str, str]
    readout: ReadoutBinding = ReadoutBinding()
    base_temperature: float = 1.0
    temp_scale_factor: float = 1.0

    def __post_init__(self) -> None:
        if len(self.option_keys) < 2:
            raise ValueError("option_keys must contain at least 2 distinct keys.")
        if len(set(self.option_keys)) != len(self.option_keys):
            raise ValueError("option_keys must not contain duplicates.")
        if set(self.option_descriptions.keys()) != set(self.option_keys):
            raise ValueError("option_descriptions keys must exactly match option_keys.")
        if set(self.option_weights.keys()) != set(self.option_keys):
            raise ValueError("option_weights keys must exactly match option_keys.")
        if not self.task_instruction or not self.task_instruction.strip():
            raise ValueError("task_instruction must be non-empty.")
        for k in self.option_keys:
            if not self.option_descriptions[k] or not self.option_descriptions[k].strip():
                raise ValueError(f"option_descriptions[{k!r}] must be non-empty.")
            w = float(self.option_weights[k])
            if not (0.0 <= w <= 1.0):
                raise ValueError(f"option_weights[{k!r}]={w} must lie in [0.0, 1.0].")
        total_w = sum(float(self.option_weights[k]) for k in self.option_keys)
        if not (0.0 < total_w < float(len(self.option_keys))):
            raise ValueError(
                "option_weights must have at least one positive weight and at least one non-maximal/zero reference key."
            )
        if self.base_temperature <= 0.0 or self.temp_scale_factor <= 0.0:
            raise ValueError("base_temperature and temp_scale_factor must be strictly positive.")
        if self.readout.mode == ReadoutMode.ANSWER_CODE and self.readout.answer_codes is not None:
            if set(self.readout.answer_codes.keys()) != set(self.option_keys):
                raise ValueError("readout.answer_codes keys must match option_keys.")

    @property
    def effective_temperature(self) -> float:
        return self.base_temperature * self.temp_scale_factor

    @property
    def positive_keys(self) -> tuple[str, ...]:
        return tuple(k for k in self.option_keys if float(self.option_weights[k]) > 0.0)

    def aggregate_target_prob(self, option_probs: Mapping[str, float]) -> float:
        """Compute generalized target score q(+|x; m) = sum_{k in C} w_k * q(k|x; m)."""
        return sum(float(self.option_weights[k]) * float(option_probs[k]) for k in self.option_keys)

    def with_revision(
        self,
        *,
        task_instruction: str | None = None,
        option_descriptions: Mapping[str, str] | None = None,
        version: int | None = None,
        temp_scale_factor: float | None = None,
    ) -> TypedOptionSchema:
        """Create an immutable revised schema while strictly preserving option_keys and weights."""
        new_descs = dict(self.option_descriptions)
        if option_descriptions is not None:
            if set(option_descriptions.keys()) != set(self.option_keys):
                raise ValueError("Revision attempted to mutate immutable option_keys.")
            new_descs = {k: option_descriptions[k] for k in self.option_keys}
        return TypedOptionSchema(
            schema_id=self.schema_id,
            version=self.version + 1 if version is None else version,
            task_instruction=self.task_instruction if task_instruction is None else task_instruction,
            option_keys=self.option_keys,
            option_weights=dict(self.option_weights),
            option_descriptions=new_descs,
            readout=self.readout,
            base_temperature=self.base_temperature,
            temp_scale_factor=self.temp_scale_factor if temp_scale_factor is None else temp_scale_factor,
        )

    def canonical_editable_text(self, separator: str = "\n---\n") -> str:
        """Canonical string of editable fields used for deterministic edit-distance calculation."""
        segments = [self.task_instruction.strip()]
        for k in self.option_keys:
            segments.append(self.option_descriptions[k].strip())
        return separator.join(segments)

    def content_fingerprint(self) -> str:
        payload = {
            "task_instruction": self.task_instruction,
            "option_keys": list(self.option_keys),
            "option_weights": [round(float(self.option_weights[k]), 8) for k in self.option_keys],
            "option_descriptions": [self.option_descriptions[k] for k in self.option_keys],
            "readout": self.readout.to_dict(),
            "effective_temperature": round(self.effective_temperature, 8),
        }
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_id": self.schema_id,
            "version": self.version,
            "task_instruction": self.task_instruction,
            "option_keys": list(self.option_keys),
            "option_weights": {k: float(self.option_weights[k]) for k in self.option_keys},
            "option_descriptions": {k: self.option_descriptions[k] for k in self.option_keys},
            "readout": self.readout.to_dict(),
            "base_temperature": self.base_temperature,
            "temp_scale_factor": self.temp_scale_factor,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TypedOptionSchema:
        keys = tuple(str(k) for k in data["option_keys"])
        return cls(
            schema_id=str(data["schema_id"]),
            version=int(data.get("version", 0)),
            task_instruction=str(data["task_instruction"]),
            option_keys=keys,
            option_weights={str(k): float(v) for k, v in data["option_weights"].items()},
            option_descriptions={str(k): str(v) for k, v in data["option_descriptions"].items()},
            readout=ReadoutBinding.from_dict(data.get("readout", {})),
            base_temperature=float(data.get("base_temperature", 1.0)),
            temp_scale_factor=float(data.get("temp_scale_factor", 1.0)),
        )
