"""Track 1: generic JevBench-format JSONL loader (zero task-label hardcoding).

Record contract (verified against ``/data1/uburst/ylm/jev/data/{chasm,cold,
toxichn,hatexplain}``):

- ``id``: unique sample id;
- ``state``: mapping of content fields (``text``, ``title``+``description``+
  ``comments``, …) — textual fields are joined deterministically;
- ``labels``: ordered label vocabulary of the task;
- ``expected``: gold label;
- ``question``: ``{"instructions": str, "criteria": {label: description}}``.

Which labels count as positives is supplied by the CALLER (domain pack /
test fixture) — never hardcoded here (AGENTS.md redline 1).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence, Tuple

from flashdecide_protocol import LabeledSample, ReadoutBinding, ReadoutMode, TypedOptionSchema

__all__ = ["JevBenchJsonlLoader", "JevBenchTaskSpec"]


@dataclass(frozen=True)
class JevBenchTaskSpec:
    """Declarative task metadata carried by domain packs."""

    positive_labels: Tuple[str, ...]
    state_fields: Tuple[str, ...] = ()  # empty -> all string-valued fields in order
    instruction: str | None = None
    schema_id: str = "jevbench_task_v1"


def _state_text(state: Mapping, state_fields: Sequence[str]) -> str:
    if not isinstance(state, Mapping):
        return str(state)
    keys = list(state_fields) if state_fields else [
        k for k, v in state.items() if isinstance(v, str) and v.strip()
    ]
    parts = [str(state[k]).strip() for k in keys if k in state and str(state[k]).strip()]
    return "\n".join(parts)


class JevBenchJsonlLoader:
    """Loads JevBench JSONL files into protocol ``LabeledSample`` tuples."""

    def __init__(self, task_spec: JevBenchTaskSpec) -> None:
        self.spec = task_spec
        self._label_vocab: tuple[str, ...] | None = None
        self._criteria: dict[str, str] = {}
        self._instruction_fallback: str | None = task_spec.instruction

    # ------------------------------------------------------------------ #
    def load(self, path: str | Path) -> Tuple[LabeledSample, ...]:
        samples: list[LabeledSample] = []
        seen_ids: set[str] = set()
        with open(path, "r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh):
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                sample_id = str(record.get("id") or f"{Path(path).stem}:line{line_no}")
                if sample_id in seen_ids:
                    raise ValueError(f"Duplicate id {sample_id!r} in {path}.")
                seen_ids.add(sample_id)
                expected = str(record.get("expected"))
                labels = tuple(str(x) for x in record.get("labels") or ())
                if labels and self._label_vocab is None:
                    self._label_vocab = labels
                    question = record.get("question") or {}
                    self._criteria = {
                        str(k): str(v) for k, v in (question.get("criteria") or {}).items()
                    }
                samples.append(
                    LabeledSample(
                        sample_id=sample_id,
                        text=_state_text(record.get("state") or {}, self.spec.state_fields),
                        label=expected,
                        is_positive=expected in set(self.spec.positive_labels),
                        metadata={"source": str(path)},
                    )
                )
        if not samples:
            raise ValueError(f"No samples parsed from {path}.")
        return tuple(samples)

    # ------------------------------------------------------------------ #
    def load_with_schema(self, path: str | Path) -> Tuple[Tuple[LabeledSample, ...], TypedOptionSchema]:
        """Load samples and derive the initial ``TypedOptionSchema`` from the file.

        Option keys follow the record ``labels`` order; descriptions come from
        ``question.criteria``; positive weights follow the caller-declared
        ``positive_labels``. Generic for binary and multi-positive tasks alike.
        """
        samples = self.load(path)
        if self._label_vocab is None:
            raise ValueError(f"No label vocabulary found in {path}.")
        keys = self._label_vocab
        descriptions = {k: self._criteria.get(k, f"Content matching {k}.") for k in keys}
        weights = {k: (1.0 if k in set(self.spec.positive_labels) else 0.0) for k in keys}
        if not any(w > 0 for w in weights.values()):
            raise ValueError("positive_labels matched none of the file's labels.")
        schema = TypedOptionSchema(
            schema_id=self.spec.schema_id,
            version=0,
            task_instruction=self._instruction_fallback or "Choose the best matching option.",
            option_keys=keys,
            option_weights=weights,
            option_descriptions=descriptions,
            readout=ReadoutBinding(
                mode=ReadoutMode.ANSWER_CODE,
                answer_codes={k: chr(ord("A") + i) for i, k in enumerate(keys)},
                template_id="chatml_decision_v1",
            ),
        )
        return samples, schema
