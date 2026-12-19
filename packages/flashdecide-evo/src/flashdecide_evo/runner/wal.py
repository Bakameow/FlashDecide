"""Track 4: append-only JSONL write-ahead audit log with crash recovery.

Every round persists its staged progress (sampled ids, violation pairs,
System 2 revision, constraint metrics, chosen threshold, validation
metrics, accept/rollback status). If a process dies AFTER the Step-4
revision record hit the disk but BEFORE the round outcome was written,
recovery jumps straight to Step 5 using the recorded candidate — System 2
is never re-called (patent requirement).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

__all__ = ["RoundRecord", "JsonlWalStore"]


@dataclass(frozen=True)
class RoundRecord:
    round_idx: int
    stage: str  # step2_evaluated | step4_revision | outcome
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_line(self) -> str:
        return json.dumps(
            {"round": self.round_idx, "stage": self.stage, "payload": self.payload},
            ensure_ascii=False,
            sort_keys=True,
        )

    @classmethod
    def from_line(cls, line: str) -> "RoundRecord":
        data = json.loads(line)
        return cls(
            round_idx=int(data["round"]), stage=str(data["stage"]), payload=dict(data.get("payload", {}))
        )


class JsonlWalStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if self.path.parent and str(self.path.parent):
            self.path.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    def append(self, record: RoundRecord) -> None:
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(record.to_line() + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def load(self) -> List[RoundRecord]:
        if not self.path.exists():
            return []
        records: List[RoundRecord] = []
        with open(self.path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(RoundRecord.from_line(line))
        return records

    # ------------------------------------------------------------------ #
    def finalized_rounds(self) -> List[int]:
        return sorted({r.round_idx for r in self.load() if r.stage == "outcome"})

    def pending_revision(self) -> Optional[RoundRecord]:
        """Latest Step-4 revision whose round never reached an outcome."""
        records = self.load()
        finalized = {r.round_idx for r in records if r.stage == "outcome"}
        pending = [r for r in records if r.stage == "step4_revision" and r.round_idx not in finalized]
        return pending[-1] if pending else None
