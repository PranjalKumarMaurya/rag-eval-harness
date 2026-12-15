"""Append-only JSONL spend ledger: one line per paid call, per run and in a project-wide file."""

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# A run id becomes a directory name, so allow only plain filename characters.
_RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")

LEDGER_FILENAME = "ledger.jsonl"
CALLS_FILENAME = "calls.jsonl"

Status = Literal["ok", "error"]


class CallRecord(BaseModel):
    """One paid call: who, which model, tokens, cost, latency, and whether it worked."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    provider: str
    model: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cost_usd: float = Field(ge=0)
    latency_ms: int = Field(ge=0)
    status: Status
    timestamp: str  # ISO-8601 in UTC


def validate_run_id(run_id: str) -> str:
    """run_id -> the same run_id, or ValueError if it could escape the runs directory."""
    if not _RUN_ID_PATTERN.fullmatch(run_id) or run_id in {".", ".."}:
        raise ValueError(f"Invalid run_id {run_id!r}: use letters, digits, '.', '_' or '-' only")
    return run_id


class Ledger:
    """Writes CallRecords to runs/<run_id>/calls.jsonl and runs/ledger.jsonl, and sums spend."""

    def __init__(self, runs_dir: Path = Path("runs")) -> None:
        self.runs_dir = runs_dir

    def run_file(self, run_id: str) -> Path:
        """run_id -> path of that run's calls.jsonl."""
        return self.runs_dir / validate_run_id(run_id) / CALLS_FILENAME

    @property
    def ledger_file(self) -> Path:
        """The project-wide ledger.jsonl path."""
        return self.runs_dir / LEDGER_FILENAME

    def append(self, record: CallRecord) -> None:
        """CallRecord -> one JSON line appended to the run file and to the project-wide ledger."""
        line = record.model_dump_json() + "\n"
        run_file = self.run_file(record.run_id)
        run_file.parent.mkdir(parents=True, exist_ok=True)
        for path in (run_file, self.ledger_file):
            with path.open("a", encoding="utf-8") as f:
                f.write(line)

    def run_records(self, run_id: str) -> list[CallRecord]:
        """run_id -> that run's calls, oldest first ([] if it has none)."""
        return _read(self.run_file(run_id))

    def run_spend(self, run_id: str) -> float:
        """run_id -> total USD recorded for that run (0.0 if it has no calls yet)."""
        return _sum_cost(self.run_file(run_id))

    def total_spend(self) -> float:
        """-> total USD recorded across all runs (0.0 if the ledger does not exist yet)."""
        return _sum_cost(self.ledger_file)


def _read(path: Path) -> list[CallRecord]:
    """JSONL file of CallRecords -> the records; a missing file is []."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [CallRecord.model_validate_json(line) for line in f if line.strip()]


def _sum_cost(path: Path) -> float:
    """JSONL file of CallRecords -> sum of cost_usd; a missing file is 0.0."""
    return sum((record.cost_usd for record in _read(path)), 0.0)
