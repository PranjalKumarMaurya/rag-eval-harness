"""The ledger writes one line per record to both files and sums spend correctly."""

import json
from pathlib import Path

import pytest

from rag_eval.llm.ledger import CallRecord, Ledger

FIELDS = {
    "run_id",
    "provider",
    "model",
    "input_tokens",
    "output_tokens",
    "cost_usd",
    "latency_ms",
    "status",
    "timestamp",
}


def make_record(run_id: str = "run-1", cost: float = 0.01) -> CallRecord:
    return CallRecord(
        run_id=run_id,
        provider="anthropic",
        model="claude-opus-5-5",
        input_tokens=100,
        output_tokens=50,
        cost_usd=cost,
        latency_ms=250,
        status="ok",
        timestamp="2026-12-02T12:00:00+00:00",
    )


def read_lines(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_append_writes_one_line_with_all_fields_to_both_files(
    ledger: Ledger, runs_dir: Path
) -> None:
    ledger.append(make_record())

    run_lines = read_lines(runs_dir / "run-1" / "calls.jsonl")
    total_lines = read_lines(runs_dir / "ledger.jsonl")
    assert len(run_lines) == 1
    assert run_lines == total_lines
    assert set(run_lines[0]) == FIELDS


def test_spend_sums_per_run_and_in_total(ledger: Ledger) -> None:
    ledger.append(make_record("run-a", 0.25))
    ledger.append(make_record("run-a", 0.25))
    ledger.append(make_record("run-b", 0.5))

    assert ledger.run_spend("run-a") == pytest.approx(0.5)
    assert ledger.run_spend("run-b") == pytest.approx(0.5)
    assert ledger.total_spend() == pytest.approx(1.0)


def test_empty_ledger_has_zero_spend(ledger: Ledger) -> None:
    assert ledger.run_spend("never-ran") == 0.0
    assert ledger.total_spend() == 0.0


@pytest.mark.parametrize("bad_run_id", ["", ".", "..", "../escape", "a/b", "run id"])
def test_unsafe_run_id_is_rejected(ledger: Ledger, bad_run_id: str) -> None:
    with pytest.raises(ValueError, match="Invalid run_id"):
        ledger.append(make_record(run_id=bad_run_id))
