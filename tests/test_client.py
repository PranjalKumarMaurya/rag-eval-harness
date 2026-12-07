"""Every call through BudgetedClient is budget-checked and leaves exactly one ledger line."""

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from conftest import FakeProvider

from rag_eval.llm import BudgetedClient, BudgetExceeded, UnknownModelError


def read_lines(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_one_ledger_line_per_call_with_all_fields(
    make_client: Callable[..., BudgetedClient], fake_provider: FakeProvider, runs_dir: Path
) -> None:
    client = make_client()

    client.call("claude-opus-5-5", "q1", estimated_input_tokens=1_000, max_output_tokens=500)
    client.call("claude-opus-5-5", "q2", estimated_input_tokens=1_000, max_output_tokens=500)

    run_lines = read_lines(runs_dir / "run-1" / "calls.jsonl")
    assert len(fake_provider.calls) == 2
    assert len(run_lines) == 2
    assert read_lines(runs_dir / "ledger.jsonl") == run_lines
    # The fake reports 1,000 in / 200 out: 1,000 x $4/MTok + 200 x $20/MTok = $0.008
    assert run_lines[0] == {
        "run_id": "run-1",
        "provider": "anthropic",
        "model": "claude-opus-5-5",
        "input_tokens": 1_000,
        "output_tokens": 200,
        "cost_usd": pytest.approx(0.008),
        "latency_ms": 250,
        "status": "ok",
        "timestamp": "2026-12-02T12:00:00+00:00",
    }


def test_failed_call_is_logged_with_status_error_and_reraised(
    make_client: Callable[..., BudgetedClient], fake_provider: FakeProvider, runs_dir: Path
) -> None:
    fake_provider.error = TimeoutError("provider timed out")
    client = make_client()

    with pytest.raises(TimeoutError, match="provider timed out"):
        client.call("claude-opus-5-5", "q", estimated_input_tokens=100, max_output_tokens=100)

    (line,) = read_lines(runs_dir / "ledger.jsonl")
    assert line["status"] == "error"
    assert line["input_tokens"] == 0
    assert line["output_tokens"] == 0
    assert line["cost_usd"] == 0.0
    assert line["latency_ms"] == 250


def test_over_budget_call_never_reaches_provider(
    make_client: Callable[..., BudgetedClient], fake_provider: FakeProvider, runs_dir: Path
) -> None:
    # Worst case 1M in x $4 + 1M out x $20 = $24, far above the $0.01 per-run cap.
    client = make_client(per_run_cap_usd=0.01)

    with pytest.raises(BudgetExceeded):
        client.call(
            "claude-opus-5-5", "q", estimated_input_tokens=1_000_000, max_output_tokens=1_000_000
        )

    assert fake_provider.calls == []
    assert read_lines(runs_dir / "ledger.jsonl") == []


def test_unknown_model_never_reaches_provider(
    make_client: Callable[..., BudgetedClient], fake_provider: FakeProvider, runs_dir: Path
) -> None:
    client = make_client()

    with pytest.raises(UnknownModelError):
        client.call("claude-made-up", "q", estimated_input_tokens=10, max_output_tokens=10)

    assert fake_provider.calls == []
    assert read_lines(runs_dir / "ledger.jsonl") == []
