"""The guard blocks a call whose estimate would push run or total spend past its cap."""

import pytest

from rag_eval.llm.budget import BudgetExceeded, BudgetGuard
from rag_eval.llm.ledger import CallRecord, Ledger


def spend(ledger: Ledger, run_id: str, cost: float) -> None:
    """Put a past call of the given cost into the ledger."""
    ledger.append(
        CallRecord(
            run_id=run_id,
            provider="anthropic",
            model="claude-opus-5-5",
            input_tokens=1,
            output_tokens=1,
            cost_usd=cost,
            latency_ms=1,
            status="ok",
            timestamp="2026-12-02T12:00:00+00:00",
        )
    )


def test_per_run_cap_raises(ledger: Ledger) -> None:
    guard = BudgetGuard(ledger, per_run_cap_usd=1.0, total_cap_usd=100.0)
    spend(ledger, "run-1", 0.75)

    with pytest.raises(BudgetExceeded, match="per-run cap"):
        guard.check("run-1", estimate_usd=0.5)


def test_total_cap_raises_counting_other_runs(ledger: Ledger) -> None:
    guard = BudgetGuard(ledger, per_run_cap_usd=5.0, total_cap_usd=1.0)
    spend(ledger, "earlier-run", 0.75)

    # The new run has spent nothing, so only the total cap can stop it.
    with pytest.raises(BudgetExceeded, match="total cap"):
        guard.check("new-run", estimate_usd=0.5)


def test_spend_exactly_at_cap_is_allowed(ledger: Ledger) -> None:
    # 0.5 + 0.5 == 1.0 exactly in binary floating point, so this tests the `>` rule, not rounding.
    guard = BudgetGuard(ledger, per_run_cap_usd=1.0, total_cap_usd=1.0)
    spend(ledger, "run-1", 0.5)

    guard.check("run-1", estimate_usd=0.5)
