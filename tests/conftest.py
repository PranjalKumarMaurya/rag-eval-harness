"""Shared fixtures: a temp runs dir, ledger, guard, fake provider and a fixed clock. No network."""

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from rag_eval.llm import BudgetedClient, BudgetGuard, Ledger, ProviderResult

FIXED_NOW = datetime(2026, 12, 2, 12, 0, 0, tzinfo=UTC)


class FakeProvider:
    """Stands in for a paid SDK: records each (model, request) and returns fixed token counts."""

    def __init__(self, input_tokens: int = 1_000, output_tokens: int = 200) -> None:
        self.calls: list[tuple[str, object]] = []
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.error: Exception | None = None

    def __call__(self, model: str, request: object) -> ProviderResult:
        self.calls.append((model, request))
        if self.error is not None:
            raise self.error
        return ProviderResult(
            output=f"fake answer to {request!r}",
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
        )


class StepClock:
    """A clock that advances 0.25 s on every read, so latency is always exactly 250 ms."""

    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        value = self.t
        self.t += 0.25
        return value


@pytest.fixture
def runs_dir(tmp_path: Path) -> Path:
    return tmp_path / "runs"


@pytest.fixture
def ledger(runs_dir: Path) -> Ledger:
    return Ledger(runs_dir)


@pytest.fixture
def fake_provider() -> FakeProvider:
    return FakeProvider()


@pytest.fixture
def make_client(ledger: Ledger, fake_provider: FakeProvider) -> Callable[..., BudgetedClient]:
    """Build a BudgetedClient for the anthropic provider with generous caps unless overridden."""

    def _make(
        run_id: str = "run-1", per_run_cap_usd: float = 1.0, total_cap_usd: float = 10.0
    ) -> BudgetedClient:
        return BudgetedClient(
            provider="anthropic",
            provider_fn=fake_provider,
            run_id=run_id,
            guard=BudgetGuard(ledger, per_run_cap_usd, total_cap_usd),
            ledger=ledger,
            clock=StepClock(),
            now=lambda: FIXED_NOW,
        )

    return _make
