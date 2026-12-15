"""The one wrapper every paid call goes through: price -> budget check -> call -> ledger line."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from rag_eval.llm.budget import BudgetGuard
from rag_eval.llm.ledger import CallRecord, Ledger, Status, validate_run_id
from rag_eval.llm.pricing import cost_usd


@dataclass(frozen=True)
class ProviderResult:
    """What a provider function returns: its output and the token counts the provider reported."""

    output: object
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class TextOutput:
    """A text model's answer and why it stopped ("end_turn" means it is complete)."""

    text: str
    stop_reason: str


class ProviderError(Exception):
    """A provider call failed. Adapters raise this, so callers never import a provider SDK."""


# (model, request) -> ProviderResult. Adapters live in this package; tests pass fakes.
ProviderFn = Callable[[str, object], ProviderResult]


def utc_now() -> datetime:
    """-> the current time as a timezone-aware UTC datetime."""
    return datetime.now(UTC)


class BudgetedClient:
    """Budget-checked, ledger-logged wrapper around one provider's call function."""

    def __init__(
        self,
        *,
        provider: str,
        provider_fn: ProviderFn,
        run_id: str,
        guard: BudgetGuard,
        ledger: Ledger,
        clock: Callable[[], float] = time.perf_counter,
        now: Callable[[], datetime] = utc_now,
    ) -> None:
        self.provider = provider
        self.provider_fn = provider_fn
        self.run_id = validate_run_id(run_id)
        self.guard = guard
        self.ledger = ledger
        self.clock = clock
        self.now = now

    def call(
        self,
        model: str,
        request: object,
        *,
        estimated_input_tokens: int,
        max_output_tokens: int,
    ) -> ProviderResult:
        """(model, request, token estimates) -> ProviderResult; logs one ledger line per call.

        Raises UnknownModelError / PriceNotModelledError or BudgetExceeded *before* calling the
        provider. If the provider raises, logs status="error" and re-raises.
        """
        # Worst case: the full estimated prompt plus every allowed output token.
        estimate = cost_usd(self.provider, model, estimated_input_tokens, max_output_tokens)
        self.guard.check(self.run_id, estimate)

        start = self.clock()
        try:
            result = self.provider_fn(model, request)
        except Exception:
            # Provider errors are not billed, so the failed call is recorded at 0 tokens / $0.
            self._record(model, start, "error", input_tokens=0, output_tokens=0, cost=0.0)
            raise
        cost = cost_usd(self.provider, model, result.input_tokens, result.output_tokens)
        self._record(
            model,
            start,
            "ok",
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            cost=cost,
        )
        return result

    def _record(
        self,
        model: str,
        start: float,
        status: Status,
        *,
        input_tokens: int,
        output_tokens: int,
        cost: float,
    ) -> None:
        """Build the CallRecord for one finished call and append it to the ledger."""
        self.ledger.append(
            CallRecord(
                run_id=self.run_id,
                provider=self.provider,
                model=model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=cost,
                latency_ms=round((self.clock() - start) * 1000),
                status=status,
                timestamp=self.now().isoformat(),
            )
        )
