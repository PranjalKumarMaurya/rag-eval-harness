"""The budget-checked LLM layer: the only package allowed to import provider SDKs."""

from rag_eval.llm.budget import BudgetExceeded, BudgetGuard
from rag_eval.llm.client import (
    BudgetedClient,
    ProviderError,
    ProviderFn,
    ProviderResult,
    TextOutput,
)
from rag_eval.llm.ledger import CallRecord, Ledger
from rag_eval.llm.pricing import (
    PRICES,
    PRICES_AS_OF,
    PriceNotModelledError,
    UnknownModelError,
    cost_usd,
)

__all__ = [
    "PRICES",
    "PRICES_AS_OF",
    "BudgetExceeded",
    "BudgetGuard",
    "BudgetedClient",
    "CallRecord",
    "Ledger",
    "PriceNotModelledError",
    "ProviderError",
    "ProviderFn",
    "ProviderResult",
    "TextOutput",
    "UnknownModelError",
    "cost_usd",
]
