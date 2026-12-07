"""The cost formula on known token counts, and the table's refusal to guess unknown prices."""

from datetime import date

import pytest

from rag_eval.llm.pricing import (
    PRICES,
    PRICES_AS_OF,
    PriceNotModelledError,
    UnknownModelError,
    cost_usd,
)


@pytest.mark.parametrize(
    ("provider", "model", "input_tokens", "output_tokens", "expected_usd"),
    [
        # 1,234 x $4/MTok + 567 x $20/MTok = 0.004936 + 0.01134
        ("anthropic", "claude-opus-5-5", 1_234, 567, 0.016276),
        ("anthropic", "claude-opus-5-5", 1_000_000, 1_000_000, 24.0),
        # 10,000 x $2/MTok + 2,000 x $10/MTok = 0.02 + 0.02
        ("anthropic", "claude-sonnet-5-5", 10_000, 2_000, 0.04),
        # Exactly at Haiku's 100K tier limit is still the base price: 100,000 x $0.10/MTok
        ("anthropic", "claude-haiku-5-5", 100_000, 0, 0.01),
        # Embeddings bill input only
        ("voyage", "voyage-4", 1_000_000, 0, 0.06),
        ("anthropic", "claude-opus-5-5", 0, 0, 0.0),
    ],
)
def test_cost_formula_on_known_token_counts(
    provider: str, model: str, input_tokens: int, output_tokens: int, expected_usd: float
) -> None:
    assert cost_usd(provider, model, input_tokens, output_tokens) == pytest.approx(expected_usd)


def test_unknown_model_raises() -> None:
    with pytest.raises(UnknownModelError):
        cost_usd("anthropic", "claude-not-a-model", 10, 10)


def test_haiku_above_modelled_tier_raises() -> None:
    with pytest.raises(PriceNotModelledError):
        cost_usd("anthropic", "claude-haiku-5-5", 100_001, 10)


def test_negative_tokens_raise() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        cost_usd("anthropic", "claude-opus-5-5", -1, 0)


def test_table_has_date_and_source_url_for_every_entry() -> None:
    assert isinstance(PRICES_AS_OF, date)
    for (provider, model), price in PRICES.items():
        assert price.source_url.startswith("https://"), f"{provider}/{model} has no source URL"
