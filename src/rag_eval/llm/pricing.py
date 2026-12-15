"""The one price table for every paid model, with its date and sources, and the cost formula."""

from dataclasses import dataclass
from datetime import date

# Prices were checked against both source pages on this date. Update it when a price changes.
# claude-sonnet-5-5 and claude-haiku-5-5 were checked again on 2026-12-14: unchanged.
PRICES_AS_OF = date(2026, 12, 2)

ANTHROPIC_PRICING_URL = "https://platform.claude.com/docs/en/about-claude/pricing"
VOYAGE_PRICING_URL = "https://docs.voyageai.com/docs/pricing"

TOKENS_PER_MTOK = 1_000_000


class UnknownModelError(KeyError):
    """Raised when a (provider, model) pair is not in the price table."""


class PriceNotModelledError(ValueError):
    """Raised when a call falls in a price tier the table does not model."""


@dataclass(frozen=True)
class ModelPrice:
    """List price in USD per million tokens, plus where it came from.

    max_prompt_tokens: the price only holds up to this many input tokens. Above it the provider
    charges a higher tier that we do not model, so cost_usd refuses rather than under-count.
    """

    input_usd_per_mtok: float
    output_usd_per_mtok: float
    source_url: str
    max_prompt_tokens: int | None = None


# Standard (non-batch, non-cached, global-routing) list prices. Embedding and rerank models
# bill input tokens only. Voyage's free-token allowance is ignored, so recorded spend is an
# upper bound.
PRICES: dict[tuple[str, str], ModelPrice] = {
    ("anthropic", "claude-opus-5-5"): ModelPrice(4.00, 20.00, ANTHROPIC_PRICING_URL),
    ("anthropic", "claude-sonnet-5-5"): ModelPrice(2.00, 10.00, ANTHROPIC_PRICING_URL),
    ("anthropic", "claude-haiku-5-5"): ModelPrice(
        0.10, 0.50, ANTHROPIC_PRICING_URL, max_prompt_tokens=100_000
    ),
    ("voyage", "voyage-4-large"): ModelPrice(0.12, 0.0, VOYAGE_PRICING_URL),
    ("voyage", "voyage-4"): ModelPrice(0.06, 0.0, VOYAGE_PRICING_URL),
    ("voyage", "voyage-4-lite"): ModelPrice(0.02, 0.0, VOYAGE_PRICING_URL),
    ("voyage", "rerank-3"): ModelPrice(0.05, 0.0, VOYAGE_PRICING_URL),
}


def get_price(provider: str, model: str) -> ModelPrice:
    """(provider, model) -> its ModelPrice; raises UnknownModelError if it is not in the table."""
    try:
        return PRICES[(provider, model)]
    except KeyError:
        raise UnknownModelError(f"No price for {provider}/{model}; add it to PRICES") from None


def cost_usd(provider: str, model: str, input_tokens: int, output_tokens: int) -> float:
    """Token counts -> USD at list price. Fails closed on unknown models and unmodelled tiers."""
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts must be non-negative")
    price = get_price(provider, model)
    if price.max_prompt_tokens is not None and input_tokens > price.max_prompt_tokens:
        raise PriceNotModelledError(
            f"{provider}/{model}: {input_tokens} input tokens is above the "
            f"{price.max_prompt_tokens}-token tier this table models"
        )
    return (
        input_tokens * price.input_usd_per_mtok + output_tokens * price.output_usd_per_mtok
    ) / TOKENS_PER_MTOK
