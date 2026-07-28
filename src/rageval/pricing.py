"""Token pricing so cost can be reported in dollars, not just token counts.

Prices are USD per 1,000 tokens and are intentionally data, not code: they change
often and vary by provider. Local and mock models cost nothing to run (compute is
free on your own machine for the purposes of this metric), so they price at zero —
which the README notes when interpreting the cost column.
"""

from __future__ import annotations

from dataclasses import dataclass

from rageval.types import TokenUsage


@dataclass(frozen=True)
class Price:
    """USD per 1,000 prompt / completion tokens."""

    prompt_per_1k: float
    completion_per_1k: float


# Published list prices at the time of writing. Update as vendors change them.
# Unknown models fall back to zero so a run never crashes on pricing.
PRICES: dict[str, Price] = {
    "mock": Price(0.0, 0.0),
    "gpt-4o-mini": Price(0.00015, 0.0006),
    "gpt-4o": Price(0.005, 0.015),
    "claude-3-5-haiku-latest": Price(0.0008, 0.004),
    "claude-3-5-sonnet-latest": Price(0.003, 0.015),
}


def price_for(model: str) -> Price:
    """Look up a price, defaulting to free for local/unknown models."""
    return PRICES.get(model, Price(0.0, 0.0))


def usd_cost(model: str, usage: TokenUsage) -> float:
    """Dollar cost of one call given the model and its token usage."""
    price = price_for(model)
    return (
        usage.prompt_tokens / 1000.0 * price.prompt_per_1k
        + usage.completion_tokens / 1000.0 * price.completion_per_1k
    )
