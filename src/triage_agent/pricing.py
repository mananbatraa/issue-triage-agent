"""Token prices, so every run and every eval can report what it cost.

Prices are USD per million tokens on the Claude API (first-party rates). Cache writes use the
5-minute TTL multiplier (1.25x input) because the agent caches with the default TTL. Update the
table when prices change; an unknown model is reported as "unpriced" rather than guessed.
"""

from __future__ import annotations

from dataclasses import dataclass

from .models import Usage

CACHE_WRITE_MULTIPLIER = 1.25


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cache_read: float

    @property
    def cache_write(self) -> float:
        return self.input * CACHE_WRITE_MULTIPLIER


PRICES: dict[str, Price] = {
    "claude-fable-5-2": Price(input=8.00, output=40.00, cache_read=0.20),
    "claude-opus-5-5": Price(input=4.00, output=20.00, cache_read=0.20),
    "claude-opus-5": Price(input=5.00, output=25.00, cache_read=0.50),
    "claude-opus-4-8": Price(input=5.00, output=25.00, cache_read=0.50),
    "claude-sonnet-5-5": Price(input=2.00, output=10.00, cache_read=0.10),
    "claude-sonnet-5": Price(input=2.00, output=10.00, cache_read=0.20),
    "claude-haiku-5-5": Price(input=0.10, output=0.50, cache_read=0.01),
}


def price_for(model: str) -> Price | None:
    return PRICES.get(model)


def cost_usd(model: str, usage: Usage) -> float | None:
    """What ``usage`` cost on ``model``, or None when the model has no known price."""
    price = price_for(model)
    if price is None:
        return None
    return (
        usage.input_tokens * price.input
        + usage.output_tokens * price.output
        + usage.cache_read_input_tokens * price.cache_read
        + usage.cache_creation_input_tokens * price.cache_write
    ) / 1_000_000


def format_usd(value: float | None) -> str:
    if value is None:
        return "unpriced"
    return f"${value:.4f}" if value < 1 else f"${value:.2f}"
