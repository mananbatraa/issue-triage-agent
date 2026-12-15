from typing import Any

import pytest

from triage_agent.config import Settings
from triage_agent.executor import render_report
from triage_agent.llm import ClaudeLLM, priced
from triage_agent.models import Issue, Usage
from triage_agent.pricing import PRICES, cost_usd, format_usd, price_for


def test_cost_of_each_token_kind() -> None:
    usage = Usage(
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        cache_read_input_tokens=1_000_000,
        cache_creation_input_tokens=1_000_000,
    )
    # 4 input + 20 output + 0.20 cache read + 5 cache write (1.25x input)
    assert cost_usd("claude-opus-5-5", usage) == pytest.approx(29.20)
    assert cost_usd("claude-sonnet-5-5", Usage(input_tokens=500_000)) == pytest.approx(1.0)
    assert cost_usd("some-unknown-model", usage) is None


def test_price_table_is_sane() -> None:
    for model, price in PRICES.items():
        assert model.startswith("claude-")
        assert 0 < price.cache_read < price.input < price.cache_write < price.output
    assert price_for("claude-opus-5-5") is not None


def test_usage_sums_cost_and_flags_unpriced_responses() -> None:
    total = Usage()
    total.add(priced(Usage(input_tokens=1000, output_tokens=100), "claude-opus-5-5"))
    total.add(priced(Usage(input_tokens=1000, output_tokens=100), "claude-opus-5-5"))
    assert total.cost == pytest.approx(2 * (1000 * 4 + 100 * 20) / 1e6)
    total.add(priced(Usage(input_tokens=10), "mystery"))
    assert total.unpriced_calls == 1 and total.cost is None


def test_format_usd() -> None:
    assert format_usd(None) == "unpriced"
    assert format_usd(0.01234) == "$0.0123"
    assert format_usd(12.345) == "$12.35"


class _Usage:
    input_tokens = 2000
    output_tokens = 500
    cache_read_input_tokens = 10_000
    cache_creation_input_tokens = 0


class _Response:
    stop_reason = "end_turn"
    content: tuple[Any, ...] = ()
    usage = _Usage()
    stop_details = None

    def __init__(self, model: str) -> None:
        self.model = model


class _Client:
    def __init__(self, model: str) -> None:
        self.model = model
        self.beta = self
        self.messages = self

    def create(self, **_: Any) -> _Response:
        return _Response(self.model)


def test_claude_prices_at_the_model_that_served_the_response() -> None:
    settings = Settings()
    # A refusal fallback can answer from another model; it is billed at that model's rates.
    served = ClaudeLLM(settings, _Client("claude-sonnet-5-5")).complete("s", [], [])  # type: ignore[arg-type]
    assert served.model == "claude-sonnet-5-5"
    assert served.usage.cost == pytest.approx((2000 * 2 + 500 * 10 + 10_000 * 0.10) / 1e6)
    unknown = ClaudeLLM(settings, _Client("claude-next")).complete("s", [], [])  # type: ignore[arg-type]
    assert unknown.usage.cost is None


def test_report_footer_shows_usage_and_cost() -> None:
    usage = priced(
        Usage(input_tokens=1200, cache_read_input_tokens=800, output_tokens=50), "claude-opus-5-5"
    )
    text = render_report(Issue(number=1, title="t"), None, None, "refusal", usage, 3)
    assert "3 turns, 2,000 input tokens (800 from cache), 50 output tokens" in text
    assert "cost $0.0060" in text
