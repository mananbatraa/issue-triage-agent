"""The model behind the agent: a small protocol, the Claude implementation and a scripted fake."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, cast

import anthropic
from anthropic.types.beta import BetaMessageParam, BetaOutputConfigParam, BetaToolParam

from .config import Settings
from .models import Usage
from .pricing import cost_usd

FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class LLMResponse:
    stop_reason: str
    content: list[Any]
    """Content blocks exactly as returned, appended back to the conversation unchanged."""
    tool_calls: list[ToolCall] = field(default_factory=list)
    text: str = ""
    usage: Usage = field(default_factory=Usage)
    refusal_category: str | None = None
    model: str = ""
    """The model that produced this response (after any server-side fallback)."""


def priced(usage: Usage, model: str) -> Usage:
    """``usage`` with its cost filled in from the price table."""
    cost = cost_usd(model, usage)
    return usage.model_copy(
        update={"cost_usd": cost or 0.0, "unpriced_calls": 0 if cost is not None else 1}
    )


class LLM(Protocol):
    def complete(
        self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> LLMResponse: ...


def _field(block: Any, name: str, default: Any = None) -> Any:
    if isinstance(block, dict):
        return block.get(name, default)
    return getattr(block, name, default)


def parse_content(content: Sequence[Any]) -> tuple[list[ToolCall], str]:
    calls: list[ToolCall] = []
    texts: list[str] = []
    for block in content:
        kind = _field(block, "type")
        if kind == "tool_use":
            raw_input = _field(block, "input") or {}
            calls.append(
                ToolCall(
                    id=str(_field(block, "id")),
                    name=str(_field(block, "name")),
                    input=dict(raw_input) if isinstance(raw_input, dict) else {},
                )
            )
        elif kind == "text":
            texts.append(str(_field(block, "text") or ""))
    return calls, "\n".join(t for t in texts if t)


class ClaudeLLM:
    """Claude over the Messages API, with adaptive thinking, prompt caching and refusal fallback.

    The agent hosts its own loop (it runs inside a GitHub Actions job and every tool call
    passes through code-enforced guardrails), so this uses the Messages API directly.
    """

    def __init__(self, settings: Settings, client: anthropic.Anthropic | None = None) -> None:
        self.settings = settings
        self.client = client or anthropic.Anthropic()

    def complete(
        self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> LLMResponse:
        betas: list[str] | anthropic.Omit = anthropic.omit
        fallbacks: Literal["default"] | anthropic.Omit = anthropic.omit
        if self.settings.fallbacks:
            betas, fallbacks = [FALLBACK_BETA], "default"
        response = self.client.beta.messages.create(
            model=self.settings.model,
            max_tokens=self.settings.max_output_tokens,
            system=[{"type": "text", "text": system}],
            tools=cast("list[BetaToolParam]", tools),
            messages=cast("list[BetaMessageParam]", messages),
            thinking={"type": "adaptive"},
            output_config=cast("BetaOutputConfigParam", {"effort": self.settings.effort}),
            cache_control={"type": "ephemeral"},
            betas=betas,
            fallbacks=fallbacks,
        )
        calls, text = parse_content(response.content)
        usage = response.usage
        served_by = str(getattr(response, "model", None) or self.settings.model)
        refusal = None
        details = getattr(response, "stop_details", None)
        if response.stop_reason == "refusal" and details is not None:
            refusal = getattr(details, "category", None)
        return LLMResponse(
            stop_reason=str(response.stop_reason),
            content=list(response.content),
            tool_calls=calls,
            text=text,
            usage=priced(
                Usage(
                    input_tokens=usage.input_tokens or 0,
                    output_tokens=usage.output_tokens or 0,
                    cache_read_input_tokens=usage.cache_read_input_tokens or 0,
                    cache_creation_input_tokens=usage.cache_creation_input_tokens or 0,
                ),
                served_by,
            ),
            refusal_category=refusal,
            model=served_by,
        )


Script = Callable[[str, list[dict[str, Any]], list[dict[str, Any]]], LLMResponse]


class ScriptedLLM:
    """Replays canned responses (or a function of the conversation). Used by tests and evals."""

    def __init__(self, responses: Sequence[LLMResponse | Script]) -> None:
        self._responses = list(responses)
        self.requests: list[list[dict[str, Any]]] = []

    def complete(
        self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> LLMResponse:
        self.requests.append([dict(m) for m in messages])
        if not self._responses:
            raise AssertionError("ScriptedLLM ran out of responses")
        nxt = self._responses.pop(0)
        return nxt(system, messages, tools) if callable(nxt) else nxt


def tool_use(
    name: str, tool_input: dict[str, Any], call_id: str | None = None, text: str = ""
) -> LLMResponse:
    """Build a response that calls one tool (test helper)."""
    call_id = call_id or f"toolu_{name}"
    content: list[Any] = []
    if text:
        content.append({"type": "text", "text": text})
    content.append({"type": "tool_use", "id": call_id, "name": name, "input": tool_input})
    calls, parsed_text = parse_content(content)
    return LLMResponse(
        "tool_use", content, calls, parsed_text, Usage(input_tokens=100, output_tokens=20)
    )


def text_reply(text: str, stop_reason: str = "end_turn") -> LLMResponse:
    content = [{"type": "text", "text": text}]
    return LLMResponse(stop_reason, content, [], text, Usage(input_tokens=100, output_tokens=20))
