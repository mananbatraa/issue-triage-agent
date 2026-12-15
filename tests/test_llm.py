import json
from typing import Any

import anthropic
import httpx2 as httpx

from triage_agent.config import Settings
from triage_agent.llm import FALLBACK_BETA, ClaudeLLM, ScriptedLLM, parse_content, text_reply

MESSAGE = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-opus-5-5",
    "content": [
        {"type": "thinking", "thinking": "", "signature": "sig"},
        {"type": "text", "text": "Looking."},
        {"type": "tool_use", "id": "toolu_1", "name": "list_files", "input": {"prefix": "src"}},
    ],
    "stop_reason": "tool_use",
    "stop_sequence": None,
    "usage": {
        "input_tokens": 10,
        "output_tokens": 5,
        "cache_read_input_tokens": 100,
        "cache_creation_input_tokens": 7,
    },
}


def make(settings: Settings, payload: dict[str, Any]) -> tuple[ClaudeLLM, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=payload)

    client = anthropic.Anthropic(
        api_key="test-key",
        base_url="https://api.test",
        http_client=anthropic.DefaultHttpxClient(transport=httpx.MockTransport(handler)),
        max_retries=0,
    )
    return ClaudeLLM(settings, client), seen


TOOLS = [
    {
        "name": "list_files",
        "description": "d",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
    }
]


def test_request_shape_and_parsing() -> None:
    llm, seen = make(Settings(effort="high"), MESSAGE)
    response = llm.complete("SYSTEM", [{"role": "user", "content": "hi"}], TOOLS)
    body = json.loads(seen[0].content)
    assert body["model"] == "claude-opus-5-5"
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"] == {"effort": "high"}
    assert body["cache_control"] == {"type": "ephemeral"}
    assert body["fallbacks"] == "default"
    assert body["system"] == [{"type": "text", "text": "SYSTEM"}]
    assert body["tools"][0]["strict"] is True
    assert "tool_choice" not in body and "temperature" not in body
    assert FALLBACK_BETA in seen[0].headers["anthropic-beta"]
    assert response.stop_reason == "tool_use" and response.text == "Looking."
    assert response.tool_calls[0].name == "list_files"
    assert response.tool_calls[0].input == {"prefix": "src"}
    assert response.usage.total_input == 117 and response.usage.output_tokens == 5
    assert len(response.content) == 3  # thinking block kept for the next request


def test_fallbacks_can_be_disabled() -> None:
    llm, seen = make(Settings(fallbacks=False, effort="medium"), MESSAGE)
    llm.complete("S", [{"role": "user", "content": "hi"}], TOOLS)
    body = json.loads(seen[0].content)
    assert "fallbacks" not in body
    assert FALLBACK_BETA not in seen[0].headers.get("anthropic-beta", "")
    assert body["output_config"] == {"effort": "medium"}


def test_refusal_category() -> None:
    refusal = {
        **MESSAGE,
        "content": [],
        "stop_reason": "refusal",
        "stop_details": {"type": "refusal", "category": "cyber", "explanation": "x"},
    }
    llm, _ = make(Settings(), refusal)
    response = llm.complete("S", [{"role": "user", "content": "hi"}], TOOLS)
    assert response.stop_reason == "refusal" and response.refusal_category == "cyber"


def test_parse_content_ignores_other_blocks() -> None:
    calls, text = parse_content(
        [
            {"type": "thinking", "thinking": ""},
            {"type": "text", "text": "a"},
            {"type": "tool_use", "id": "1", "name": "x", "input": "not-a-dict"},
            {"type": "text", "text": "b"},
        ]
    )
    assert text == "a\nb" and calls[0].input == {}


def test_scripted_llm_records_and_runs_out() -> None:
    llm = ScriptedLLM([text_reply("one"), lambda s, m, t: text_reply(f"{len(m)} messages")])
    assert llm.complete("s", [{"role": "user", "content": "x"}], []).text == "one"
    assert llm.complete("s", [{"role": "user", "content": "x"}], []).text == "1 messages"
    assert len(llm.requests) == 2
    try:
        llm.complete("s", [], [])
    except AssertionError as exc:
        assert "ran out" in str(exc)
    else:
        raise AssertionError("expected AssertionError")
