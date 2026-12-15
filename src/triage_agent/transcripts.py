"""Record model responses to JSONL and replay them, so a Claude eval can be reproduced offline.

A live eval costs tokens and needs an API key; its numbers also drift from run to run. With
``triage-agent eval --agent claude --record DIR`` every response is written to
``DIR/issue-<n>.jsonl`` and ``triage-agent eval --agent replay --replay DIR`` later rebuilds
the exact same report with no network access: the agent loop, tools, guardrails, executor and
hidden tests all run for real, only the model is served from disk.

Each line holds the response plus a digest of the request it answered. On replay the digest of
the new request is compared: a mismatch means the conversation diverged (a prompt, tool or
fixture changed since recording). In strict mode that is an error; otherwise it is counted so
the report can say the replay is no longer faithful.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .llm import LLM, LLMResponse, parse_content
from .models import Usage

FORMAT_VERSION = 1

_VOLATILE = [
    (re.compile(r"triage-tests-[A-Za-z0-9_]+"), "triage-tests-X"),
    (re.compile(r"\b\d+(?:\.\d+)?s\b"), "Ns"),
]


class ReplayError(RuntimeError):
    """The transcript does not match the conversation being replayed."""


def to_jsonable(value: Any) -> Any:
    """SDK content blocks (pydantic models) and plain containers -> JSON-safe values."""
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", exclude_none=True)
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [to_jsonable(v) for v in value]
    return value


def request_digest(system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> str:
    """A stable hash of a request, ignoring temp paths and timings in tool output."""
    text = json.dumps(
        {"system": system, "messages": to_jsonable(messages), "tools": to_jsonable(tools)},
        sort_keys=True,
        ensure_ascii=False,
    )
    for pattern, replacement in _VOLATILE:
        text = pattern.sub(replacement, text)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def response_to_record(response: LLMResponse, digest: str) -> dict[str, Any]:
    return {
        "v": FORMAT_VERSION,
        "request": digest,
        "model": response.model,
        "stop_reason": response.stop_reason,
        "refusal_category": response.refusal_category,
        "content": to_jsonable(response.content),
        "usage": response.usage.model_dump(),
    }


def record_to_response(record: dict[str, Any]) -> LLMResponse:
    if record.get("v") != FORMAT_VERSION:
        raise ReplayError(f"unsupported transcript version {record.get('v')!r}")
    content = list(record["content"])
    calls, text = parse_content(content)
    return LLMResponse(
        stop_reason=str(record["stop_reason"]),
        content=content,
        tool_calls=calls,
        text=text,
        usage=Usage.model_validate(record["usage"]),
        refusal_category=record.get("refusal_category"),
        model=str(record.get("model") or ""),
    )


def transcript_path(directory: Path, issue_number: int) -> Path:
    return directory / f"issue-{issue_number}.jsonl"


class RecordingLLM:
    """Wraps a model and appends every response to a JSONL file (truncated on creation)."""

    def __init__(self, inner: LLM, path: Path) -> None:
        self.inner = inner
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
        self._lock = threading.Lock()

    def complete(
        self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> LLMResponse:
        digest = request_digest(system, messages, tools)
        response = self.inner.complete(system, messages, tools)
        line = json.dumps(response_to_record(response, digest), ensure_ascii=False)
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        return response


def load_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ReplayError(f"no transcript at {path}")
    records = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ReplayError(f"{path}:{number}: invalid JSON: {exc}") from exc
    return records


class ReplayLLM:
    """Serves recorded responses in order, checking each request against the recording."""

    def __init__(self, records: Iterable[dict[str, Any]], strict: bool = False) -> None:
        self._records = list(records)
        self.strict = strict
        self.mismatches = 0
        self.served = 0

    @classmethod
    def from_file(cls, path: Path, strict: bool = False) -> ReplayLLM:
        return cls(load_records(path), strict)

    @property
    def remaining(self) -> int:
        return len(self._records) - self.served

    def complete(
        self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> LLMResponse:
        if self.served >= len(self._records):
            raise ReplayError(
                f"transcript exhausted after {self.served} responses; the agent asked for more"
            )
        record = self._records[self.served]
        self.served += 1
        if record.get("request") != request_digest(system, messages, tools):
            self.mismatches += 1
            if self.strict:
                raise ReplayError(
                    f"request {self.served} differs from the recording "
                    "(prompt, tools or fixture changed since it was made)"
                )
        return record_to_response(record)
