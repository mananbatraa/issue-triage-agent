"""Domain types shared by the agent, the executor and the eval harness."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Priority(StrEnum):
    """P0 is an outage or data loss; P3 is nice to have."""

    P0 = "p0"
    P1 = "p1"
    P2 = "p2"
    P3 = "p3"

    @property
    def rank(self) -> int:
        return int(self.value[1])


class IssueKind(StrEnum):
    BUG = "bug"
    FEATURE = "feature"
    DOCS = "docs"
    QUESTION = "question"
    OTHER = "other"


class Comment(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: int
    author: str
    body: str
    author_is_bot: bool = False


class Issue(BaseModel):
    model_config = ConfigDict(frozen=True)

    number: int
    title: str
    body: str = ""
    state: str = "open"
    labels: tuple[str, ...] = ()
    author: str = "someone"
    author_is_bot: bool = False
    is_pull_request: bool = False
    comments: tuple[Comment, ...] = ()

    @field_validator("body", mode="before")
    @classmethod
    def _none_body(cls, value: object) -> object:
        return "" if value is None else value


class FileEdit(BaseModel):
    """A search-and-replace edit. ``old`` must match exactly once (or be empty to create a file)."""

    model_config = ConfigDict(extra="forbid")

    path: Annotated[str, Field(min_length=1, max_length=300)]
    old: str
    new: str


class ProposedFix(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: Annotated[str, Field(min_length=1, max_length=2000)]
    edits: Annotated[list[FileEdit], Field(min_length=1, max_length=20)]


class TriageDecision(BaseModel):
    """What the agent wants done. The executor decides what is actually allowed."""

    model_config = ConfigDict(extra="forbid")

    kind: IssueKind
    labels: list[str] = Field(default_factory=list, max_length=10)
    priority: Priority
    duplicate_of: int | None = None
    duplicate_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    clarifying_questions: list[str] = Field(default_factory=list, max_length=5)
    fix: ProposedFix | None = None
    summary: Annotated[str, Field(min_length=1, max_length=4000)]

    @field_validator("labels")
    @classmethod
    def _dedupe_labels(cls, labels: list[str]) -> list[str]:
        seen: list[str] = []
        for label in labels:
            cleaned = label.strip()
            if cleaned and cleaned not in seen:
                seen.append(cleaned)
        return seen

    @property
    def needs_info(self) -> bool:
        return bool(self.clarifying_questions)


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cost_usd: float = 0.0
    """Priced per response at the model that served it (a fallback can change the model)."""
    unpriced_calls: int = 0
    """Responses from a model with no known price; their tokens are not in ``cost_usd``."""

    def add(self, other: Usage) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_read_input_tokens += other.cache_read_input_tokens
        self.cache_creation_input_tokens += other.cache_creation_input_tokens
        self.cost_usd += other.cost_usd
        self.unpriced_calls += other.unpriced_calls

    @property
    def cost(self) -> float | None:
        """Total cost, or None when any response could not be priced."""
        return None if self.unpriced_calls else round(self.cost_usd, 6)

    @property
    def total_input(self) -> int:
        return self.input_tokens + self.cache_read_input_tokens + self.cache_creation_input_tokens
