"""Runtime settings (environment variables) and the per-repository policy file."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

DEFAULT_MODEL = "claude-opus-5-5"
POLICY_PATH = ".github/triage-agent.yml"


class ConfigError(ValueError):
    """Raised for invalid environment variables or policy files."""


def _bool(value: str, name: str) -> bool:
    lowered = value.strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off", ""}:
        return False
    raise ConfigError(f"{name} must be a boolean, got {value!r}")


def _int(value: str, name: str, minimum: int = 0) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {value!r}") from exc
    if parsed < minimum:
        raise ConfigError(f"{name} must be >= {minimum}, got {parsed}")
    return parsed


class Settings(BaseModel):
    """Process-level settings. Everything comes from environment variables (see .env.example)."""

    model_config = ConfigDict(frozen=True)

    github_token: str | None = None
    github_api_url: str = "https://api.github.com"
    repository: str | None = None
    model: str = DEFAULT_MODEL
    effort: str = "high"
    max_turns: int = 12
    max_input_tokens: int = 400_000
    max_output_tokens: int = 16_000
    fallbacks: bool = True
    dry_run: bool = True
    workspace: Path = Path()
    test_timeout_s: int = 300
    github_max_retries: int = 4
    github_max_wait_s: int = 90

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        e = os.environ if env is None else env
        effort = e.get("TRIAGE_EFFORT", "high")
        if effort not in {"low", "medium", "high", "xhigh", "max"}:
            raise ConfigError(f"TRIAGE_EFFORT must be low|medium|high|xhigh|max, got {effort!r}")
        return cls(
            github_token=e.get("GITHUB_TOKEN") or None,
            github_api_url=e.get("GITHUB_API_URL", "https://api.github.com").rstrip("/"),
            repository=e.get("GITHUB_REPOSITORY") or None,
            model=e.get("TRIAGE_MODEL", DEFAULT_MODEL),
            effort=effort,
            max_turns=_int(e.get("TRIAGE_MAX_TURNS", "12"), "TRIAGE_MAX_TURNS", 1),
            max_input_tokens=_int(
                e.get("TRIAGE_MAX_INPUT_TOKENS", "400000"), "TRIAGE_MAX_INPUT_TOKENS", 1000
            ),
            max_output_tokens=_int(
                e.get("TRIAGE_MAX_OUTPUT_TOKENS", "16000"), "TRIAGE_MAX_OUTPUT_TOKENS", 1024
            ),
            fallbacks=_bool(e.get("TRIAGE_FALLBACKS", "true"), "TRIAGE_FALLBACKS"),
            dry_run=_bool(e.get("TRIAGE_DRY_RUN", "true"), "TRIAGE_DRY_RUN"),
            workspace=Path(e.get("GITHUB_WORKSPACE", ".")),
            test_timeout_s=_int(e.get("TRIAGE_TEST_TIMEOUT", "300"), "TRIAGE_TEST_TIMEOUT", 1),
            github_max_retries=_int(
                e.get("TRIAGE_GITHUB_MAX_RETRIES", "4"), "TRIAGE_GITHUB_MAX_RETRIES", 0
            ),
            github_max_wait_s=_int(
                e.get("TRIAGE_GITHUB_MAX_WAIT", "90"), "TRIAGE_GITHUB_MAX_WAIT", 0
            ),
        )


class FixPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = False
    allowed_paths: list[str] = Field(default_factory=lambda: ["src/**", "lib/**"])
    denied_paths: list[str] = Field(default_factory=list)
    max_files: Annotated[int, Field(ge=1, le=50)] = 3
    max_changed_lines: Annotated[int, Field(ge=1, le=2000)] = 40
    test_command: list[str] = Field(default_factory=lambda: ["python", "-m", "pytest", "-q"])
    draft: bool = True
    kinds: list[str] = Field(default_factory=lambda: ["bug"])
    max_priority: str = "p1"
    """Highest-urgency priority the bot may fix on its own; P0s always go to a human."""

    @field_validator("test_command")
    @classmethod
    def _non_empty(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("test_command must not be empty")
        return value


class Policy(BaseModel):
    """`.github/triage-agent.yml` in the target repository."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    labels: list[str] = Field(
        default_factory=lambda: [
            "bug",
            "enhancement",
            "documentation",
            "question",
            "performance",
            "security",
            "good first issue",
        ]
    )
    label_descriptions: dict[str, str] = Field(default_factory=dict)
    priority_labels: dict[str, str] = Field(
        default_factory=lambda: {
            "p0": "priority: p0",
            "p1": "priority: p1",
            "p2": "priority: p2",
            "p3": "priority: p3",
        }
    )
    needs_info_label: str = "needs-info"
    duplicate_label: str = "duplicate"
    skip_label: str = "triage-agent:skip"
    duplicate_threshold: Annotated[float, Field(ge=0.0, le=1.0)] = 0.8
    close_duplicates: bool = False
    ask_questions: bool = True
    fix: FixPolicy = Field(default_factory=FixPolicy)
    project_context: str = ""

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> Policy:
        try:
            return cls.model_validate(dict(data or {}))
        except ValidationError as exc:
            raise ConfigError(f"invalid {POLICY_PATH}: {exc}") from exc

    @classmethod
    def load(cls, workspace: Path) -> Policy:
        path = workspace / POLICY_PATH
        if not path.is_file():
            return cls()
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ConfigError(f"{POLICY_PATH} is not valid YAML: {exc}") from exc
        if data is not None and not isinstance(data, dict):
            raise ConfigError(f"{POLICY_PATH} must be a mapping")
        return cls.from_mapping(data)

    def allowed_label_set(self) -> set[str]:
        return {
            *self.labels,
            *self.priority_labels.values(),
            self.needs_info_label,
            self.duplicate_label,
        }
