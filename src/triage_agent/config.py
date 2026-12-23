"""Runtime settings (environment variables) and the per-repository policy file."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .sandbox import SandboxConfig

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


def _sandbox(env: Mapping[str, str]) -> SandboxConfig:
    mode = env.get("TRIAGE_SANDBOX", "").strip().lower() or "required"
    if mode not in {"required", "off"}:
        raise ConfigError(f"TRIAGE_SANDBOX must be required|off, got {mode!r}")
    extra = tuple(p for p in env.get("TRIAGE_SANDBOX_READ", "").split(os.pathsep) if p)
    for path in extra:
        if not Path(path).expanduser().is_absolute():
            raise ConfigError(f"TRIAGE_SANDBOX_READ needs absolute paths, got {path!r}")
    return SandboxConfig(
        enabled=mode == "required",
        network=_bool(env.get("TRIAGE_SANDBOX_NETWORK", "false"), "TRIAGE_SANDBOX_NETWORK"),
        extra_read=extra,
    )


def _cost(value: str, name: str) -> float | None:
    """A dollar amount, or None (no cap) when empty."""
    if not value.strip():
        return None
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a dollar amount, got {value!r}") from exc
    if not parsed > 0 or parsed == float("inf"):
        raise ConfigError(f"{name} must be a positive dollar amount, got {value!r}")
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
    max_cost_usd: float | None = None
    """Per-issue spend cap; None means only the token budget applies."""
    fallbacks: bool = True
    dry_run: bool = True
    workspace: Path = Path()
    test_timeout_s: int = 300
    sandbox: SandboxConfig = SandboxConfig()
    """Set by the operator, not the repository's policy file: in App mode that file belongs to
    whoever installed the App, and must not be able to widen what its own tests can reach."""
    github_max_retries: int = 4
    github_max_wait_s: int = 90
    app_id: str | None = None
    app_private_key: str | None = Field(default=None, repr=False)
    webhook_secret: str | None = Field(default=None, repr=False)
    serve_host: str = "0.0.0.0"  # noqa: S104 - the App server listens inside a container
    serve_port: int = 8080
    workers: int = 2
    queue_size: int = 100
    max_repo_mb: int = 200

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
            max_cost_usd=_cost(e.get("TRIAGE_MAX_COST_USD", ""), "TRIAGE_MAX_COST_USD"),
            fallbacks=_bool(e.get("TRIAGE_FALLBACKS", "true"), "TRIAGE_FALLBACKS"),
            dry_run=_bool(e.get("TRIAGE_DRY_RUN", "true"), "TRIAGE_DRY_RUN"),
            workspace=Path(e.get("GITHUB_WORKSPACE", ".")),
            test_timeout_s=_int(e.get("TRIAGE_TEST_TIMEOUT", "300"), "TRIAGE_TEST_TIMEOUT", 1),
            sandbox=_sandbox(e),
            github_max_retries=_int(
                e.get("TRIAGE_GITHUB_MAX_RETRIES", "4"), "TRIAGE_GITHUB_MAX_RETRIES", 0
            ),
            github_max_wait_s=_int(
                e.get("TRIAGE_GITHUB_MAX_WAIT", "90"), "TRIAGE_GITHUB_MAX_WAIT", 0
            ),
            app_id=e.get("TRIAGE_APP_ID") or None,
            app_private_key=_private_key(e),
            webhook_secret=e.get("TRIAGE_WEBHOOK_SECRET") or None,
            serve_host=e.get("TRIAGE_SERVE_HOST", "0.0.0.0"),  # noqa: S104
            serve_port=_int(e.get("TRIAGE_SERVE_PORT", "8080"), "TRIAGE_SERVE_PORT", 0),
            workers=_int(e.get("TRIAGE_WORKERS", "2"), "TRIAGE_WORKERS", 1),
            queue_size=_int(e.get("TRIAGE_QUEUE_SIZE", "100"), "TRIAGE_QUEUE_SIZE", 1),
            max_repo_mb=_int(e.get("TRIAGE_MAX_REPO_MB", "200"), "TRIAGE_MAX_REPO_MB", 1),
        )

    def require_app(self) -> tuple[str, str, str]:
        """(app id, private key, webhook secret), or a ConfigError naming what is missing."""
        missing = [
            name
            for name, value in (
                ("TRIAGE_APP_ID", self.app_id),
                ("TRIAGE_APP_PRIVATE_KEY (or TRIAGE_APP_PRIVATE_KEY_FILE)", self.app_private_key),
                ("TRIAGE_WEBHOOK_SECRET", self.webhook_secret),
            )
            if not value
        ]
        if missing:
            raise ConfigError("the App server needs " + ", ".join(missing))
        assert self.app_id and self.app_private_key and self.webhook_secret
        return self.app_id, self.app_private_key, self.webhook_secret


def _private_key(env: Mapping[str, str]) -> str | None:
    """The App's PEM key, inline (``\\n`` escapes allowed) or from a file."""
    inline = env.get("TRIAGE_APP_PRIVATE_KEY")
    path = env.get("TRIAGE_APP_PRIVATE_KEY_FILE")
    if inline and path:
        raise ConfigError("set TRIAGE_APP_PRIVATE_KEY or TRIAGE_APP_PRIVATE_KEY_FILE, not both")
    if path:
        try:
            inline = Path(path).read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigError(f"TRIAGE_APP_PRIVATE_KEY_FILE: {exc}") from exc
    if not inline:
        return None
    key = inline.replace("\\n", "\n").strip() + "\n"
    if "PRIVATE KEY-----" not in key:
        raise ConfigError("the App private key is not a PEM private key")
    return key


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
