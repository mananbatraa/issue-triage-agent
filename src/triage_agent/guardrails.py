"""Hard limits enforced in code, whatever the model asks for.

Every write the agent proposes passes through here: file paths, diff size, secrets in diffs
and comments, and the label allowlist. The model is told about these limits so it can stay
inside them, but it is never trusted to.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import PurePosixPath

from .config import FixPolicy, Policy

ALWAYS_DENIED = (
    ".git/**",
    ".github/**",
    "**/.env",
    "**/.env.*",
    "**/*.pem",
    "**/*.key",
    "**/*.p12",
    "**/id_rsa*",
    "**/secrets/**",
    "**/.npmrc",
    "**/.pypirc",
)
"""Paths the agent may neither read nor change, regardless of the policy file."""

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("AWS access key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("GitHub token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,}\b")),
    ("GitHub fine-grained token", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{60,}\b")),
    ("Anthropic API key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}")),
    ("OpenAI-style API key", re.compile(r"\bsk-[A-Za-z0-9]{32,}\b")),
    ("Slack token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("private key", re.compile(r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----")),
    (
        "hard-coded credential",
        re.compile(
            r"(?i)\b(?:api[_-]?key|secret|passw(?:or)?d|access[_-]?token|auth[_-]?token)\b"
            r"\s*[:=]\s*['\"][^'\"\s]{12,}['\"]"
        ),
    ),
)


@lru_cache(maxsize=256)
def _glob_regex(pattern: str) -> re.Pattern[str]:
    out = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out) + r"\Z")


def glob_match(path: str, pattern: str) -> bool:
    return _glob_regex(pattern).match(path) is not None


class PathError(ValueError):
    pass


def normalize_path(path: str) -> str:
    """Return a clean repo-relative POSIX path or raise :class:`PathError`."""
    raw = path.strip().replace("\\", "/")
    if not raw or raw.startswith("/") or re.match(r"^[A-Za-z]:", raw):
        raise PathError(f"{path!r} must be a relative path inside the repository")
    parts = PurePosixPath(raw).parts
    if any(part == ".." for part in parts):
        raise PathError(f"{path!r} escapes the repository")
    clean = "/".join(part for part in parts if part not in ("", "."))
    if not clean:
        raise PathError(f"{path!r} is not a file path")
    return clean


def is_denied(path: str, extra: list[str] | tuple[str, ...] = ()) -> bool:
    return any(glob_match(path, pattern) for pattern in (*ALWAYS_DENIED, *extra))


def can_read(path: str, policy: Policy) -> bool:
    try:
        clean = normalize_path(path)
    except PathError:
        return False
    return not is_denied(clean, policy.fix.denied_paths)


def find_secrets(text: str) -> list[str]:
    """Names of secret patterns found in ``text`` (empty when clean)."""
    return [name for name, pattern in SECRET_PATTERNS if pattern.search(text)]


@dataclass(frozen=True)
class DiffStat:
    files: int
    added: int
    removed: int

    @property
    def changed(self) -> int:
        return self.added + self.removed


def diffstat(unified_diff: str) -> DiffStat:
    files = added = removed = 0
    for line in unified_diff.splitlines():
        if line.startswith("+++ "):
            files += 1
        elif line.startswith("+") and not line.startswith("+++"):
            added += 1
        elif line.startswith("-") and not line.startswith("---"):
            removed += 1
    return DiffStat(files, added, removed)


def added_lines(unified_diff: str) -> str:
    return "\n".join(
        line[1:]
        for line in unified_diff.splitlines()
        if line.startswith("+") and not line.startswith("+++")
    )


def check_fix_paths(paths: list[str], fix: FixPolicy) -> list[str]:
    """Violations for the set of files a fix touches."""
    problems: list[str] = []
    clean_paths: set[str] = set()
    for path in paths:
        try:
            clean = normalize_path(path)
        except PathError as exc:
            problems.append(str(exc))
            continue
        clean_paths.add(clean)
        if is_denied(clean, fix.denied_paths):
            problems.append(f"{clean} is a protected path")
        elif not any(glob_match(clean, pattern) for pattern in fix.allowed_paths):
            problems.append(f"{clean} is outside allowed_paths {fix.allowed_paths}")
    if len(clean_paths) > fix.max_files:
        problems.append(f"fix touches {len(clean_paths)} files; the limit is {fix.max_files}")
    return problems


def check_diff(unified_diff: str, fix: FixPolicy) -> list[str]:
    problems: list[str] = []
    stat = diffstat(unified_diff)
    if stat.changed == 0:
        problems.append("the fix changes nothing")
    if stat.changed > fix.max_changed_lines:
        problems.append(f"fix changes {stat.changed} lines; the limit is {fix.max_changed_lines}")
    secrets = find_secrets(added_lines(unified_diff))
    if secrets:
        problems.append(f"fix adds what looks like a secret ({', '.join(secrets)})")
    return problems


def filter_labels(labels: list[str], policy: Policy) -> tuple[list[str], list[str]]:
    """Split ``labels`` into (allowed, rejected) using the policy allowlist (case-insensitive)."""
    allowed_by_lower = {label.lower(): label for label in policy.allowed_label_set()}
    allowed: list[str] = []
    rejected: list[str] = []
    for label in labels:
        canonical = allowed_by_lower.get(label.strip().lower())
        if canonical is None:
            rejected.append(label)
        elif canonical not in allowed:
            allowed.append(canonical)
    return allowed, rejected
