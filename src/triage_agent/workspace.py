"""Read-only view of the repository checkout, plus sandboxed patch application and test runs."""

from __future__ import annotations

import difflib
import logging
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from . import sandbox
from .config import Policy
from .guardrails import PathError, is_denied, normalize_path
from .models import FileEdit
from .sandbox import SandboxConfig

log = logging.getLogger(__name__)

SKIP_DIRS = frozenset(
    {
        ".git",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "dist",
        "build",
        ".tox",
    }
)
MAX_FILE_BYTES = 200_000
ENV_PASSTHROUGH = (
    "PATH",
    "HOME",
    "LANG",
    "LC_ALL",
    "VIRTUAL_ENV",
    "PYTHONPATH",
    "TERM",
    "SYSTEMROOT",
)
"""The only variables a test run inherits. The sandbox keeps it from reading the others back."""


class WorkspaceError(ValueError):
    pass


@dataclass(frozen=True)
class TestRun:
    __test__ = False  # not a pytest test class

    passed: bool
    exit_code: int | None
    output: str
    timed_out: bool = False

    def summary(self, limit: int = 3000) -> str:
        status = "timed out" if self.timed_out else ("passed" if self.passed else "failed")
        tail = self.output[-limit:]
        return f"tests {status} (exit {self.exit_code})\n{tail}"


@dataclass(frozen=True)
class Patch:
    files: dict[str, str]
    """New full contents per repo-relative path."""
    diff: str


class Workspace:
    def __init__(
        self, root: Path, policy: Policy, sandbox_config: SandboxConfig | None = None
    ) -> None:
        self.root = root.resolve()
        self.policy = policy
        self.sandbox = sandbox_config or SandboxConfig()

    def _resolve(self, path: str) -> tuple[str, Path]:
        try:
            clean = normalize_path(path)
        except PathError as exc:
            raise WorkspaceError(str(exc)) from exc
        if is_denied(clean, self.policy.fix.denied_paths):
            raise WorkspaceError(f"{clean} is a protected path and cannot be read")
        full = (self.root / clean).resolve()
        if not full.is_relative_to(self.root):
            raise WorkspaceError(f"{clean} escapes the repository")
        return clean, full

    def list_files(self, prefix: str = "", limit: int = 400) -> list[str]:
        files: list[str] = []
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            rel_dir = Path(dirpath).relative_to(self.root).as_posix()
            for name in sorted(filenames):
                rel = name if rel_dir == "." else f"{rel_dir}/{name}"
                if rel.startswith(prefix) and not is_denied(rel, self.policy.fix.denied_paths):
                    files.append(rel)
                    if len(files) >= limit:
                        return files
        return files

    def read_text(self, path: str) -> str | None:
        """Contents of ``path`` or ``None`` if it does not exist."""
        _, full = self._resolve(path)
        if not full.is_file():
            return None
        if full.stat().st_size > MAX_FILE_BYTES:
            raise WorkspaceError(f"{path} is larger than {MAX_FILE_BYTES} bytes")
        try:
            return full.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise WorkspaceError(f"{path} is not UTF-8 text") from exc

    def read_file(self, path: str, start: int = 1, end: int | None = None) -> str:
        text = self.read_text(path)
        if text is None:
            raise WorkspaceError(f"{path} does not exist")
        lines = text.splitlines()
        start = max(start, 1)
        stop = len(lines) if end is None else min(end, len(lines))
        width = len(str(stop))
        return "\n".join(f"{n:>{width}}  {lines[n - 1]}" for n in range(start, stop + 1))

    def search(self, pattern: str, limit: int = 50) -> list[str]:
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            raise WorkspaceError(f"invalid regex: {exc}") from exc
        hits: list[str] = []
        for rel in self.list_files(limit=5000):
            full = self.root / rel
            if full.stat().st_size > MAX_FILE_BYTES:
                continue
            try:
                text = full.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            for number, line in enumerate(text.splitlines(), 1):
                if regex.search(line):
                    hits.append(f"{rel}:{number}: {line.strip()[:200]}")
                    if len(hits) >= limit:
                        return hits
        return hits

    def apply_edits(self, edits: list[FileEdit]) -> Patch:
        """Apply search/replace edits in memory and return new contents plus a unified diff."""
        originals: dict[str, str | None] = {}
        current: dict[str, str] = {}
        for edit in edits:
            clean, _ = self._resolve(edit.path)
            if clean not in originals:
                originals[clean] = self.read_text(clean)
                if originals[clean] is not None:
                    current[clean] = originals[clean] or ""
            if edit.old == "":
                if clean in current:
                    raise WorkspaceError(f"{clean} already exists; give `old` text to replace")
                current[clean] = edit.new
                continue
            if clean not in current:
                raise WorkspaceError(f"{clean} does not exist")
            count = current[clean].count(edit.old)
            if count != 1:
                where = "not found" if count == 0 else f"found {count} times"
                raise WorkspaceError(f"edit for {clean}: `old` text {where}; it must match once")
            current[clean] = current[clean].replace(edit.old, edit.new, 1)
        diff_parts: list[str] = []
        changed: dict[str, str] = {}
        for path, new in current.items():
            old = originals.get(path)
            if old == new:
                continue
            changed[path] = new
            diff_parts.extend(
                difflib.unified_diff(
                    (old or "").splitlines(keepends=True),
                    new.splitlines(keepends=True),
                    fromfile=f"a/{path}" if old is not None else "/dev/null",
                    tofile=f"b/{path}",
                )
            )
        diff = "".join(line if line.endswith("\n") else line + "\n" for line in diff_parts)
        return Patch(files=changed, diff=diff)

    def run_tests(
        self,
        patch: Patch,
        timeout_s: int,
        extra_files: dict[str, str] | None = None,
    ) -> TestRun:
        """Copy the checkout to a temp dir, apply ``patch`` and run the policy's test command."""
        with tempfile.TemporaryDirectory(prefix="triage-tests-") as tmp:
            target = Path(tmp) / "repo"
            shutil.copytree(
                self.root, target, ignore=shutil.ignore_patterns(".git", "__pycache__", ".venv")
            )
            for path, content in {**patch.files, **(extra_files or {})}.items():
                dest = target / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")
            env = {k: os.environ[k] for k in ENV_PASSTHROUGH if k in os.environ}
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            for variable, name in (("TMPDIR", "tmp"), ("XDG_CACHE_HOME", "cache")):
                (Path(tmp) / name).mkdir()
                env[variable] = str(Path(tmp) / name)
            if (target / "src").is_dir():
                # An editable install points at the original checkout; without this the tests
                # would import the unpatched code from there.
                env["PYTHONPATH"] = os.pathsep.join(
                    p for p in (str(target / "src"), env.get("PYTHONPATH")) if p
                )
            command = self.policy.fix.test_command
            if not self.sandbox.enabled:
                return _run_unconfined(command, target, env, timeout_s)
            result = sandbox.run(
                command,
                cwd=target,
                env=env,
                timeout_s=timeout_s,
                write=[Path(tmp)],
                checkout=self.root,
                config=self.sandbox,
            )
            if result.error:
                log.error("no tests were run: %s", result.error)
                return TestRun(False, None, f"{result.output}{result.error}")
            return TestRun(
                result.exit_code == 0, result.exit_code, result.output, timed_out=result.timed_out
            )


def _run_unconfined(command: list[str], cwd: Path, env: dict[str, str], timeout_s: int) -> TestRun:
    """TRIAGE_SANDBOX=off: for machines without Landlock where the operator accepts the risk."""
    try:
        proc = subprocess.run(
            command,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout if isinstance(exc.stdout, str) else ""
        return TestRun(False, None, out, timed_out=True)
    except FileNotFoundError as exc:
        return TestRun(False, None, f"test command not found: {exc}")
    return TestRun(proc.returncode == 0, proc.returncode, proc.stdout + proc.stderr)
