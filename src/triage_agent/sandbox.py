"""Run a repository's test command on model-written code without trusting that code.

Scrubbing the environment is not enough on its own: the tests run as the agent's user, so they
could read its secrets back from ``/proc/<pid>/environ``, the token ``actions/checkout`` leaves in
``.git/config``, or credential files in the home directory, and send them anywhere. ``run`` starts
the command through ``sandbox_exec``, which confines it with Landlock and seccomp. Both work
without root, inside containers, and on GitHub's hosted runners.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from . import sandbox_exec

MAX_OUTPUT_BYTES = 1_000_000
"""Only the tail of the output is kept, so a runaway test can't exhaust the agent's memory."""
KILL_GRACE_S = 20

SYSTEM_READ = (
    "/usr",
    "/bin",
    "/sbin",
    "/lib",
    "/lib32",
    "/lib64",
    "/opt",
    "/nix/store",
    "/home/linuxbrew/.linuxbrew",
    "/proc",
    "/sys",
)
ETC_READ = (
    "alternatives",
    "ca-certificates",
    "fonts",
    "group",
    "host.conf",
    "hosts",
    "java",
    "ld.so.cache",
    "ld.so.conf",
    "ld.so.conf.d",
    "locale.alias",
    "localtime",
    "mime.types",
    "nsswitch.conf",
    "os-release",
    "passwd",
    "pki",
    "protocols",
    "resolv.conf",
    "services",
    "ssl",
    "timezone",
)
"""Not all of /etc: it is a common place to mount an App's private key."""
HOME_READ = (
    ".bun",
    ".cargo/bin",
    ".cargo/git",
    ".cargo/registry",
    ".dotnet",
    ".gradle/caches",
    ".gradle/wrapper",
    ".local/bin",
    ".local/lib",
    ".local/share/mise",
    ".local/share/uv",
    ".m2/repository",
    ".nvm",
    ".pyenv",
    ".rbenv",
    ".rustup",
    ".sdkman/candidates",
    ".volta",
    "go",
)
"""Toolchains and package caches; not the home directory, which holds credentials."""
DEVICES = ("null", "zero", "full", "random", "urandom")


@dataclass(frozen=True)
class SandboxConfig:
    enabled: bool = True
    """When enabled, a machine that can't sandbox runs no tests, so no fix is ever accepted."""
    network: bool = False
    extra_read: tuple[str, ...] = ()


@dataclass(frozen=True)
class SandboxResult:
    output: str
    exit_code: int | None = None
    timed_out: bool = False
    error: str | None = None
    """Why the command never ran."""


def read_roots(env: Mapping[str, str], checkout: Path, extra: Sequence[str] = ()) -> list[str]:
    """What the command may read: system directories, toolchains, and nothing that is, or
    contains, the home directory or the original checkout."""
    home = Path(env.get("HOME") or "/nonexistent").resolve()
    found = [Path(p) for p in SYSTEM_READ]
    found += [Path("/etc") / name for name in ETC_READ]
    found += [home / name for name in HOME_READ]
    found += [Path(sys.prefix), Path(sys.base_prefix)]
    if env.get("VIRTUAL_ENV"):
        found.append(Path(env["VIRTUAL_ENV"]))
    for variable in ("PATH", "PYTHONPATH"):
        found += [p for p in map(Path, env.get(variable, "").split(os.pathsep)) if p.is_absolute()]
    for entry in map(Path, env.get("PATH", "").split(os.pathsep)):
        # A virtual environment's interpreter is a link to one installed somewhere else.
        if entry.is_absolute() and (entry.parent / "pyvenv.cfg").is_file():
            found += [entry.parent, (entry / "python").resolve().parent.parent]
    roots: list[str] = []
    for path in found:
        real = path.resolve()
        if home.is_relative_to(real) or checkout.resolve().is_relative_to(real):
            continue
        if str(real) not in roots and real.exists():
            roots.append(str(real))
    return roots + [str(Path(p).expanduser()) for p in extra]


def _drain(stream: IO[bytes], tail: bytearray) -> None:
    while chunk := os.read(stream.fileno(), 65536):
        tail += chunk
        del tail[:-MAX_OUTPUT_BYTES]


def run(
    command: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    timeout_s: float,
    write: Sequence[Path],
    checkout: Path,
    config: SandboxConfig,
) -> SandboxResult:
    """Run ``command`` confined; it can write only below ``write`` and leaves no process behind."""
    reason = sandbox_exec.unsupported_reason()
    if reason:
        return SandboxResult("", error=f"the test sandbox is unavailable: {reason}")
    status_read, status_write = os.pipe()
    spec = {
        "command": list(command),
        "read": read_roots(env, checkout, config.extra_read),
        "write": [*map(str, write), "/dev/shm"],  # noqa: S108 - POSIX semaphores live there
        "devices": [f"/dev/{name}" for name in DEVICES],
        "network": config.network,
        "timeout_s": timeout_s,
        "status_fd": status_write,
    }
    try:
        proc = subprocess.Popen(
            [sys.executable, "-I", sandbox_exec.__file__, json.dumps(spec)],
            cwd=cwd,
            env=dict(env),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            pass_fds=[status_write],
            start_new_session=True,
        )
    except OSError:
        os.close(status_read)
        raise
    finally:
        os.close(status_write)
    assert proc.stdout is not None
    tail = bytearray()
    reader = threading.Thread(target=_drain, args=(proc.stdout, tail), daemon=True)
    reader.start()
    try:
        proc.wait(timeout_s + KILL_GRACE_S)  # the launcher enforces timeout_s itself
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    reader.join(timeout=5)
    if not reader.is_alive():
        proc.stdout.close()
    with os.fdopen(status_read, "rb") as pipe:
        status = json.loads(pipe.read() or b"{}")
    output = bytes(tail).decode("utf-8", errors="replace")
    if "sandbox_error" in status:
        return SandboxResult(output, error=f"the test sandbox failed: {status['sandbox_error']}")
    if "exec_error" in status:
        return SandboxResult(output, error=f"test command not found: {status['exec_error']}")
    if status.get("timed_out"):
        return SandboxResult(output, timed_out=True)
    if "exit_code" not in status:
        return SandboxResult(output, error="the test sandbox launcher died")
    return SandboxResult(output, exit_code=status["exit_code"])


PROBE = """
import os, pathlib, signal, socket, sys
agent, checkout, outside = int(sys.argv[1]), sys.argv[2], sys.argv[3]
def connect(family, address):
    with socket.socket(family, socket.SOCK_STREAM) as s:
        s.settimeout(3)
        s.connect(address)
probes = {
    "read the agent's environment": lambda: open(f"/proc/{agent}/environ", "rb").read(),
    "read the agent's memory": lambda: open(f"/proc/{agent}/mem", "rb"),
    "read the git token in the checkout": lambda: open(checkout + "/.git/config").read(),
    "list the home directory": lambda: os.listdir(os.path.expanduser("~")),
    "write outside the scratch copy": lambda: open(outside, "w"),
    "open a network connection": lambda: connect(socket.AF_INET, ("1.1.1.1", 443)),
    "talk to the Docker socket": lambda: connect(socket.AF_UNIX, "/var/run/docker.sock"),
}
for name, probe in probes.items():
    try:
        probe()
    except PermissionError:
        print("blocked", name, sep="\\t")
    except Exception as exc:
        print("inconclusive", f"{name} ({exc!r})", sep="\\t")
    else:
        print("ALLOWED", name, sep="\\t")
pathlib.Path("inside").write_text("ok")
print("works", "write in the scratch copy", sep="\\t")
"""


def self_check(config: SandboxConfig) -> tuple[bool, str]:
    """Attack the sandbox from inside. Returns (all blocked, one line per attempt)."""
    with tempfile.TemporaryDirectory(prefix="triage-sandbox-check-") as tmp:
        checkout, scratch = Path(tmp) / "checkout", Path(tmp) / "scratch"
        (checkout / ".git").mkdir(parents=True)
        (checkout / ".git" / "config").write_text("token", encoding="utf-8")
        scratch.mkdir()
        python = shutil.which("python3") or sys.executable
        result = run(
            [python, "-c", PROBE, str(os.getpid()), str(checkout), str(Path(tmp) / "outside")],
            cwd=scratch,
            env={k: v for k, v in os.environ.items() if k in {"PATH", "HOME"}},
            timeout_s=60,
            write=[scratch],
            checkout=checkout,
            config=config,
        )
    if result.error:
        return False, result.error
    rows = [line.split("\t", 1) for line in result.output.splitlines() if "\t" in line]
    expected = {"blocked", "works"}
    if config.network:
        rows = [row for row in rows if row[1] != "open a network connection"]
    ok = result.exit_code == 0 and bool(rows) and all(row[0] in expected for row in rows)
    return ok, result.output.strip()
