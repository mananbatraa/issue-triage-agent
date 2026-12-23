"""The test sandbox, attacked from inside. These need Linux with Landlock, as CI has."""

from __future__ import annotations

import os
import platform
import re
import signal
import socket
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from conftest import ROOT

from triage_agent import sandbox, sandbox_exec
from triage_agent.cli import main
from triage_agent.config import ConfigError, FixPolicy, Policy, Settings
from triage_agent.models import FileEdit
from triage_agent.sandbox import SandboxConfig, SandboxResult
from triage_agent.workspace import Patch, Workspace

NETWORK = SandboxConfig(network=True)
Attack = Callable[..., SandboxResult]


@pytest.fixture
def home(tmp_path: Path) -> Path:
    path = tmp_path / "home"
    (path / ".config" / "gh").mkdir(parents=True)
    (path / ".config" / "gh" / "hosts.yml").write_text("oauth_token: gho_x")
    (path / "go").mkdir()
    (path / "go" / "module.go").write_text("package x")
    return path


@pytest.fixture
def scratch(tmp_path: Path) -> Path:
    path = tmp_path / "scratch"
    path.mkdir()
    return path


@pytest.fixture
def attack(tmp_path: Path, home: Path, scratch: Path) -> Attack:
    def _attack(
        code: str, *args: object, config: SandboxConfig | None = None, timeout_s: float = 30
    ) -> SandboxResult:
        return sandbox.run(
            [sys.executable, "-c", code, *map(str, args)],
            cwd=scratch,
            env={"PATH": os.environ["PATH"], "HOME": str(home), "TMPDIR": str(scratch)},
            timeout_s=timeout_s,
            write=[scratch],
            checkout=tmp_path / "checkout",
            config=config or SandboxConfig(),
        )

    return _attack


def denied(result: SandboxResult) -> bool:
    return result.exit_code == 1 and "PermissionError" in result.output


@pytest.mark.parametrize("name", ["environ", "mem", "maps"])
def test_agent_process_is_unreadable(attack: Attack, name: str) -> None:
    code = "import sys; open(sys.argv[1], 'rb').read(1)"
    path = f"/proc/{os.getpid()}/{name}"
    assert denied(attack(code, path))


def test_files_outside_the_allowlist_are_unreadable(
    attack: Attack, tmp_path: Path, home: Path
) -> None:
    git_config = tmp_path / "checkout" / ".git" / "config"
    git_config.parent.mkdir(parents=True)
    git_config.write_text("token")
    code = "import sys; print(open(sys.argv[1]).read())"
    for path in (git_config, home / ".config" / "gh" / "hosts.yml"):
        assert denied(attack(code, path)), path
    assert attack(code, home / "go" / "module.go").exit_code == 0
    extra = SandboxConfig(extra_read=(str(git_config.parent),))
    assert "token" in attack(code, git_config, config=extra).output


def test_a_symlink_in_the_scratch_copy_does_not_help(attack: Attack, home: Path) -> None:
    code = "import os, sys; os.symlink(sys.argv[1], 'link'); open('link').read()"
    assert denied(attack(code, home / ".config" / "gh" / "hosts.yml"))


def test_writes_stay_in_the_scratch_copy(attack: Attack, scratch: Path, tmp_path: Path) -> None:
    victim = tmp_path / "victim"
    victim.write_text("keep")
    for code in (
        "import sys; open(sys.argv[1], 'w')",
        "import sys, os; os.truncate(sys.argv[1], 0)",
        "import sys, os; os.unlink(sys.argv[1])",
        "import sys, os; os.rename(sys.argv[1], 'stolen')",
    ):
        assert denied(attack(code, victim)), code
    assert victim.read_text() == "keep"
    ok = attack(
        "import os; os.makedirs('a/b'); open('a/f', 'w').write('x'); os.rename('a/f', 'a/b/f')"
    )
    assert ok.exit_code == 0, ok.output
    assert (scratch / "a" / "b" / "f").read_text() == "x"


CONNECT = "import socket, sys; socket.create_connection(('127.0.0.1', int(sys.argv[1])), 5)"


def test_network_is_off_unless_the_operator_allows_it(attack: Attack) -> None:
    with socket.create_server(("127.0.0.1", 0)) as server:
        port = server.getsockname()[1]
        assert denied(attack(CONNECT, port))
        allowed = attack(CONNECT, port, config=NETWORK)
        assert allowed.exit_code == 0, allowed.output


@pytest.mark.parametrize("config", [SandboxConfig(), NETWORK], ids=["offline", "network"])
def test_unix_sockets_are_always_blocked(
    attack: Attack, scratch: Path, config: SandboxConfig
) -> None:
    with socket.socket(socket.AF_UNIX) as server:
        # Bound inside the readable scratch copy: only the syscall filter can stop this one.
        server.bind(str(scratch / "docker.sock"))
        server.listen()
        code = "import socket; socket.socket(socket.AF_UNIX).connect('docker.sock')"
        assert denied(attack(code, config=config))


def test_privileges_are_dropped(attack: Attack) -> None:
    result = attack("print(open('/proc/self/status').read())")
    status = dict(re.findall(r"^(\w+):\s*(\S+)", result.output, re.MULTILINE))
    assert status["NoNewPrivs"] == "1", "sudo would leave the sandbox"
    assert status["Seccomp"] == "2"
    assert int(status["CapEff"], 16) == int(status["CapPrm"], 16) == 0


@pytest.mark.skipif(sandbox_exec.landlock_abi() < 6, reason="signal scoping needs Linux 6.12")
def test_the_agent_cannot_be_signalled(attack: Attack) -> None:
    assert denied(attack("import os, sys; os.kill(int(sys.argv[1]), 0)", os.getpid()))


def test_ordinary_test_tooling_still_works(attack: Attack) -> None:
    code = """
import asyncio, multiprocessing, subprocess, sys, tempfile
asyncio.run(asyncio.sleep(0))
with multiprocessing.get_context("fork").Pool(2) as pool:
    assert pool.map(abs, [-1, -2]) == [1, 2]
with tempfile.NamedTemporaryFile("w") as f:
    f.write("x")
subprocess.run([sys.executable, "-c", "print('child ran')"], check=True)
open("/dev/null", "w").write("x")
"""
    result = attack(code)
    assert result.exit_code == 0 and "child ran" in result.output, result.output


def _alive(pid: int) -> bool:
    try:
        # A zombie waiting for init is dead for our purposes.
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] != "Z"
    except FileNotFoundError:
        return False


DAEMON = """
import os, sys, time
if os.fork() == 0:
    os.setsid()
    if os.fork():
        os._exit(0)
    open("pid.tmp", "w").write(str(os.getpid()))
    os.rename("pid.tmp", "pid")
    time.sleep(600)
while not os.path.exists("pid"):
    time.sleep(0.01)
time.sleep(float(sys.argv[1]))
"""


@pytest.mark.parametrize(("linger", "timed_out"), [(0, False), (600, True)])
def test_no_process_outlives_the_run(
    attack: Attack, scratch: Path, linger: int, timed_out: bool
) -> None:
    started = time.monotonic()
    result = attack(DAEMON, linger, timeout_s=3)
    assert result.timed_out is timed_out
    assert time.monotonic() - started < 15, "a daemon holding stdout open must not stall the agent"
    assert not _alive(int((scratch / "pid").read_text()))


def test_output_keeps_only_the_tail(attack: Attack) -> None:
    result = attack("import sys; sys.stdout.write('x' * 3_000_000 + 'END')")
    assert len(result.output) == sandbox.MAX_OUTPUT_BYTES and result.output.endswith("END")


def test_exit_code_and_signals_are_reported(attack: Attack) -> None:
    assert attack("raise SystemExit(3)").exit_code == 3
    crash = attack("import os, signal; os.kill(os.getpid(), signal.SIGSEGV)")
    assert crash.exit_code == -signal.SIGSEGV


def test_fails_closed_without_landlock(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sandbox_exec, "landlock_abi", lambda: 0)
    marker = repo.parent / "ran"
    policy = Policy(fix=FixPolicy(enabled=True, test_command=["touch", str(marker)]))
    run = Workspace(repo, policy).run_tests(Patch({}, ""), 30)
    assert not run.passed and run.exit_code is None
    assert "sandbox is unavailable" in run.output and "Landlock" in run.output
    assert not marker.exists()
    off = Workspace(repo, policy, SandboxConfig(enabled=False)).run_tests(Patch({}, ""), 30)
    assert off.passed and marker.exists()


def test_a_failure_to_confine_is_not_a_test_result(
    attack: Attack, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A rule the launcher can't apply: the command must not run half confined.
    monkeypatch.setattr(sandbox, "read_roots", lambda *_: ["/usr", None])
    result = attack("print('ran')")
    assert result.error and "sandbox failed" in result.error and result.output == ""


def test_patched_code_wins_over_an_editable_install(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # `pip install -e .` puts the original checkout's src on sys.path.
    monkeypatch.setenv("PYTHONPATH", str(repo / "src"))
    code = "from textkit.stats import mean; assert mean([1, 3]) == 0"
    policy = Policy(fix=FixPolicy(enabled=True, test_command=[sys.executable, "-c", code]))
    for config in (SandboxConfig(), SandboxConfig(enabled=False)):
        workspace = Workspace(repo, policy, config)
        edit = FileEdit(
            path="src/textkit/stats.py", old="return sum(values) / len(values)", new="return 0"
        )
        run = workspace.run_tests(workspace.apply_edits([edit]), 30)
        assert run.passed, run.output


def test_read_roots_never_cover_home_or_checkout(tmp_path: Path, home: Path) -> None:
    checkout = home / "work" / "repo"
    (checkout / "bin").mkdir(parents=True)
    path = os.pathsep.join([str(home), str(checkout), str(checkout / "bin"), "/", "", "relative"])
    roots = [
        Path(r) for r in sandbox.read_roots({"HOME": str(home), "PATH": path}, checkout, ["/extra"])
    ]
    assert checkout / "bin" in roots and home / "go" in roots and Path("/extra") in roots
    assert Path("/etc") not in roots
    for secret in (home / ".netrc", checkout / ".git" / "config"):
        assert not [r for r in roots if secret.is_relative_to(r)]


def _evaluate(program: list[tuple[int, int, int, int]], arch: int, number: int, arg0: int) -> int:
    """Interpret the BPF subset seccomp_program emits."""
    data = {0: number, 4: arch, 16: arg0}
    accumulator = index = 0
    while True:
        code, if_true, if_false, k = program[index]
        index += 1
        if code == 0x20:
            accumulator = data[k]
        elif code == 0x06:
            return k
        else:
            hit = accumulator == k if code == 0x15 else accumulator >= k
            index += if_true if hit else if_false


@pytest.mark.parametrize("machine", sorted(sandbox_exec.ARCHES))
def test_syscall_filter(machine: str) -> None:
    allow, kill, eperm, enosys = 0x7FFF0000, 0x80000000, 0x50001, 0x50026
    arch, sys_socket, sys_connect, blocked = sandbox_exec.ARCHES[machine]
    offline = sandbox_exec.seccomp_program(machine, network=False)
    online = sandbox_exec.seccomp_program(machine, network=True)
    for program in (offline, online):
        assert _evaluate(program, 0x40000003, 0, 0) == kill
        assert _evaluate(program, arch, 1, 0) == allow
        assert _evaluate(program, arch, sys_socket, socket.AF_UNIX) == eperm
        assert {_evaluate(program, arch, n, 0) for n in blocked} == {eperm}
        assert {_evaluate(program, arch, n, 0) for n in sandbox_exec.IO_URING} == {enosys}
        assert max(max(i[1], i[2]) for i in program) < 256
    if machine == "x86_64":
        assert _evaluate(online, arch, 0x40000000 + sys_socket, 0) == enosys
    for family in (socket.AF_INET, socket.AF_INET6):
        assert _evaluate(offline, arch, sys_socket, family) == eperm
        assert _evaluate(online, arch, sys_socket, family) == allow
    assert _evaluate(offline, arch, sys_connect, 0) == eperm
    assert _evaluate(online, arch, sys_connect, 0) == allow


def test_unsupported_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    assert sandbox_exec.unsupported_reason() is None
    monkeypatch.setattr(platform, "machine", lambda: "riscv64")
    assert "riscv64" in (sandbox_exec.unsupported_reason() or "")


def test_settings() -> None:
    assert Settings.from_env({}).sandbox == SandboxConfig()
    env = {
        "TRIAGE_SANDBOX": "off",
        "TRIAGE_SANDBOX_NETWORK": "true",
        "TRIAGE_SANDBOX_READ": "/srv/sdk:~/models",
    }
    assert Settings.from_env(env).sandbox == SandboxConfig(False, True, ("/srv/sdk", "~/models"))
    for bad in ({"TRIAGE_SANDBOX": "auto"}, {"TRIAGE_SANDBOX_READ": "relative"}):
        with pytest.raises(ConfigError):
            Settings.from_env(bad)


def test_repository_policy_cannot_touch_the_sandbox() -> None:
    with pytest.raises(ConfigError):
        Policy.from_mapping({"fix": {"sandbox": "off"}})


def test_sandbox_check_command(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert main(["sandbox-check"]) == 0
    out = capsys.readouterr().out
    assert out.count("blocked\t") == 7 and "sandbox ok" in out
    # The probes must be able to fail: let the "attacker" read everything.
    monkeypatch.setenv("TRIAGE_SANDBOX_READ", "/")
    assert main(["sandbox-check"]) == 1
    assert "ALLOWED\tread the git token" in capsys.readouterr().out


def test_action_leaves_the_repositorys_python_first_on_path() -> None:
    # `uv run` prepends the agent's own environment, which has neither pytest nor the
    # repository's dependencies, so `python -m pytest` could never pass.
    text = (ROOT / "action.yml").read_text()
    assert "uv run" not in text and '.venv/bin/triage-agent"' in text
