"""Launcher for sandboxed test runs: ``python -I sandbox_exec.py <json spec>``.

Runs as its own process because the agent is multi-threaded, where code between ``fork`` and
``exec`` is not safe. Standard library only, so it never needs the agent's packages.

The launcher forks the command, confines it (no_new_privs, dropped capabilities, Landlock,
seccomp), enforces the timeout, and kills every descendant before it exits. The outcome goes to
the status pipe as JSON; the command's output goes straight to the inherited stdout.
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import os
import platform
import resource
import signal
import stat
import struct
import sys
import time
from pathlib import Path
from typing import Any, NoReturn

MIN_LANDLOCK_ABI = 3
"""Linux 6.2. Older versions cannot stop a file from being truncated."""

SYS_LANDLOCK_CREATE_RULESET = 444
SYS_LANDLOCK_ADD_RULE = 445
SYS_LANDLOCK_RESTRICT_SELF = 446

PR_SET_PDEATHSIG = 1
PR_SET_SECCOMP = 22
PR_CAPBSET_DROP = 24
PR_SET_CHILD_SUBREAPER = 36
PR_SET_NO_NEW_PRIVS = 38
SECCOMP_MODE_FILTER = 2

FS_EXECUTE = 1 << 0
FS_WRITE_FILE = 1 << 1
FS_READ_FILE = 1 << 2
FS_READ_DIR = 1 << 3
FS_MAKE_CHAR = 1 << 6
FS_MAKE_BLOCK = 1 << 11
FS_TRUNCATE = 1 << 14
FS_ALL = (1 << 15) - 1
FS_READ = FS_EXECUTE | FS_READ_FILE | FS_READ_DIR
FS_WRITE = FS_ALL & ~(FS_MAKE_CHAR | FS_MAKE_BLOCK)
FS_FILE_ONLY = FS_EXECUTE | FS_WRITE_FILE | FS_READ_FILE | FS_TRUNCATE
SCOPE_ABSTRACT_UNIX_AND_SIGNALS = 0b11

AF_INET, AF_INET6, AF_NETLINK = 2, 10, 16
EPERM, ENOSYS = 1, 38

# audit arch, socket, connect, (add_key, request_key, keyctl, perf_event_open, bpf, userfaultfd)
ARCHES: dict[str, tuple[int, int, int, tuple[int, ...]]] = {
    "x86_64": (0xC000003E, 41, 42, (248, 249, 250, 298, 321, 323)),
    "aarch64": (0xC00000B7, 198, 203, (217, 218, 219, 241, 280, 282)),
}
IO_URING = (425, 426, 427)
"""io_uring can open sockets without the socket syscall, so it has to go too."""


class SandboxError(RuntimeError):
    pass


def _libc() -> Any:
    return ctypes.CDLL(None, use_errno=True)


def _check(result: int, what: str) -> int:
    if result < 0:
        raise SandboxError(f"{what}: {os.strerror(ctypes.get_errno())}")
    return result


def _prctl(option: int, arg: int) -> int:
    zero = ctypes.c_ulong(0)
    return int(_libc().prctl(option, ctypes.c_ulong(arg), zero, zero, zero))


def landlock_abi() -> int:
    """The kernel's Landlock version, 0 when it is missing or disabled."""
    if sys.platform != "linux":
        return 0
    flag_version = 1
    abi = _libc().syscall(SYS_LANDLOCK_CREATE_RULESET, None, ctypes.c_size_t(0), flag_version)
    return max(0, int(abi))


def unsupported_reason() -> str | None:
    """Why this machine cannot sandbox test runs, or None when it can."""
    if sys.platform != "linux":
        return f"it needs Linux, this is {sys.platform}"
    if platform.machine() not in ARCHES:
        return f"no seccomp filter for {platform.machine()}"
    abi = landlock_abi()
    if abi < MIN_LANDLOCK_ABI:
        return (
            f"it needs Landlock ABI {MIN_LANDLOCK_ABI} (Linux 6.2+, enabled at boot), "
            f"this kernel has {abi or 'none'}"
        )
    return None


def _add_rule(ruleset: int, path: str, access: int) -> None:
    try:
        fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
    except OSError:
        return  # a path that isn't there needs no access
    try:
        if not stat.S_ISDIR(os.fstat(fd).st_mode):
            access &= FS_FILE_ONLY
        # struct landlock_path_beneath_attr is packed: u64 access, s32 fd.
        attr = ctypes.create_string_buffer(struct.pack("=Qi", access, fd), 12)
        rule_path_beneath = 1
        _check(
            _libc().syscall(SYS_LANDLOCK_ADD_RULE, ruleset, rule_path_beneath, attr, 0),
            f"landlock rule for {path}",
        )
    finally:
        os.close(fd)


def restrict_files(read: list[str], write: list[str], devices: list[str]) -> None:
    """Landlock allowlist. Also blocks ptrace-style access to processes outside the sandbox,
    which is what closes ``/proc/<agent pid>/environ`` and ``mem``."""
    abi = landlock_abi()
    scoped = SCOPE_ABSTRACT_UNIX_AND_SIGNALS if abi >= 6 else 0
    raw = struct.pack("=QQQ", FS_ALL, 0, scoped)[: 24 if abi >= 6 else 8]
    attr = ctypes.create_string_buffer(raw, len(raw))
    ruleset = _check(
        _libc().syscall(SYS_LANDLOCK_CREATE_RULESET, attr, ctypes.c_size_t(len(raw)), 0),
        "landlock_create_ruleset",
    )
    try:
        for path in read:
            _add_rule(ruleset, path, FS_READ)
        for path in write:
            _add_rule(ruleset, path, FS_WRITE)
        for path in devices:
            _add_rule(ruleset, path, FS_READ_FILE | FS_WRITE_FILE)
        _check(_libc().syscall(SYS_LANDLOCK_RESTRICT_SELF, ruleset, 0), "landlock_restrict_self")
    finally:
        os.close(ruleset)


def seccomp_program(machine: str, network: bool) -> list[tuple[int, int, int, int]]:
    """BPF instructions ``(code, jump_true, jump_false, k)`` for the syscall filter.

    ``socketpair`` stays allowed (asyncio and multiprocessing need it). Unix sockets stay blocked
    even with ``network``: the Docker socket is one, and it is root on the host.
    """
    arch, sys_socket, sys_connect, blocked = ARCHES[machine]
    load, jeq, jge, ret = 0x20, 0x15, 0x35, 0x06
    allow, kill, errno = 0x7FFF0000, 0x80000000, 0x00050000
    offset_nr, offset_arch, offset_arg0 = 0, 4, 16

    program = [
        (load, 0, 0, offset_arch),
        (jeq, 1, 0, arch),
        (ret, 0, 0, kill),  # another ABI (such as int 0x80) has other syscall numbers
        (load, 0, 0, offset_nr),
    ]
    if machine == "x86_64":
        program += [(jge, 0, 1, 0x40000000), (ret, 0, 0, errno | ENOSYS)]  # x32 numbers
    for number in blocked:
        program += [(jeq, 0, 1, number), (ret, 0, 0, errno | EPERM)]
    for number in IO_URING:
        program += [(jeq, 0, 1, number), (ret, 0, 0, errno | ENOSYS)]
    if network:
        families = (AF_INET, AF_INET6, AF_NETLINK)
        program += [(jeq, 0, 2 * len(families) + 2, sys_socket), (load, 0, 0, offset_arg0)]
        for family in families:
            program += [(jeq, 0, 1, family), (ret, 0, 0, allow)]
        program.append((ret, 0, 0, errno | EPERM))
    else:
        for number in (sys_socket, sys_connect):
            program += [(jeq, 0, 1, number), (ret, 0, 0, errno | EPERM)]
    program.append((ret, 0, 0, allow))
    return program


def restrict_syscalls(network: bool) -> None:
    program = seccomp_program(platform.machine(), network)
    code = b"".join(struct.pack("=HBBI", *instruction) for instruction in program)
    buffer = ctypes.create_string_buffer(code, len(code))
    # struct sock_fprog: u16 length, padding, pointer.
    fprog = struct.pack("HP", len(program), ctypes.addressof(buffer))
    holder = ctypes.create_string_buffer(fprog, len(fprog))
    zero = ctypes.c_ulong(0)
    result = _libc().prctl(PR_SET_SECCOMP, ctypes.c_ulong(SECCOMP_MODE_FILTER), holder, zero, zero)
    _check(result, "seccomp")


def confine(spec: dict[str, Any]) -> None:
    """Apply every restriction to the calling process. They survive exec and can't be undone."""
    reason = unsupported_reason()
    if reason:
        raise SandboxError(reason)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    # Takes effect at exec; only root holds any capability to drop.
    for capability in range(64):
        if _prctl(PR_CAPBSET_DROP, capability) < 0:
            break
    # Without this, sudo (passwordless on GitHub's runners) would walk out of the sandbox.
    _check(_prctl(PR_SET_NO_NEW_PRIVS, 1), "no_new_privs")
    restrict_files(spec["read"], spec["write"], spec["devices"])
    restrict_syscalls(spec["network"])


def _run_child(spec: dict[str, Any], error_fd: int) -> NoReturn:
    try:
        os.setsid()
        for number in (signal.SIGTERM, signal.SIGPIPE):
            signal.signal(number, signal.SIG_DFL)
        try:
            confine(spec)
        except Exception as exc:
            raise SandboxError(str(exc)) from exc
        os.execvp(spec["command"][0], spec["command"])  # noqa: S606 - no shell is the point
    except SandboxError as exc:
        os.write(error_fd, json.dumps({"sandbox_error": str(exc)}).encode())
    except OSError as exc:
        os.write(error_fd, json.dumps({"exec_error": str(exc)}).encode())
    finally:
        os._exit(127)


def _descendants(root: int) -> list[int]:
    children: dict[int, list[int]] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        with contextlib.suppress(OSError, IndexError, ValueError):
            # "pid (comm) state ppid ...": comm may itself contain spaces and parentheses.
            parent = int((entry / "stat").read_text(errors="replace").rpartition(")")[2].split()[1])
            children.setdefault(parent, []).append(int(entry.name))
    found: list[int] = []
    queue = [root]
    while queue:
        below = children.get(queue.pop(), [])
        found += below
        queue += below
    return found


def kill_descendants(deadline_s: float = 10.0) -> None:
    """Kill everything below this process. As a subreaper it also inherits daemonized ones."""
    deadline = time.monotonic() + deadline_s
    while time.monotonic() < deadline:
        for pid in _descendants(os.getpid()):
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(pid, signal.SIGKILL)
        try:
            while os.waitpid(-1, os.WNOHANG)[0]:
                pass
        except ChildProcessError:
            return
        time.sleep(0.005)


def supervise(spec: dict[str, Any]) -> dict[str, Any]:
    _check(_prctl(PR_SET_CHILD_SUBREAPER, 1), "subreaper")
    read_fd, write_fd = os.pipe()
    child = os.fork()
    if child == 0:
        os.close(read_fd)
        _run_child(spec, write_fd)
    os.close(write_fd)
    deadline = time.monotonic() + spec["timeout_s"]
    try:
        with os.fdopen(read_fd, "rb") as pipe:
            failure = pipe.read()  # closed by exec, so this ends when the command starts
        while True:
            pid, status = os.waitpid(-1, os.WNOHANG)
            if pid == child:
                break
            if pid == 0:
                if time.monotonic() >= deadline:
                    return {"timed_out": True}
                time.sleep(0.01)
    finally:
        kill_descendants()
    if failure:
        parsed: dict[str, Any] = json.loads(failure)
        return parsed
    return {"exit_code": os.waitstatus_to_exitcode(status)}


def main() -> int:
    spec = json.loads(sys.argv[1])
    status_fd: int = spec["status_fd"]
    os.set_inheritable(status_fd, False)

    def terminate(*_: object) -> NoReturn:
        raise SystemExit(1)  # unwinds through supervise's cleanup

    signal.signal(signal.SIGTERM, terminate)
    _prctl(PR_SET_PDEATHSIG, signal.SIGTERM)  # don't outlive the agent
    try:
        outcome = supervise(spec)
    except SandboxError as exc:
        outcome = {"sandbox_error": str(exc)}
    os.write(status_fd, json.dumps(outcome).encode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
