import sys
from pathlib import Path

import pytest
from conftest import SLUG_NEW, SLUG_OLD

from triage_agent.config import FixPolicy, Policy
from triage_agent.models import FileEdit
from triage_agent.workspace import Patch, Workspace, WorkspaceError


def test_list_files_skips_protected_and_caches(workspace: Workspace, repo: Path) -> None:
    (repo / ".env").write_text("SECRET=1")
    (repo / "src" / "__pycache__").mkdir()
    (repo / "src" / "__pycache__" / "x.pyc").write_text("")
    files = workspace.list_files()
    assert "src/textkit/slug.py" in files
    assert ".env" not in files
    assert ".github/triage-agent.yml" not in files
    assert not any("__pycache__" in f for f in files)
    assert workspace.list_files("tests/") == ["tests/test_textkit.py"]
    assert len(workspace.list_files(limit=2)) == 2


def test_read_file_with_line_numbers(workspace: Workspace) -> None:
    text = workspace.read_file("src/textkit/stats.py", 1, 2)
    assert text.splitlines()[0].startswith("1  def mean")
    assert len(text.splitlines()) == 2


@pytest.mark.parametrize(
    "path", ["../outside.txt", ".env", ".github/triage-agent.yml", "/etc/passwd"]
)
def test_read_refuses_unsafe_paths(workspace: Workspace, repo: Path, path: str) -> None:
    (repo / ".env").write_text("SECRET=1")
    with pytest.raises(WorkspaceError):
        workspace.read_file(path)


def test_read_refuses_symlink_escape(workspace: Workspace, repo: Path, tmp_path: Path) -> None:
    (tmp_path / "secret.txt").write_text("x")
    (repo / "src" / "link.txt").symlink_to(tmp_path / "secret.txt")
    with pytest.raises(WorkspaceError, match="escapes"):
        workspace.read_file("src/link.txt")


def test_read_missing_and_binary(workspace: Workspace, repo: Path) -> None:
    with pytest.raises(WorkspaceError, match="does not exist"):
        workspace.read_file("src/nope.py")
    (repo / "src" / "blob.bin").write_bytes(b"\xff\xfe\x00")
    with pytest.raises(WorkspaceError, match="UTF-8"):
        workspace.read_file("src/blob.bin")


def test_search(workspace: Workspace) -> None:
    hits = workspace.search(r"def (mean|median)")
    assert hits == [
        "src/textkit/stats.py:1: def mean(values: list[float]) -> float:",
        "src/textkit/stats.py:6: def median(values: list[float]) -> float:",
    ]
    with pytest.raises(WorkspaceError, match="invalid regex"):
        workspace.search("(")


def test_apply_edits_builds_diff(workspace: Workspace, repo: Path) -> None:
    patch = workspace.apply_edits(
        [FileEdit(path="src/textkit/slug.py", old=SLUG_OLD, new=SLUG_NEW)]
    )
    assert list(patch.files) == ["src/textkit/slug.py"]
    assert "-    " + SLUG_OLD in patch.diff and "+    " + SLUG_NEW in patch.diff
    assert SLUG_OLD in (repo / "src/textkit/slug.py").read_text()  # checkout untouched


def test_apply_edits_creates_files_and_chains(workspace: Workspace) -> None:
    patch = workspace.apply_edits(
        [
            FileEdit(path="tests/test_new.py", old="", new="def test_x():\n    pass\n"),
            FileEdit(path="tests/test_new.py", old="pass", new="assert True"),
        ]
    )
    assert patch.files["tests/test_new.py"].endswith("assert True\n")
    assert "--- /dev/null" in patch.diff


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (FileEdit(path="src/textkit/stats.py", old="nope", new="x"), "not found"),
        (FileEdit(path="src/textkit/stats.py", old="values", new="x"), "found"),
        (FileEdit(path="src/textkit/missing.py", old="a", new="b"), "does not exist"),
        (FileEdit(path="src/textkit/stats.py", old="", new="x"), "already exists"),
        (FileEdit(path=".github/workflows/ci.yml", old="", new="x"), "protected"),
    ],
)
def test_apply_edits_errors(workspace: Workspace, edit: FileEdit, message: str) -> None:
    with pytest.raises(WorkspaceError, match=message):
        workspace.apply_edits([edit])


def test_noop_edit_produces_no_change(workspace: Workspace) -> None:
    patch = workspace.apply_edits(
        [FileEdit(path="src/textkit/slug.py", old=SLUG_OLD, new=SLUG_OLD)]
    )
    assert patch.files == {} and patch.diff == ""


def test_run_tests_pass_and_fail(workspace: Workspace) -> None:
    ok = workspace.run_tests(Patch({}, ""), timeout_s=60)
    assert ok.passed, ok.output
    broken = workspace.apply_edits(
        [
            FileEdit(
                path="src/textkit/stats.py", old="return sum(values) / len(values)", new="return 0"
            )
        ]
    )
    bad = workspace.run_tests(broken, timeout_s=60)
    assert not bad.passed and "failed" in bad.output
    assert "tests failed" in bad.summary()


def test_run_tests_extra_files(workspace: Workspace) -> None:
    run = workspace.run_tests(
        Patch({}, ""),
        60,
        extra_files={"tests/test_extra.py": "def test_extra():\n    assert False\n"},
    )
    assert not run.passed


def _workspace_with(repo: Path, command: list[str]) -> Workspace:
    return Workspace(repo, Policy(fix=FixPolicy(enabled=True, test_command=command)))


def test_run_tests_scrubs_environment(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret")
    ws = _workspace_with(
        repo,
        [
            sys.executable,
            "-c",
            "import os,sys; print(sorted(os.environ)); "
            "sys.exit('GITHUB_TOKEN' in os.environ or "
            "'ANTHROPIC_API_KEY' in os.environ)",
        ],
    )
    run = ws.run_tests(Patch({}, ""), 60)
    assert run.passed, run.output


def test_run_tests_timeout_and_missing_command(repo: Path) -> None:
    slow = _workspace_with(repo, [sys.executable, "-c", "import time; time.sleep(5)"])
    run = slow.run_tests(Patch({}, ""), timeout_s=1)
    assert run.timed_out and not run.passed and "timed out" in run.summary()
    missing = _workspace_with(repo, ["definitely-not-a-command-xyz"])
    assert "not found" in missing.run_tests(Patch({}, ""), 5).output
