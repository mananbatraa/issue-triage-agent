import pytest

from triage_agent.config import FixPolicy, Policy
from triage_agent.guardrails import (
    PathError,
    added_lines,
    can_read,
    check_diff,
    check_fix_paths,
    diffstat,
    filter_labels,
    find_secrets,
    glob_match,
    is_denied,
    normalize_path,
)


@pytest.mark.parametrize(
    ("path", "pattern", "expected"),
    [
        ("src/a.py", "src/**", True),
        ("src/pkg/a.py", "src/**", True),
        ("srcx/a.py", "src/**", False),
        ("a/.env", "**/.env", True),
        (".env", "**/.env", True),
        ("x/y/z.pem", "**/*.pem", True),
        ("src/a.py", "src/*.py", True),
        ("src/p/a.py", "src/*.py", False),
        ("tests/test_a.py", "tests/test_?.py", True),
    ],
)
def test_glob_match(path: str, pattern: str, expected: bool) -> None:
    assert glob_match(path, pattern) is expected


@pytest.mark.parametrize(
    ("raw", "clean"),
    [("src/a.py", "src/a.py"), ("./src//a.py", "src/a.py"), ("src\\a.py", "src/a.py")],
)
def test_normalize_path(raw: str, clean: str) -> None:
    assert normalize_path(raw) == clean


@pytest.mark.parametrize("raw", ["", "/etc/passwd", "../x", "src/../../x", "C:/x", "."])
def test_normalize_path_rejects(raw: str) -> None:
    with pytest.raises(PathError):
        normalize_path(raw)


@pytest.mark.parametrize(
    "path",
    [
        ".github/workflows/ci.yml",
        ".git/config",
        ".env",
        "app/.env.local",
        "certs/server.pem",
        "deploy/secrets/token.txt",
        "home/.npmrc",
        "keys/id_rsa.pub",
    ],
)
def test_always_denied(path: str) -> None:
    assert is_denied(path)


def test_can_read_respects_policy_denies() -> None:
    policy = Policy(fix=FixPolicy(denied_paths=["internal/**"]))
    assert can_read("src/a.py", policy)
    assert not can_read("internal/x.py", policy)
    assert not can_read("../x", policy)


@pytest.mark.parametrize(
    "text",
    [
        "key = AKIAABCDEFGHIJKLMNOP",
        "ghp_" + "a" * 36,
        "github_pat_" + "A" * 70,
        "sk-ant-api03-" + "x" * 30,
        "xoxb-1234567890-abcdef",
        "-----BEGIN RSA PRIVATE KEY-----",
        'password = "hunter2hunter2"',
        "AIza" + "B" * 35,
    ],
)
def test_find_secrets(text: str) -> None:
    assert find_secrets(text)


@pytest.mark.parametrize(
    "text", ["password = os.environ['PW']", "token = get_token()", "the key is in the vault"]
)
def test_find_secrets_clean(text: str) -> None:
    assert find_secrets(text) == []


DIFF = """--- a/src/x.py
+++ b/src/x.py
@@ -1,2 +1,2 @@
-a = 1
+a = 2
 b = 3
--- a/src/y.py
+++ b/src/y.py
@@ -1 +1,2 @@
 c = 1
+d = 2
"""


def test_diffstat_and_added_lines() -> None:
    stat = diffstat(DIFF)
    assert (stat.files, stat.added, stat.removed, stat.changed) == (2, 2, 1, 3)
    assert added_lines(DIFF) == "a = 2\nd = 2"


def test_check_fix_paths(fix_policy: FixPolicy) -> None:
    assert check_fix_paths(["src/a.py", "tests/test_a.py"], fix_policy) == []
    problems = check_fix_paths(["docs/a.md", ".github/workflows/ci.yml", "../x"], fix_policy)
    assert any("outside allowed_paths" in p for p in problems)
    assert any("protected path" in p for p in problems)
    assert any("escapes" in p for p in problems)


def test_check_fix_paths_file_limit(fix_policy: FixPolicy) -> None:
    problems = check_fix_paths(["src/a.py", "src/b.py", "src/c.py", "src/a.py"], fix_policy)
    assert problems == ["fix touches 3 files; the limit is 2"]


def test_check_diff(fix_policy: FixPolicy) -> None:
    assert check_diff(DIFF, fix_policy) == []
    assert check_diff("", fix_policy) == ["the fix changes nothing"]
    big = "+++ b/src/x.py\n" + "+x\n" * 11
    assert any("limit is 10" in p for p in check_diff(big, fix_policy))
    leaky = "+++ b/src/x.py\n+TOKEN = 'ghp_" + "a" * 36 + "'\n"
    assert any("secret" in p for p in check_diff(leaky, fix_policy))


def test_filter_labels_case_insensitive_and_deduped() -> None:
    allowed, rejected = filter_labels(["BUG", "bug", "wontfix", "priority: p2"], Policy())
    assert allowed == ["bug", "priority: p2"]
    assert rejected == ["wontfix"]
