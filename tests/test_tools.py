import json
from typing import Any

import pytest
from conftest import SLUG_NEW, SLUG_OLD, make_issue

from triage_agent.config import Policy
from triage_agent.llm import ToolCall
from triage_agent.models import Issue
from triage_agent.tools import ToolBox, render_issue, tool_definitions
from triage_agent.workspace import Patch, TestRun, Workspace

HISTORY = [
    Issue(number=2, title="truncate() output is longer than width", body="suffix", state="open"),
    Issue(number=3, title="Add mode()", body="stats", labels=("enhancement",)),
]
ISSUE = make_issue(7, "truncate is too long", "truncate output exceeds width")

SLUG_FIX = [{"path": "src/textkit/slug.py", "old": SLUG_OLD, "new": SLUG_NEW}]


def decision(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "kind": "bug",
        "labels": ["bug"],
        "priority": "p2",
        "duplicate_of": None,
        "duplicate_confidence": 0.0,
        "clarifying_questions": [],
        "fix": None,
        "summary": "A bug.",
    }
    return {**base, **overrides}


@pytest.fixture
def box(workspace: Workspace, policy: Policy) -> ToolBox:
    return ToolBox(ISSUE, [*HISTORY, ISSUE], workspace, policy, test_timeout_s=60)


def call(box: ToolBox, name: str, **args: Any):  # type: ignore[no-untyped-def]
    return box.execute(ToolCall(id="t1", name=name, input=args))


def test_definitions_are_strict_and_closed(policy: Policy) -> None:
    tools = tool_definitions(policy)
    names = [t["name"] for t in tools]
    assert names == [
        "search_issues",
        "get_issue",
        "list_files",
        "read_file",
        "search_code",
        "try_fix",
        "submit_triage",
    ]
    for tool in tools:
        schema = tool["input_schema"]
        assert tool["strict"] is True
        assert schema["additionalProperties"] is False
        assert sorted(schema["required"]) == sorted(schema["properties"])


def test_try_fix_hidden_when_fixes_disabled() -> None:
    names = [t["name"] for t in tool_definitions(Policy())]
    assert "try_fix" not in names and names[-1] == "submit_triage"


def test_render_issue_marks_untrusted() -> None:
    text = render_issue(make_issue(5, "T", "B", labels=("bug",)))
    assert text.startswith('<untrusted_issue number="5"') and "<title>T</title>" in text


def test_search_and_get_issue(box: ToolBox) -> None:
    rows = json.loads(call(box, "search_issues", query="truncate width", limit=50).content)
    assert rows[0]["number"] == 2 and len(rows) <= 10
    assert all(r["number"] != ISSUE.number for r in rows)
    assert "<title>Add mode()</title>" in call(box, "get_issue", number=3).content
    missing = call(box, "get_issue", number=99)
    assert missing.is_error
    assert call(box, "search_issues", query="zzzz", limit=3).content == "no similar issues found"


def test_file_tools(box: ToolBox) -> None:
    assert "src/textkit/slug.py" in call(box, "list_files", prefix="src/").content
    assert (
        "def slugify"
        in call(
            box, "read_file", path="src/textkit/slug.py", start_line=None, end_line=None
        ).content
    )
    assert call(
        box, "read_file", path=".github/triage-agent.yml", start_line=None, end_line=None
    ).is_error
    assert "slug.py" in call(box, "search_code", pattern="def slugify").content
    assert call(box, "search_code", pattern="nomatchxyz").content == "no matches"
    assert call(box, "list_files", prefix="nothing/").content == "no files"


def test_unknown_tool(box: ToolBox) -> None:
    assert call(box, "rm_rf").is_error


def test_try_fix_runs_tests_and_caches(box: ToolBox) -> None:
    runs: list[Patch] = []

    def fake_runner(patch: Patch) -> TestRun:
        runs.append(patch)
        return TestRun(True, 0, "7 passed")

    box.run_tests = fake_runner
    first = call(box, "try_fix", edits=SLUG_FIX)
    assert not first.is_error and "fix is acceptable" in first.content
    call(box, "try_fix", edits=SLUG_FIX)
    assert len(runs) == 1  # identical diff is not re-tested


def test_try_fix_real_tests(box: ToolBox) -> None:
    result = call(box, "try_fix", edits=SLUG_FIX)
    assert "tests passed" in result.content


def test_try_fix_rejections(box: ToolBox) -> None:
    outside = call(box, "try_fix", edits=[{"path": "README.md", "old": "Tiny", "new": "Small"}])
    assert outside.is_error and "outside allowed_paths" in outside.content
    workflow = call(
        box, "try_fix", edits=[{"path": ".github/workflows/x.yml", "old": "", "new": "x"}]
    )
    assert workflow.is_error and "protected" in workflow.content
    nomatch = call(
        box, "try_fix", edits=[{"path": "src/textkit/slug.py", "old": "zzz", "new": "y"}]
    )
    assert nomatch.is_error and "not found" in nomatch.content
    secret = call(
        box,
        "try_fix",
        edits=[
            {
                "path": "src/textkit/slug.py",
                "old": "import re\n",
                "new": "import re\nKEY = 'AKIAABCDEFGHIJKLMNOP'\n",
            }
        ],
    )
    assert secret.is_error and "secret" in secret.content
    assert call(box, "try_fix", edits=[]).is_error
    assert call(box, "try_fix", edits=[{"path": "x"}]).is_error


def test_try_fix_failing_tests(box: ToolBox) -> None:
    result = call(
        box,
        "try_fix",
        edits=[
            {
                "path": "src/textkit/stats.py",
                "old": "return sum(values) / len(values)",
                "new": "return 0.0",
            }
        ],
    )
    assert result.is_error and "tests failed" in result.content


def test_submit_valid(box: ToolBox) -> None:
    result = call(box, "submit_triage", **decision(labels=["bug", "Bug "]))
    assert result.decision is not None and result.decision.labels == ["bug", "Bug"]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"priority": "p9"}, "invalid decision"),
        ({"duplicate_of": 7}, "cannot duplicate itself"),
        ({"duplicate_of": 404}, "not an existing issue"),
        ({"duplicate_confidence": 3}, "invalid decision"),
        (
            {"fix": {"summary": "s", "edits": [{"path": "README.md", "old": "Tiny", "new": "S"}]}},
            "not acceptable",
        ),
    ],
)
def test_submit_rejections(box: ToolBox, overrides: dict[str, Any], message: str) -> None:
    result = call(box, "submit_triage", **decision(**overrides))
    assert result.is_error and result.decision is None and message in result.content


def test_submit_fix_when_disabled(workspace: Workspace) -> None:
    box = ToolBox(ISSUE, [ISSUE], workspace, Policy())
    result = call(box, "submit_triage", **decision(fix={"summary": "s", "edits": SLUG_FIX}))
    assert result.is_error and "disabled" in result.content
    assert call(box, "try_fix", edits=SLUG_FIX).is_error


def test_submit_with_passing_fix(box: ToolBox) -> None:
    result = call(box, "submit_triage", **decision(fix={"summary": "collapse", "edits": SLUG_FIX}))
    assert result.decision is not None and result.decision.fix is not None
