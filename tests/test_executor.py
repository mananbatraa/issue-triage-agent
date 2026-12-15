from typing import Any

import pytest
from conftest import SLUG_NEW, SLUG_OLD, make_issue

from triage_agent.config import FixPolicy, Policy
from triage_agent.executor import MARKER, build_plan, execute, render_report, skip_reason
from triage_agent.fake_github import FakeGitHub
from triage_agent.models import Comment, FileEdit, Issue, ProposedFix, TriageDecision
from triage_agent.tools import FixCheck, ToolBox
from triage_agent.workspace import Patch, Workspace

SLUG_EDIT = FileEdit(path="src/textkit/slug.py", old=SLUG_OLD, new=SLUG_NEW)


def dec(**overrides: Any) -> TriageDecision:
    base: dict[str, Any] = {
        "kind": "bug",
        "labels": ["bug"],
        "priority": "p2",
        "summary": "It is a bug.",
    }
    return TriageDecision.model_validate({**base, **overrides})


def ok_check() -> FixCheck:
    return FixCheck(True, Patch({"src/a.py": "x = 1\n"}, "+++ b/src/a.py\n+x = 1\n"), [])


FIXING = Policy(fix=FixPolicy(enabled=True))


@pytest.mark.parametrize(
    ("issue", "reason"),
    [
        (make_issue(is_pull_request=True), "pull request"),
        (make_issue(author_is_bot=True), "bot"),
        (make_issue(state="closed"), "closed"),
        (make_issue(labels=("triage-agent:skip",)), "skip"),
    ],
)
def test_skip_reason(issue: Issue, reason: str) -> None:
    assert reason in (skip_reason(issue, Policy()) or "")
    assert skip_reason(make_issue(), Policy()) is None


def test_plan_labels_priority_and_allowlist() -> None:
    plan = build_plan(
        make_issue(labels=("bug", "priority: p3")),
        dec(labels=["bug", "Performance", "wontfix"]),
        Policy(),
        None,
    )
    assert plan.labels == ["performance", "priority: p2"]
    assert plan.remove_labels == ["priority: p3"]
    assert any("wontfix" in n for n in plan.notes)
    assert plan.comment is not None and plan.comment.startswith(MARKER)


def test_plan_duplicate_threshold() -> None:
    low = build_plan(make_issue(), dec(duplicate_of=5, duplicate_confidence=0.5), Policy(), None)
    assert "duplicate" not in low.labels and any("below" in n for n in low.notes)
    high = build_plan(
        make_issue(),
        dec(duplicate_of=5, duplicate_confidence=0.9),
        Policy(close_duplicates=True),
        None,
    )
    assert "duplicate" in high.labels and high.close_as_duplicate
    assert "duplicate of #5" in (high.comment or "")


def test_plan_needs_info_added_and_removed() -> None:
    asks = build_plan(
        make_issue(author="alice"), dec(clarifying_questions=["Version?"]), Policy(), None
    )
    assert "needs-info" in asks.labels and "@alice" in (asks.comment or "")
    answered = build_plan(make_issue(labels=("needs-info",)), dec(), Policy(), None)
    assert answered.remove_labels == ["needs-info"]
    quiet = build_plan(
        make_issue(), dec(clarifying_questions=["Version?"]), Policy(ask_questions=False), None
    )
    assert "needs-info" not in quiet.labels and "could you help" not in (quiet.comment or "")


def fixdec(**overrides: Any) -> TriageDecision:
    return dec(fix=ProposedFix(summary="Fix it.", edits=[SLUG_EDIT]), **overrides)


def test_plan_fix_accepted() -> None:
    plan = build_plan(make_issue(7, "Broken"), fixdec(), FIXING, ok_check())
    assert plan.fix_branch == "triage-agent/issue-7"
    assert plan.fix_files == {"src/a.py": "x = 1\n"}
    assert "Fixes #7" in plan.fix_body and plan.fix_title == "Fix #7: Broken"


def test_plan_fix_for_duplicate_closes_both() -> None:
    plan = build_plan(
        make_issue(7), fixdec(duplicate_of=2, duplicate_confidence=0.9), FIXING, ok_check()
    )
    assert plan.fix_branch and "Fixes #7\nFixes #2" in plan.fix_body


@pytest.mark.parametrize(
    ("policy", "decision", "check", "exists", "why"),
    [
        (Policy(), fixdec(), ok_check(), False, "disabled"),
        (FIXING, fixdec(kind="feature"), ok_check(), False, "fix.kinds"),
        (FIXING, fixdec(priority="p0"), ok_check(), False, "too urgent"),
        (FIXING, fixdec(clarifying_questions=["?"]), ok_check(), False, "needs information"),
        (FIXING, fixdec(), FixCheck(False, None, ["tests failed"]), False, "guardrails"),
        (FIXING, fixdec(), None, False, "guardrails"),
        (FIXING, fixdec(), ok_check(), True, "already exists"),
    ],
)
def test_plan_fix_refused(
    policy: Policy, decision: TriageDecision, check: FixCheck | None, exists: bool, why: str
) -> None:
    plan = build_plan(make_issue(7), decision, policy, check, branch_exists=exists)
    assert plan.fix_branch is None and any(why in n for n in plan.notes), plan.notes


def test_execute_dry_run_writes_nothing() -> None:
    gh = FakeGitHub.with_issues([make_issue(7)])
    outcome = execute(gh.issues[7], dec(), Policy(), gh, None, dry_run=True)
    assert gh.calls == [] and not outcome.applied
    assert "dry run" in render_report(gh.issues[7], dec(), outcome, "submitted")


def test_execute_applies_and_is_idempotent() -> None:
    gh = FakeGitHub.with_issues([make_issue(7, labels=("needs-info",))])
    execute(gh.issues[7], dec(), Policy(), gh, None, dry_run=False)
    issue = gh.issues[7]
    assert set(issue.labels) == {"bug", "priority: p2"}
    assert len(issue.comments) == 1 and MARKER in issue.comments[0].body
    # re-triage: the existing bot comment is updated, not duplicated
    execute(gh.issues[7], dec(priority="p1"), Policy(), gh, None, dry_run=False)
    issue = gh.issues[7]
    assert len(issue.comments) == 1 and "P1" in issue.comments[0].body
    assert "priority: p2" not in issue.labels and "priority: p1" in issue.labels


def test_execute_ignores_marker_in_human_comment() -> None:
    human = Comment(id=1, author="mallory", body=MARKER + " fake")
    gh = FakeGitHub.with_issues([make_issue(7, comments=(human,))])
    execute(gh.issues[7], dec(), Policy(), gh, None, dry_run=False)
    assert len(gh.issues[7].comments) == 2 and gh.issues[7].comments[0].body.endswith("fake")


def test_execute_closes_confident_duplicate() -> None:
    gh = FakeGitHub.with_issues([make_issue(7), make_issue(2)])
    execute(
        gh.issues[7],
        dec(duplicate_of=2, duplicate_confidence=0.95),
        Policy(close_duplicates=True),
        gh,
        None,
        dry_run=False,
    )
    assert gh.closed == {7: "not_planned"}


def test_execute_opens_fix_pr(workspace: Workspace, policy: Policy) -> None:
    issue = make_issue(101, "slugify double dashes")
    gh = FakeGitHub.with_issues([issue])
    box = ToolBox(issue, [issue], workspace, policy, test_timeout_s=60)
    outcome = execute(issue, fixdec(), policy, gh, box, dry_run=False)
    assert outcome.errors == []
    assert outcome.pr_url and gh.pulls[0]["draft"] is True
    assert gh.branches["triage-agent/issue-101"]["src/textkit/slug.py"].count(SLUG_NEW) == 1
    assert outcome.pr_url in gh.issues[101].comments[-1].body


def test_execute_fix_branch_exists(workspace: Workspace, policy: Policy) -> None:
    issue = make_issue(101)
    gh = FakeGitHub.with_issues([issue])
    gh.branches["triage-agent/issue-101"] = {}
    box = ToolBox(issue, [issue], workspace, policy, test_timeout_s=60)
    outcome = execute(issue, fixdec(), policy, gh, box, dry_run=False)
    assert gh.pulls == [] and any("already exists" in n for n in outcome.plan.notes)


def test_execute_withholds_comment_with_secret() -> None:
    gh = FakeGitHub.with_issues([make_issue(7)])
    leaky = dec(summary="token ghp_" + "a" * 36)
    outcome = execute(gh.issues[7], leaky, Policy(), gh, None, dry_run=False)
    assert gh.issues[7].comments == () and any("withheld" in e for e in outcome.errors)
    assert "priority: p2" in gh.issues[7].labels


def test_execute_reports_github_errors() -> None:
    gh = FakeGitHub.with_issues([])
    outcome = execute(make_issue(7), dec(), Policy(), gh, None, dry_run=False)
    assert outcome.errors and "not found" in outcome.errors[0]


def test_render_report_without_decision() -> None:
    assert "agent stopped: refusal" in render_report(make_issue(), None, None, "refusal")
