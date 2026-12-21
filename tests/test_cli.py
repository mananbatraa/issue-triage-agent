import json
from pathlib import Path
from typing import Any

import pytest
from conftest import DATASET, FIXTURE_REPO, HIDDEN_TESTS, make_issue

from triage_agent.cli import main
from triage_agent.config import Policy, Settings
from triage_agent.fake_github import FakeGitHub
from triage_agent.llm import ScriptedLLM, tool_use
from triage_agent.runner import issue_from_event, triage_issue

POLICY = Policy()


def event(action: str, **issue: Any) -> dict[str, Any]:
    base = {"number": 4, "user": {"login": "ann"}, "labels": []}
    return {"action": action, "issue": {**base, **issue}}


@pytest.mark.parametrize(
    ("name", "payload", "number"),
    [
        ("issues", event("opened"), 4),
        ("issues", event("edited"), 4),
        ("issues", event("closed"), None),
        ("issues", event("opened", pull_request={}), None),
        ("issues", {"action": "opened"}, None),
        ("push", event("opened"), None),
        ("workflow_dispatch", event("x"), 4),
        (
            "issue_comment",
            {
                **event("created", labels=[{"name": "needs-info"}]),
                "comment": {"user": {"login": "ann"}},
            },
            4,
        ),
        (
            "issue_comment",
            {
                **event("created", labels=[{"name": "needs-info"}]),
                "comment": {"user": {"login": "bob"}},
            },
            None,
        ),
        ("issue_comment", {**event("created"), "comment": {"user": {"login": "ann"}}}, None),
        (
            "issue_comment",
            {
                **event("edited", labels=[{"name": "needs-info"}]),
                "comment": {"user": {"login": "ann"}},
            },
            None,
        ),
    ],
)
def test_issue_from_event(name: str, payload: dict[str, Any], number: int | None) -> None:
    got, why = issue_from_event(name, payload, POLICY)
    assert got == number and why


def submit() -> Any:
    return tool_use(
        "submit_triage",
        {
            "kind": "bug",
            "labels": ["bug"],
            "priority": "p2",
            "duplicate_of": None,
            "duplicate_confidence": 0.0,
            "clarifying_questions": [],
            "fix": None,
            "summary": "Bug.",
        },
    )


def test_triage_issue_with_claude_agent(settings: Settings) -> None:
    gh = FakeGitHub.with_issues([make_issue(4, "slugify bug", "double dashes")])
    report = triage_issue(gh.issues[4], gh, settings, Policy(), "claude", ScriptedLLM([submit()]))
    assert "Mode: **applied**" in report
    assert "priority: p2" in gh.issues[4].labels


def test_triage_issue_dry_run_and_skip(settings: Settings) -> None:
    gh = FakeGitHub.with_issues([make_issue(4), make_issue(5, author_is_bot=True)])
    dry = settings.model_copy(update={"dry_run": True})
    report = triage_issue(gh.issues[4], gh, dry, Policy(), "claude", ScriptedLLM([submit()]))
    assert "dry run" in report and gh.calls == []
    assert "Skipped #5" in triage_issue(gh.issues[5], gh, dry, Policy(), "heuristic")


def test_triage_issue_heuristic_and_no_decision(settings: Settings) -> None:
    gh = FakeGitHub.with_issues([make_issue(4, "Crash: traceback on import", "```Traceback```")])
    report = triage_issue(gh.issues[4], gh, settings, Policy(), "heuristic")
    assert "priority: p1" in gh.issues[4].labels and "applied" in report
    gh2 = FakeGitHub.with_issues([make_issue(4)])
    from triage_agent.llm import text_reply

    stopped = triage_issue(
        gh2.issues[4], gh2, settings, Policy(), "claude", ScriptedLLM([text_reply("", "refusal")])
    )
    assert "agent stopped: refusal" in stopped and gh2.calls == []


def test_run_requires_configuration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for var in ("GITHUB_EVENT_PATH", "GITHUB_TOKEN", "GITHUB_REPOSITORY"):
        monkeypatch.delenv(var, raising=False)
    assert main(["run", "--workspace", str(tmp_path)]) == 1
    assert "--issue or --event" in capsys.readouterr().err
    assert main(["run", "--issue", "3", "--workspace", str(tmp_path)]) == 1
    assert "GITHUB_TOKEN" in capsys.readouterr().err


def test_run_ignores_irrelevant_event(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = tmp_path / "event.json"
    payload.write_text(json.dumps(event("closed")))
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    code = main(
        ["run", "--event", str(payload), "--event-name", "issues", "--workspace", str(tmp_path)]
    )
    assert code == 0 and "Nothing to triage" in summary.read_text()


def test_eval_command_writes_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    out = tmp_path / "results.json"
    code = main(
        [
            "eval",
            "--dataset",
            str(DATASET),
            "--repo",
            str(FIXTURE_REPO),
            "--hidden-tests",
            str(HIDDEN_TESTS),
            "--json",
            str(out),
        ]
    )
    assert code == 0
    assert "| Kind accuracy |" in capsys.readouterr().out
    data = json.loads(out.read_text())
    assert data[0]["agent"] == "heuristic" and data[0]["metrics"]["cases"] == 28
