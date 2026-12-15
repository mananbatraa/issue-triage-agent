import pytest
from conftest import make_issue

from triage_agent.config import Policy
from triage_agent.heuristic import classify, heuristic_triage
from triage_agent.models import Issue, IssueKind, Priority


@pytest.mark.parametrize(
    ("title", "body", "kind"),
    [
        ("Typo in README", "", IssueKind.DOCS),
        ("Please add CSV export", "", IssueKind.FEATURE),
        ("How do I configure it?", "", IssueKind.QUESTION),
        ("Crash on startup", "", IssueKind.BUG),
        ("Hmm", "it throws an exception", IssueKind.BUG),
        ("Hmm", "nothing in particular", IssueKind.OTHER),
    ],
)
def test_classify(title: str, body: str, kind: IssueKind) -> None:
    assert classify(make_issue(title=title, body=body)) is kind


def test_priorities_and_security() -> None:
    p = Policy()
    sec = heuristic_triage(make_issue(title="SQL injection in login", body="x"), [], p)
    assert sec.priority is Priority.P0 and "security" in sec.labels
    crash = heuristic_triage(
        make_issue(
            title="Crash when saving",
            body="Traceback (most recent call last): KeyError. Steps to reproduce: open a "
            "file, then click save.",
        ),
        [],
        p,
    )
    assert crash.priority is Priority.P1 and not crash.clarifying_questions
    vague = heuristic_triage(make_issue(title="Bug", body="broken"), [], p)
    assert vague.clarifying_questions
    docs = heuristic_triage(make_issue(title="Typo in docs", body="x"), [], p)
    assert docs.priority is Priority.P3 and docs.labels == ["documentation"]
    perf = heuristic_triage(make_issue(title="Please add caching", body="it is slow"), [], p)
    assert "performance" in perf.labels and perf.priority is Priority.P2


def test_duplicate_detection() -> None:
    original = Issue(number=1, title="parse_bool rejects capitalised Yes", body="case")
    dup = make_issue(9, "parse_bool rejects capitalised Yes", "case")
    decision = heuristic_triage(dup, [original, dup], Policy())
    assert decision.duplicate_of == 1 and decision.duplicate_confidence >= 0.8
    assert decision.fix is None
