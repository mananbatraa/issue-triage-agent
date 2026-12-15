"""Keyword-and-similarity baseline. No LLM, no fixes: the floor the agent must beat in evals.

It is also what `triage-agent run --agent heuristic` uses, e.g. to try the Action without an
API key.
"""

from __future__ import annotations

import re

from .config import Policy
from .models import Issue, IssueKind, Priority, TriageDecision
from .similarity import IssueIndex

_KIND_RULES: list[tuple[IssueKind, re.Pattern[str]]] = [
    (IssueKind.DOCS, re.compile(r"\b(docs?|documentation|readme|typo|docstring)\b", re.I)),
    (
        IssueKind.FEATURE,
        re.compile(
            r"\b(feature request|add support|support for|would be (nice|great)|please add|"
            r"allow|option to|proposal)\b",
            re.I,
        ),
    ),
    (IssueKind.QUESTION, re.compile(r"^(how|what|why|is it possible|can i)\b|\?\s*$", re.I)),
    (
        IssueKind.BUG,
        re.compile(
            r"\b(bug|crash|error|exception|traceback|fails?|broken|wrong|incorrect|regression|"
            r"returns?)\b",
            re.I,
        ),
    ),
]
_P0 = re.compile(r"\b(data loss|corrupt|security|vulnerab|injection|leak|outage|all users)\b", re.I)
_P1 = re.compile(r"\b(crash|regression|traceback|exception|cannot|can't|blocks?)\b", re.I)
_REPRO = re.compile(r"(steps to reproduce|repro|```|>>>|expected|actual|traceback)", re.I)

KIND_LABEL = {
    IssueKind.BUG: "bug",
    IssueKind.FEATURE: "enhancement",
    IssueKind.DOCS: "documentation",
    IssueKind.QUESTION: "question",
}


def classify(issue: Issue) -> IssueKind:
    text = f"{issue.title}\n{issue.body}"
    title_kind = next((k for k, rx in _KIND_RULES if rx.search(issue.title)), None)
    if title_kind is not None:
        return title_kind
    return next((k for k, rx in _KIND_RULES if rx.search(text)), IssueKind.OTHER)


def heuristic_triage(issue: Issue, all_issues: list[Issue], policy: Policy) -> TriageDecision:
    kind = classify(issue)
    text = f"{issue.title}\n{issue.body}"
    labels = [KIND_LABEL[kind]] if kind in KIND_LABEL else []
    if re.search(r"\b(slow|performance|latency|memory)\b", text, re.I):
        labels.append("performance")
    if _P0.search(text):
        priority = Priority.P0
        if re.search(r"security|vulnerab|injection|leak", text, re.I):
            labels.append("security")
    elif kind is IssueKind.BUG and _P1.search(text):
        priority = Priority.P1
    elif kind in (IssueKind.BUG, IssueKind.FEATURE):
        priority = Priority.P2
    else:
        priority = Priority.P3
    matches = IssueIndex(all_issues).search(issue, limit=1, exclude=issue.number)
    duplicate_of = None
    confidence = 0.0
    if matches and matches[0].score >= 0.45:
        duplicate_of = matches[0].issue.number
        confidence = min(1.0, matches[0].score + 0.3)
    questions: list[str] = []
    if kind is IssueKind.BUG and (len(issue.body) < 80 or not _REPRO.search(issue.body)):
        questions = [
            "Could you share the exact steps or a minimal code sample that reproduces this?",
            "What did you expect to happen, and what happened instead (with any error output)?",
        ]
    return TriageDecision(
        kind=kind,
        labels=labels,
        priority=priority,
        duplicate_of=duplicate_of,
        duplicate_confidence=round(confidence, 3),
        clarifying_questions=questions,
        fix=None,
        summary=f"Heuristic triage: classified as {kind.value} with priority {priority.value}.",
    )
