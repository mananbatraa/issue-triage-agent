"""Triage one issue: shared by the Action (`run`) and the GitHub App server (`serve`)."""

from __future__ import annotations

import logging
from typing import Any

from .agent import TriageAgent
from .config import Policy, Settings
from .executor import execute, render_report, skip_reason
from .github import GitHub
from .heuristic import heuristic_triage
from .llm import LLM, ClaudeLLM
from .models import Issue
from .pricing import format_usd
from .workspace import Workspace

log = logging.getLogger("triage_agent")

TRIAGE_ACTIONS = {"opened", "reopened", "edited"}


def issue_from_event(
    event_name: str, payload: dict[str, Any], policy: Policy | None
) -> tuple[int | None, str]:
    """Which issue an event asks us to triage, or (None, reason) to do nothing.

    ``policy`` None skips the checks that need the repository's policy file (the App server
    routes webhooks before it has downloaded the repository, then checks again with it).
    """
    issue = payload.get("issue") or {}
    if not issue:
        return None, "event has no issue"
    if "pull_request" in issue:
        return None, "event is for a pull request"
    action = payload.get("action")
    if event_name == "issues":
        if action not in TRIAGE_ACTIONS:
            return None, f"issues.{action} is not triaged"
        return int(issue["number"]), f"issues.{action}"
    if event_name == "issue_comment":
        comment = payload.get("comment") or {}
        commenter = (comment.get("user") or {}).get("login")
        author = (issue.get("user") or {}).get("login")
        labels = {label.get("name") for label in issue.get("labels") or []}
        if action != "created":
            return None, f"issue_comment.{action} is not triaged"
        if commenter != author:
            return None, "comment is not from the issue author"
        if policy is not None and policy.needs_info_label not in labels:
            return None, "issue is not waiting for information"
        return int(issue["number"]), "author answered clarifying questions"
    if event_name == "workflow_dispatch":
        return int(issue["number"]), "manual run"
    return None, f"event {event_name} is not handled"


def triage_issue(
    issue: Issue,
    github: GitHub,
    settings: Settings,
    policy: Policy,
    agent_kind: str,
    llm: LLM | None = None,
) -> str:
    """Triage one issue end to end and return the markdown report."""
    reason = skip_reason(issue, policy)
    if reason:
        return f"Skipped #{issue.number}: {reason}."
    all_issues = github.list_issues()
    if not any(i.number == issue.number for i in all_issues):
        all_issues.append(issue)
    workspace = Workspace(settings.workspace, policy, settings.sandbox)
    if agent_kind == "heuristic":
        decision = heuristic_triage(issue, all_issues, policy)
        outcome = execute(issue, decision, policy, github, None, settings.dry_run)
        return render_report(issue, decision, outcome, "submitted")
    agent = TriageAgent(llm or ClaudeLLM(settings), settings, policy)
    result, box = agent.run(issue, all_issues, workspace)
    log.info(
        "agent stopped: %s after %d turns, %d input / %d output tokens, cost %s",
        result.stop,
        result.turns,
        result.usage.total_input,
        result.usage.output_tokens,
        format_usd(result.usage.cost),
    )
    if result.decision is None:
        return render_report(issue, None, None, result.stop, result.usage, result.turns)
    outcome = execute(issue, result.decision, policy, github, box, settings.dry_run)
    return render_report(issue, result.decision, outcome, result.stop, result.usage, result.turns)
