"""Turns a TriageDecision into GitHub writes, under policy and guardrails, or a dry-run plan."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from .config import Policy
from .github import GitHub, GitHubError
from .guardrails import filter_labels, find_secrets
from .models import Issue, Priority, TriageDecision, Usage
from .pricing import format_usd
from .tools import FixCheck, ToolBox

log = logging.getLogger(__name__)

MARKER = "<!-- issue-triage-agent -->"


def skip_reason(issue: Issue, policy: Policy) -> str | None:
    """Why the agent must not touch this issue at all (None when it may)."""
    if issue.is_pull_request:
        return "it is a pull request"
    if issue.author_is_bot:
        return "it was opened by a bot"
    if issue.state != "open":
        return "it is closed"
    if policy.skip_label in issue.labels:
        return f"it has the {policy.skip_label!r} label"
    return None


@dataclass
class Plan:
    labels: list[str] = field(default_factory=list)
    remove_labels: list[str] = field(default_factory=list)
    comment: str | None = None
    close_as_duplicate: bool = False
    fix_branch: str | None = None
    fix_files: dict[str, str] = field(default_factory=dict)
    fix_title: str = ""
    fix_body: str = ""
    notes: list[str] = field(default_factory=list)
    """Things the agent wanted but the guardrails or policy refused, for the step summary."""


@dataclass
class Outcome:
    plan: Plan
    applied: bool
    pr_url: str | None = None
    comment_id: int | None = None
    errors: list[str] = field(default_factory=list)


def _comment(
    issue: Issue, decision: TriageDecision, plan: Plan, policy: Policy, pr_url: str | None
) -> str:
    parts = [MARKER, "**Automated triage**", "", decision.summary.strip(), ""]
    parts.append(f"- Kind: {decision.kind.value}")
    parts.append(f"- Priority: {decision.priority.value.upper()}")
    if plan.close_as_duplicate or (
        decision.duplicate_of is not None
        and decision.duplicate_confidence >= policy.duplicate_threshold
    ):
        parts.append(f"- Looks like a duplicate of #{decision.duplicate_of}")
    if pr_url:
        parts.append(f"- Proposed fix: {pr_url} (needs maintainer review)")
    elif plan.fix_branch:
        parts.append(f"- A fix will be proposed on branch `{plan.fix_branch}`")
    if decision.clarifying_questions and policy.ask_questions:
        parts += ["", f"@{issue.author}, could you help with:"]
        parts += [f"{n}. {q.strip()}" for n, q in enumerate(decision.clarifying_questions[:3], 1)]
    parts += ["", "<sub>Labels and priority are suggestions; a maintainer can change them.</sub>"]
    return "\n".join(parts)


def _fix_allowed(issue: Issue, decision: TriageDecision, policy: Policy) -> str | None:
    fix = policy.fix
    if not fix.enabled:
        return "fix PRs are disabled"
    if decision.kind.value not in fix.kinds:
        return f"kind {decision.kind.value!r} is not in fix.kinds"
    if decision.priority.rank < Priority(fix.max_priority).rank:
        return f"priority {decision.priority.value} is too urgent for an automated fix"
    if decision.clarifying_questions:
        return "issue still needs information"
    return None


def build_plan(
    issue: Issue,
    decision: TriageDecision,
    policy: Policy,
    fix_check: FixCheck | None,
    branch_exists: bool = False,
) -> Plan:
    plan = Plan()
    wanted = list(decision.labels)
    wanted.append(policy.priority_labels[decision.priority.value])
    is_dup = (
        decision.duplicate_of is not None
        and decision.duplicate_confidence >= policy.duplicate_threshold
    )
    if decision.duplicate_of is not None and not is_dup:
        plan.notes.append(
            f"duplicate of #{decision.duplicate_of} at confidence "
            f"{decision.duplicate_confidence:.2f} is below the {policy.duplicate_threshold:.2f} "
            "threshold; not labelled"
        )
    if is_dup:
        wanted.append(policy.duplicate_label)
        plan.close_as_duplicate = policy.close_duplicates
    asks = bool(decision.clarifying_questions) and policy.ask_questions
    if asks:
        wanted.append(policy.needs_info_label)
    elif policy.needs_info_label in issue.labels:
        plan.remove_labels.append(policy.needs_info_label)
    # Replace stale priority labels so a re-triage moves the issue instead of stacking labels.
    priority_label = policy.priority_labels[decision.priority.value]
    plan.remove_labels += [
        label
        for label in issue.labels
        if label in policy.priority_labels.values() and label != priority_label
    ]
    allowed, rejected = filter_labels(wanted, policy)
    if rejected:
        plan.notes.append(f"dropped labels not in the allowlist: {', '.join(rejected)}")
    plan.labels = [label for label in allowed if label not in issue.labels]

    if decision.fix is not None:
        refusal = _fix_allowed(issue, decision, policy)
        if refusal is None and (fix_check is None or not fix_check.ok or fix_check.patch is None):
            reasons = "; ".join(fix_check.problems) if fix_check and fix_check.problems else ""
            refusal = "fix did not pass guardrails and tests" + (f" ({reasons})" if reasons else "")
        branch = f"triage-agent/issue-{issue.number}"
        if refusal is None and branch_exists:
            refusal = f"branch {branch} already exists"
        if refusal is not None:
            plan.notes.append(f"fix not proposed: {refusal}")
        elif fix_check is not None and fix_check.patch is not None:
            plan.fix_branch = branch
            plan.fix_files = dict(fix_check.patch.files)
            plan.fix_title = f"Fix #{issue.number}: {issue.title}"[:120]
            plan.fix_body = (
                f"{MARKER}\nProposed automatically for #{issue.number}.\n\n"
                f"{decision.fix.summary.strip()}\n\n"
                f"Guardrails passed: allowed paths, diff limits, no secrets, test suite green.\n\n"
                f"```diff\n{fix_check.patch.diff[:20000]}```\n\nFixes #{issue.number}"
                + (f"\nFixes #{decision.duplicate_of}" if decision.duplicate_of else "")
            )
    plan.comment = _comment(issue, decision, plan, policy, None)
    return plan


def execute(
    issue: Issue,
    decision: TriageDecision,
    policy: Policy,
    github: GitHub,
    toolbox: ToolBox | None,
    dry_run: bool,
) -> Outcome:
    fix_check = toolbox.check_fix(decision.fix.edits) if (toolbox and decision.fix) else None
    branch = f"triage-agent/issue-{issue.number}"
    exists = False
    if decision.fix is not None and policy.fix.enabled and not dry_run:
        exists = github.branch_exists(branch)
    plan = build_plan(issue, decision, policy, fix_check, branch_exists=exists)
    outcome = Outcome(plan=plan, applied=not dry_run)
    if dry_run:
        return outcome

    if plan.fix_branch:
        try:
            base = github.default_branch()
            github.commit_files(
                base, plan.fix_branch, plan.fix_files, f"Fix #{issue.number}: {issue.title}"[:72]
            )
            pr = github.create_pull_request(
                plan.fix_branch, base, plan.fix_title, plan.fix_body, policy.fix.draft
            )
            outcome.pr_url = pr.url
        except GitHubError as exc:
            outcome.errors.append(f"opening the fix PR failed: {exc}")
            log.warning("fix PR failed: %s", exc)

    comment = _comment(issue, decision, plan, policy, outcome.pr_url)
    secrets = find_secrets(comment)
    if secrets:
        outcome.errors.append(f"comment withheld: it contained {', '.join(secrets)}")
        comment = ""
    plan.comment = comment or None

    try:
        for label in plan.remove_labels:
            github.remove_label(issue.number, label)
        github.add_labels(issue.number, plan.labels)
        if plan.comment:
            existing = next(
                (c for c in issue.comments if c.author_is_bot and MARKER in c.body), None
            )
            if existing is not None:
                github.update_comment(existing.id, plan.comment)
                outcome.comment_id = existing.id
            else:
                outcome.comment_id = github.create_comment(issue.number, plan.comment)
        if plan.close_as_duplicate:
            github.close_issue(issue.number, "not_planned")
    except GitHubError as exc:
        outcome.errors.append(str(exc))
    return outcome


def usage_line(usage: Usage, turns: int) -> str:
    return (
        f"Model usage: {turns} turns, {usage.total_input:,} input tokens "
        f"({usage.cache_read_input_tokens:,} from cache), {usage.output_tokens:,} output tokens, "
        f"cost {format_usd(usage.cost)}"
    )


def render_report(
    issue: Issue,
    decision: TriageDecision | None,
    outcome: Outcome | None,
    stop: str,
    usage: Usage | None = None,
    turns: int = 0,
) -> str:
    """Markdown for the Actions step summary."""
    lines = [f"## Triage of #{issue.number}: {issue.title}", ""]
    footer = ["", usage_line(usage, turns)] if usage is not None else []
    if decision is None or outcome is None:
        lines.append(f"No decision (agent stopped: {stop}). Nothing was changed.")
        return "\n".join(lines + footer)
    mode = "applied" if outcome.applied else "dry run, nothing written"
    plan = outcome.plan
    lines += [
        f"Mode: **{mode}**",
        "",
        f"- Kind: {decision.kind.value}, priority: {decision.priority.value}",
        f"- Add labels: {', '.join(plan.labels) or 'none'}",
        f"- Remove labels: {', '.join(plan.remove_labels) or 'none'}",
        f"- Close as duplicate: {'yes' if plan.close_as_duplicate else 'no'}",
        f"- Fix PR: {outcome.pr_url or plan.fix_branch or 'none'}",
    ]
    lines += [f"- Note: {note}" for note in plan.notes]
    lines += [f"- Error: {err}" for err in outcome.errors]
    if plan.comment:
        lines += ["", "<details><summary>Comment</summary>", "", plan.comment, "", "</details>"]
    return "\n".join(lines + footer)
