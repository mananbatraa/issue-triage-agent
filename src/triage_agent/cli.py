"""Command line: `triage-agent run` (the Action entry point) and `triage-agent eval`."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

from .agent import TriageAgent
from .config import ConfigError, Policy, Settings
from .evals import RunOutput, load_dataset, markdown_table, run_eval
from .executor import execute, render_report, skip_reason
from .github import GitHub, GitHubError, RestGitHub
from .heuristic import heuristic_triage
from .llm import LLM, ClaudeLLM
from .models import Issue
from .workspace import Workspace

log = logging.getLogger("triage_agent")

TRIAGE_ACTIONS = {"opened", "reopened", "edited"}


def issue_from_event(
    event_name: str, payload: dict[str, Any], policy: Policy
) -> tuple[int | None, str]:
    """Which issue an Actions event asks us to triage, or (None, reason) to do nothing."""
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
        if policy.needs_info_label not in labels:
            return None, "issue is not waiting for information"
        return int(issue["number"]), "author answered clarifying questions"
    if event_name == "workflow_dispatch":
        return int(issue["number"]), "manual run"
    return None, f"event {event_name} is not handled"


def _write_summary(markdown: str) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with Path(path).open("a", encoding="utf-8") as fh:
            fh.write(markdown + "\n")
    print(markdown)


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
    workspace = Workspace(settings.workspace, policy)
    if agent_kind == "heuristic":
        decision = heuristic_triage(issue, all_issues, policy)
        outcome = execute(issue, decision, policy, github, None, settings.dry_run)
        return render_report(issue, decision, outcome, "submitted")
    agent = TriageAgent(llm or ClaudeLLM(settings), settings, policy)
    result, box = agent.run(issue, all_issues, workspace)
    log.info(
        "agent stopped: %s after %d turns, %d input / %d output tokens",
        result.stop,
        result.turns,
        result.usage.total_input,
        result.usage.output_tokens,
    )
    if result.decision is None:
        return render_report(issue, None, None, result.stop)
    outcome = execute(issue, result.decision, policy, github, box, settings.dry_run)
    return render_report(issue, result.decision, outcome, result.stop)


def cmd_run(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    if args.apply:
        settings = settings.model_copy(update={"dry_run": False})
    elif args.dry_run:
        settings = settings.model_copy(update={"dry_run": True})
    if args.workspace:
        settings = settings.model_copy(update={"workspace": Path(args.workspace)})
    policy = Policy.load(settings.workspace)
    number = args.issue
    if number is None:
        event_path = args.event or os.environ.get("GITHUB_EVENT_PATH")
        if not event_path:
            raise ConfigError("pass --issue or --event (or set GITHUB_EVENT_PATH)")
        payload = json.loads(Path(event_path).read_text(encoding="utf-8"))
        event_name = args.event_name or os.environ.get("GITHUB_EVENT_NAME", "issues")
        number, why = issue_from_event(event_name, payload, policy)
        if number is None:
            _write_summary(f"Nothing to triage: {why}.")
            return 0
    repository = args.repo or settings.repository
    if not repository or not settings.github_token:
        raise ConfigError("GITHUB_REPOSITORY (or --repo) and GITHUB_TOKEN are required")
    github = RestGitHub(repository, settings.github_token, settings.github_api_url)
    try:
        issue = github.get_issue(number)
        _write_summary(triage_issue(issue, github, settings, policy, args.agent))
    finally:
        github.close()
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    dataset = load_dataset(Path(args.dataset))
    repo = Path(args.repo)
    policy = Policy.load(repo)

    def heuristic(issue: Issue, history: list[Issue], _ws: Workspace) -> RunOutput:
        return RunOutput(heuristic_triage(issue, history, policy), turns=0)

    def claude(issue: Issue, history: list[Issue], ws: Workspace) -> RunOutput:
        agent = TriageAgent(ClaudeLLM(settings), settings, policy)
        result, box = agent.run(issue, history, ws)
        return RunOutput(
            result.decision,
            box,
            result.stop,
            result.turns,
            result.usage.total_input,
            result.usage.output_tokens,
        )

    reports = []
    for name in args.agent:
        fn = heuristic if name == "heuristic" else claude
        label = name if name == "heuristic" else f"claude ({settings.model}, {settings.effort})"
        reports.append(
            run_eval(
                label,
                fn,
                dataset,
                repo,
                Path(args.hidden_tests),
                concurrency=args.concurrency if name == "claude" else 1,
            )
        )
    table = markdown_table(reports)
    _write_summary(table)
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("[" + ",\n".join(r.to_json() for r in reports) + "]\n", encoding="utf-8")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="triage-agent", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="triage one issue (the GitHub Action entry point)")
    run.add_argument("--issue", type=int, help="issue number (default: from the event payload)")
    run.add_argument("--event", help="event payload path (default: $GITHUB_EVENT_PATH)")
    run.add_argument("--event-name", help="event name (default: $GITHUB_EVENT_NAME)")
    run.add_argument("--repo", help="owner/name (default: $GITHUB_REPOSITORY)")
    run.add_argument("--workspace", help="repository checkout (default: $GITHUB_WORKSPACE)")
    run.add_argument("--agent", choices=["claude", "heuristic"], default="claude")
    mode = run.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="plan only, write nothing")
    mode.add_argument("--apply", action="store_true", help="write labels, comments and PRs")
    run.set_defaults(func=cmd_run)

    ev = sub.add_parser("eval", help="score agents on the labelled fixture issues")
    ev.add_argument("--agent", action="append", choices=["claude", "heuristic"])
    ev.add_argument("--dataset", default="evals/dataset.yml")
    ev.add_argument("--repo", default="evals/fixture_repo")
    ev.add_argument("--hidden-tests", default="evals/hidden_tests")
    ev.add_argument("--json", help="write per-case results to this file")
    ev.add_argument("--concurrency", type=int, default=4)
    ev.set_defaults(func=cmd_eval)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "eval" and not args.agent:
        args.agent = ["heuristic"]
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        return int(args.func(args))
    except (ConfigError, GitHubError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
