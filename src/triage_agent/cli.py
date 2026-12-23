"""Command line: `triage-agent run` (the Action), `serve` (the GitHub App), `eval`
and `sandbox-check`."""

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
from .evals import AgentFn, RunOutput, load_dataset, markdown_table, run_eval
from .github import GitHubError, RestGitHub
from .heuristic import heuristic_triage
from .llm import LLM, ClaudeLLM
from .models import Issue
from .runner import issue_from_event, triage_issue
from .sandbox import self_check
from .transcripts import RecordingLLM, ReplayError, ReplayLLM, transcript_path
from .workspace import Workspace

log = logging.getLogger("triage_agent")


def _write_summary(markdown: str) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with Path(path).open("a", encoding="utf-8") as fh:
            fh.write(markdown + "\n")
    print(markdown)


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
    github = RestGitHub(
        repository,
        settings.github_token,
        settings.github_api_url,
        max_retries=settings.github_max_retries,
        max_wait_s=settings.github_max_wait_s,
    )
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

    record_dir = Path(args.record) if args.record else None
    replay_dir = Path(args.replay) if args.replay else None
    if "replay" in args.agent and replay_dir is None:
        raise ConfigError("--agent replay needs --replay DIR (a directory written by --record)")

    def run_agent(llm: LLM, issue: Issue, history: list[Issue], ws: Workspace) -> RunOutput:
        agent = TriageAgent(llm, settings, policy)
        result, box = agent.run(issue, history, ws)
        return RunOutput(result.decision, box, result.stop, result.turns, result.usage)

    def claude(issue: Issue, history: list[Issue], ws: Workspace) -> RunOutput:
        llm: LLM = ClaudeLLM(settings)
        if record_dir is not None:
            llm = RecordingLLM(llm, transcript_path(record_dir, issue.number))
        return run_agent(llm, issue, history, ws)

    def replay(issue: Issue, history: list[Issue], ws: Workspace) -> RunOutput:
        assert replay_dir is not None
        try:
            llm = ReplayLLM.from_file(
                transcript_path(replay_dir, issue.number), strict=args.strict_replay
            )
            out = run_agent(llm, issue, history, ws)
        except ReplayError as exc:
            log.warning("replay of #%d failed: %s", issue.number, exc)
            return RunOutput(None, stop="replay_error", replay_mismatches=1)
        out.replay_mismatches = llm.mismatches + (1 if llm.remaining else 0)
        return out

    reports = []
    for name in args.agent:
        fn: AgentFn
        if name == "heuristic":
            fn, label, concurrency = heuristic, "heuristic", 1
        elif name == "claude":
            fn, label = claude, f"claude ({settings.model}, {settings.effort})"
            concurrency = args.concurrency
        else:
            fn, label, concurrency = replay, f"replay ({replay_dir})", args.concurrency
        reports.append(
            run_eval(
                label,
                fn,
                dataset,
                repo,
                Path(args.hidden_tests),
                concurrency=concurrency,
                sandbox_config=settings.sandbox,
            )
        )
    table = markdown_table(reports)
    _write_summary(table)
    for report in reports:
        mismatches = report.metrics()["replay_mismatches"]
        if mismatches:
            _write_summary(
                f"Warning: {report.agent} diverged from its recording in {mismatches} "
                "place(s); the numbers are not a faithful replay."
            )
            if args.strict_replay:
                return 1
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("[" + ",\n".join(r.to_json() for r in reports) + "]\n", encoding="utf-8")
    return 0


def cmd_sandbox_check(_args: argparse.Namespace) -> int:
    ok, report = self_check(Settings.from_env().sandbox)
    print(report)
    print("sandbox ok" if ok else "sandbox NOT ok: fixes will be refused or are not contained")
    return 0 if ok else 1


def cmd_serve(args: argparse.Namespace) -> int:
    from .server import serve  # imported lazily: only App mode needs PyJWT/cryptography

    settings = Settings.from_env()
    update: dict[str, Any] = {}
    if args.apply:
        update["dry_run"] = False
    elif args.dry_run:
        update["dry_run"] = True
    if args.host:
        update["serve_host"] = args.host
    if args.port is not None:
        update["serve_port"] = args.port
    return serve(settings.model_copy(update=update), args.agent)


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

    srv = sub.add_parser("serve", help="run as a GitHub App: a webhook server for many repos")
    srv.add_argument("--host", help="listen address (default: $TRIAGE_SERVE_HOST or 0.0.0.0)")
    srv.add_argument("--port", type=int, help="listen port (default: $TRIAGE_SERVE_PORT or 8080)")
    srv.add_argument("--agent", choices=["claude", "heuristic"], default="claude")
    srv_mode = srv.add_mutually_exclusive_group()
    srv_mode.add_argument("--dry-run", action="store_true", help="plan only, write nothing")
    srv_mode.add_argument("--apply", action="store_true", help="write labels, comments and PRs")
    srv.set_defaults(func=cmd_serve)

    check = sub.add_parser(
        "sandbox-check", help="attack the test sandbox from inside and report what was blocked"
    )
    check.set_defaults(func=cmd_sandbox_check)

    ev = sub.add_parser("eval", help="score agents on the labelled fixture issues")
    ev.add_argument("--agent", action="append", choices=["claude", "heuristic", "replay"])
    ev.add_argument("--dataset", default="evals/dataset.yml")
    ev.add_argument("--repo", default="evals/fixture_repo")
    ev.add_argument("--hidden-tests", default="evals/hidden_tests")
    ev.add_argument("--json", help="write per-case results to this file")
    ev.add_argument("--concurrency", type=int, default=4)
    ev.add_argument("--record", metavar="DIR", help="save Claude's responses for later replay")
    ev.add_argument("--replay", metavar="DIR", help="transcripts for --agent replay")
    ev.add_argument(
        "--strict-replay",
        action="store_true",
        help="fail when a replayed conversation diverges from its recording",
    )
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
