"""Tools the model can call. Read tools are side-effect free; `submit_triage` ends the run.

No tool writes to GitHub. The model returns a decision; :mod:`triage_agent.executor` carries it
out under the guardrails.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from .config import Policy
from .guardrails import check_diff, check_fix_paths
from .llm import ToolCall
from .models import FileEdit, Issue, ProposedFix, TriageDecision
from .similarity import IssueIndex
from .workspace import Patch, TestRun, Workspace, WorkspaceError

_EDITS_SCHEMA: dict[str, Any] = {
    "type": "array",
    "description": "Search/replace edits. `old` must match exactly once; empty `old` creates a "
    "new file.",
    "items": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Repo-relative file path."},
            "old": {"type": "string", "description": "Exact existing text to replace."},
            "new": {"type": "string", "description": "Replacement text."},
        },
        "required": ["path", "old", "new"],
        "additionalProperties": False,
    },
}


def _tool(name: str, description: str, properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
    }


def tool_definitions(policy: Policy) -> list[dict[str, Any]]:
    tools = [
        _tool(
            "search_issues",
            "Find existing issues (open and closed) similar to a query. Returns issue numbers, "
            "titles, states and a 0-1 similarity score. Use it to look for duplicates.",
            {
                "query": {"type": "string", "description": "Keywords or a sentence."},
                "limit": {"type": "integer", "description": "Max results, 1-10."},
            },
        ),
        _tool(
            "get_issue",
            "Read one existing issue in full (title, body, labels, state, comments).",
            {"number": {"type": "integer"}},
        ),
        _tool(
            "list_files",
            "List files in the repository checkout whose path starts with a prefix "
            "(empty string for all).",
            {"prefix": {"type": "string"}},
        ),
        _tool(
            "read_file",
            "Read a file from the repository checkout with line numbers. Pass null line "
            "bounds to read the whole file.",
            {
                "path": {"type": "string"},
                "start_line": {"type": ["integer", "null"]},
                "end_line": {"type": ["integer", "null"]},
            },
        ),
        _tool(
            "search_code",
            "Regex search over the repository checkout. Returns path:line: text hits.",
            {"pattern": {"type": "string", "description": "Python regular expression."}},
        ),
    ]
    if policy.fix.enabled:
        tools.append(
            _tool(
                "try_fix",
                "Apply edits in a scratch copy of the repository, check them against the fix "
                "guardrails and run the test suite. Nothing is published. Call this before "
                "submitting a fix and iterate until tests pass.",
                {"edits": _EDITS_SCHEMA},
            )
        )
    fix_schema: dict[str, Any] = {
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "What the fix changes and why."},
                    "edits": _EDITS_SCHEMA,
                },
                "required": ["summary", "edits"],
                "additionalProperties": False,
            },
            {"type": "null"},
        ],
        "description": "A minimal fix that passed try_fix, or null.",
    }
    tools.append(
        _tool(
            "submit_triage",
            "Submit the final triage decision. Call exactly once, at the end.",
            {
                "kind": {"type": "string", "enum": ["bug", "feature", "docs", "question", "other"]},
                "labels": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Labels from the allowed list only.",
                },
                "priority": {"type": "string", "enum": ["p0", "p1", "p2", "p3"]},
                "duplicate_of": {
                    "type": ["integer", "null"],
                    "description": "Number of the issue this duplicates, or null.",
                },
                "duplicate_confidence": {"type": "number", "description": "0 to 1."},
                "clarifying_questions": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Questions for the reporter when key information is "
                    "missing; empty when the issue is actionable.",
                },
                "fix": fix_schema,
                "summary": {
                    "type": "string",
                    "description": "Two or three sentences for maintainers explaining the call.",
                },
            },
        )
    )
    return tools


def render_issue(issue: Issue, max_body: int = 6000) -> str:
    comments = "\n".join(
        f'<comment author="{c.author}">{c.body[:1500]}</comment>' for c in issue.comments[-10:]
    )
    return (
        f'<untrusted_issue number="{issue.number}" state="{issue.state}" '
        f'author="{issue.author}" labels="{", ".join(issue.labels)}">\n'
        f"<title>{issue.title}</title>\n<body>\n{issue.body[:max_body]}\n</body>\n"
        f"{comments}\n</untrusted_issue>"
    )


@dataclass
class ToolResult:
    content: str
    is_error: bool = False
    decision: TriageDecision | None = None


@dataclass
class FixCheck:
    ok: bool
    patch: Patch | None
    problems: list[str]
    tests: TestRun | None = None

    def report(self) -> str:
        lines: list[str] = []
        if self.problems:
            lines.append("Guardrail violations:")
            lines.extend(f"- {p}" for p in self.problems)
        if self.patch is not None and self.patch.diff:
            lines.append("Diff:\n" + self.patch.diff[:6000])
        if self.tests is not None:
            lines.append(self.tests.summary())
        lines.append("RESULT: " + ("fix is acceptable" if self.ok else "fix rejected"))
        return "\n".join(lines)


@dataclass
class ToolBox:
    issue: Issue
    all_issues: list[Issue]
    workspace: Workspace
    policy: Policy
    test_timeout_s: int = 300
    run_tests: Callable[[Patch], TestRun] | None = None
    fix_checks: dict[str, FixCheck] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._index = IssueIndex(self.all_issues)
        self._by_number = {i.number: i for i in self.all_issues}

    def check_fix(self, edits: list[FileEdit]) -> FixCheck:
        """Guardrails + tests for a set of edits; cached by diff so submit doesn't rerun tests."""
        problems = check_fix_paths([e.path for e in edits], self.policy.fix)
        if problems:
            return FixCheck(False, None, problems)
        try:
            patch = self.workspace.apply_edits(edits)
        except WorkspaceError as exc:
            return FixCheck(False, None, [str(exc)])
        problems = check_fix_paths(list(patch.files), self.policy.fix) + check_diff(
            patch.diff, self.policy.fix
        )
        if problems:
            return FixCheck(False, patch, problems)
        key = hashlib.sha256(patch.diff.encode()).hexdigest()
        if key in self.fix_checks:
            return self.fix_checks[key]
        runner = self.run_tests or (
            lambda p: self.workspace.run_tests(p, timeout_s=self.test_timeout_s)
        )
        tests = runner(patch)
        never_ran = tests.exit_code is None and not tests.timed_out
        failure = "tests could not be run" if never_ran else "tests failed"
        result = FixCheck(tests.passed, patch, [] if tests.passed else [failure], tests)
        self.fix_checks[key] = result
        return result

    def execute(self, call: ToolCall) -> ToolResult:
        handler = getattr(self, f"_tool_{call.name}", None)
        if handler is None or (call.name == "try_fix" and not self.policy.fix.enabled):
            return ToolResult(f"unknown tool {call.name!r}", is_error=True)
        try:
            result: ToolResult = handler(call.input)
        except (WorkspaceError, KeyError, TypeError, ValueError) as exc:
            return ToolResult(f"error: {exc}", is_error=True)
        return result

    def _tool_search_issues(self, args: dict[str, Any]) -> ToolResult:
        limit = max(1, min(int(args.get("limit") or 5), 10))
        matches = self._index.search(str(args["query"]), limit=limit, exclude=self.issue.number)
        rows = [
            {
                "number": m.issue.number,
                "title": m.issue.title,
                "state": m.issue.state,
                "labels": list(m.issue.labels),
                "score": m.score,
            }
            for m in matches
        ]
        return ToolResult(json.dumps(rows) if rows else "no similar issues found")

    def _tool_get_issue(self, args: dict[str, Any]) -> ToolResult:
        number = int(args["number"])
        issue = self._by_number.get(number)
        if issue is None:
            return ToolResult(f"issue #{number} not found", is_error=True)
        return ToolResult(render_issue(issue))

    def _tool_list_files(self, args: dict[str, Any]) -> ToolResult:
        files = self.workspace.list_files(str(args.get("prefix") or ""))
        return ToolResult("\n".join(files) if files else "no files")

    def _tool_read_file(self, args: dict[str, Any]) -> ToolResult:
        start = args.get("start_line") or 1
        end = args.get("end_line")
        text = self.workspace.read_file(
            str(args["path"]), int(start), None if end is None else int(end)
        )
        return ToolResult(text[:40_000])

    def _tool_search_code(self, args: dict[str, Any]) -> ToolResult:
        hits = self.workspace.search(str(args["pattern"]))
        return ToolResult("\n".join(hits) if hits else "no matches")

    def _parse_edits(self, raw: Any) -> list[FileEdit]:
        if not isinstance(raw, list) or not raw:
            raise ValueError("edits must be a non-empty list")
        return [FileEdit.model_validate(e) for e in raw]

    def _tool_try_fix(self, args: dict[str, Any]) -> ToolResult:
        try:
            edits = self._parse_edits(args.get("edits"))
        except ValidationError as exc:
            return ToolResult(f"invalid edits: {exc}", is_error=True)
        check = self.check_fix(edits)
        return ToolResult(check.report(), is_error=not check.ok)

    def _tool_submit_triage(self, args: dict[str, Any]) -> ToolResult:
        try:
            decision = TriageDecision.model_validate(args)
        except ValidationError as exc:
            return ToolResult(f"invalid decision, fix and resubmit: {exc}", is_error=True)
        if decision.duplicate_of is not None:
            if decision.duplicate_of == self.issue.number:
                return ToolResult("an issue cannot duplicate itself", is_error=True)
            if decision.duplicate_of not in self._by_number:
                return ToolResult(
                    f"duplicate_of #{decision.duplicate_of} is not an existing issue",
                    is_error=True,
                )
        if decision.fix is not None:
            error = self._validate_fix(decision.fix)
            if error:
                return ToolResult(error, is_error=True)
        return ToolResult("decision recorded", decision=decision)

    def _validate_fix(self, fix: ProposedFix) -> str | None:
        if not self.policy.fix.enabled:
            return "fixes are disabled for this repository; resubmit with fix null"
        check = self.check_fix(fix.edits)
        if not check.ok:
            return (
                "the submitted fix is not acceptable; resubmit with a passing fix or null.\n"
                + check.report()
            )
        return None
