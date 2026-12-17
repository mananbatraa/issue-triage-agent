"""The triage agent: a bounded tool-use loop that ends in a validated TriageDecision."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from .config import Policy, Settings
from .llm import LLM
from .models import Issue, TriageDecision, Usage
from .prompts import system_prompt
from .similarity import IssueIndex
from .tools import ToolBox, render_issue, tool_definitions
from .workspace import Workspace

log = logging.getLogger(__name__)

NUDGE = "Finish now by calling submit_triage with your decision."


@dataclass
class AgentResult:
    decision: TriageDecision | None
    stop: str
    """`submitted`, `refusal`, `max_tokens`, `max_turns`, `budget` or `no_decision`."""
    turns: int
    usage: Usage
    tool_calls: list[str] = field(default_factory=list)
    refusal_category: str | None = None


def first_message(issue: Issue, all_issues: list[Issue]) -> str:
    """The issue plus pre-computed duplicate candidates, saving the model a search turn."""
    candidates = IssueIndex(all_issues).search(issue, limit=5, exclude=issue.number)
    rows = (
        "\n".join(
            f"- #{m.issue.number} [{m.issue.state}] {m.issue.title} (similarity {m.score:.2f})"
            for m in candidates
        )
        or "- none"
    )
    return (
        f"Triage this new issue.\n\n{render_issue(issue)}\n\n"
        f"Most similar existing issues by text (verify with get_issue before calling a "
        f"duplicate):\n{rows}"
    )


class TriageAgent:
    def __init__(self, llm: LLM, settings: Settings, policy: Policy) -> None:
        self.llm = llm
        self.settings = settings
        self.policy = policy
        self.system = system_prompt(policy)
        self.tools = tool_definitions(policy)

    def run(
        self,
        issue: Issue,
        all_issues: list[Issue],
        workspace: Workspace,
        toolbox: ToolBox | None = None,
    ) -> tuple[AgentResult, ToolBox]:
        box = toolbox or ToolBox(
            issue=issue,
            all_issues=all_issues,
            workspace=workspace,
            policy=self.policy,
            test_timeout_s=self.settings.test_timeout_s,
        )
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": first_message(issue, all_issues)}
        ]
        usage = Usage()
        names: list[str] = []
        for turn in range(1, self.settings.max_turns + 1):
            response = self.llm.complete(self.system, messages, self.tools)
            usage.add(response.usage)
            messages.append({"role": "assistant", "content": response.content})
            if response.stop_reason == "refusal":
                return AgentResult(
                    None, "refusal", turn, usage, names, response.refusal_category
                ), box
            if response.stop_reason == "max_tokens":
                return AgentResult(None, "max_tokens", turn, usage, names), box
            if response.stop_reason == "pause_turn":
                continue
            last_turn = turn == self.settings.max_turns - 1
            if not response.tool_calls:
                messages.append({"role": "user", "content": NUDGE})
                continue
            results: list[dict[str, Any]] = []
            for call in response.tool_calls:
                names.append(call.name)
                outcome = box.execute(call)
                log.info("tool %s -> %s", call.name, "error" if outcome.is_error else "ok")
                if outcome.decision is not None:
                    return AgentResult(outcome.decision, "submitted", turn, usage, names), box
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": call.id,
                        "content": outcome.content,
                        "is_error": outcome.is_error,
                    }
                )
            if last_turn:
                results.append({"type": "text", "text": "This is your last turn. " + NUDGE})
            messages.append({"role": "user", "content": results})
            if self._over_budget(usage):
                return AgentResult(None, "budget", turn, usage, names), box
        return AgentResult(None, "max_turns", self.settings.max_turns, usage, names), box

    def _over_budget(self, usage: Usage) -> bool:
        """Token budget, plus the dollar cap when one is set.

        Only priced responses count towards the dollar cap; a response from an unpriced model is
        still bounded by the token budget.
        """
        if usage.total_input > self.settings.max_input_tokens:
            return True
        cap = self.settings.max_cost_usd
        return cap is not None and usage.cost_usd >= cap
