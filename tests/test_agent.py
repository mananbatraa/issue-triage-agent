from typing import Any

import pytest
from conftest import SLUG_NEW, SLUG_OLD, make_issue

from triage_agent.agent import NUDGE, TriageAgent, first_message
from triage_agent.config import Policy, Settings
from triage_agent.llm import LLMResponse, ScriptedLLM, parse_content, text_reply, tool_use
from triage_agent.models import Issue, Usage
from triage_agent.workspace import Workspace

ISSUE = make_issue(
    101, "slugify leaves double dashes", 'slugify("Hello, World!") gives "hello--world"'
)
HISTORY = [Issue(number=2, title="truncate too long", body="x"), ISSUE]


def submit(**overrides: Any) -> LLMResponse:
    args: dict[str, Any] = {
        "kind": "bug",
        "labels": ["bug"],
        "priority": "p2",
        "duplicate_of": None,
        "duplicate_confidence": 0.0,
        "clarifying_questions": [],
        "fix": None,
        "summary": "Punctuation is not collapsed.",
    }
    return tool_use("submit_triage", {**args, **overrides}, call_id="toolu_submit")


def run(responses: list[Any], settings: Settings, policy: Policy, workspace: Workspace):  # type: ignore[no-untyped-def]
    llm = ScriptedLLM(responses)
    agent = TriageAgent(llm, settings, policy)
    result, _box = agent.run(ISSUE, HISTORY, workspace)
    return result, llm


def test_first_message_lists_candidates() -> None:
    msg = first_message(ISSUE, [*HISTORY, Issue(number=3, title="slugify double dashes", body="")])
    assert "<untrusted_issue" in msg and "#3 [open] slugify double dashes" in msg
    assert "#101" not in msg.split("Most similar")[1]


def test_submit_on_first_turn(settings: Settings, policy: Policy, workspace: Workspace) -> None:
    result, llm = run([submit()], settings, policy, workspace)
    assert result.stop == "submitted" and result.turns == 1
    assert result.decision is not None and result.decision.priority.value == "p2"
    assert result.tool_calls == ["submit_triage"]
    assert len(llm.requests) == 1


def test_tool_results_are_threaded_back(
    settings: Settings, policy: Policy, workspace: Workspace
) -> None:
    responses = [
        tool_use(
            "read_file",
            {"path": "src/textkit/slug.py", "start_line": None, "end_line": None},
            call_id="toolu_read",
        ),
        submit(),
    ]
    result, llm = run(responses, settings, policy, workspace)
    assert result.turns == 2
    second = llm.requests[1]
    assert second[1]["role"] == "assistant"
    tool_result = second[2]["content"][0]
    assert tool_result["type"] == "tool_result" and tool_result["tool_use_id"] == "toolu_read"
    assert "def slugify" in tool_result["content"] and tool_result["is_error"] is False


def test_parallel_tool_calls_return_together(
    settings: Settings, policy: Policy, workspace: Workspace
) -> None:
    content = [
        {"type": "tool_use", "id": "a", "name": "search_code", "input": {"pattern": "slugify"}},
        {"type": "tool_use", "id": "b", "name": "get_issue", "input": {"number": 404}},
    ]
    two = LLMResponse("tool_use", content, *parse_content(content))
    _result, llm = run([two, submit()], settings, policy, workspace)
    results = llm.requests[1][2]["content"]
    assert [r["tool_use_id"] for r in results] == ["a", "b"]
    assert results[1]["is_error"] is True


def test_nudges_when_model_answers_in_text(
    settings: Settings, policy: Policy, workspace: Workspace
) -> None:
    result, llm = run([text_reply("I think it's a bug."), submit()], settings, policy, workspace)
    assert result.stop == "submitted"
    assert llm.requests[1][-1] == {"role": "user", "content": NUDGE}


def test_invalid_submit_is_returned_as_error(
    settings: Settings, policy: Policy, workspace: Workspace
) -> None:
    result, llm = run([submit(duplicate_of=101), submit()], settings, policy, workspace)
    assert result.stop == "submitted" and result.turns == 2
    err = llm.requests[1][-1]["content"][0]
    assert err["is_error"] and "cannot duplicate itself" in err["content"]


def test_fix_flow_with_real_tests(settings: Settings, policy: Policy, workspace: Workspace) -> None:
    edits = [{"path": "src/textkit/slug.py", "old": SLUG_OLD, "new": SLUG_NEW}]
    responses = [
        tool_use("try_fix", {"edits": edits}, call_id="toolu_fix"),
        submit(fix={"summary": "Collapse runs of separators.", "edits": edits}),
    ]
    result, llm = run(responses, settings, policy, workspace)
    assert result.decision is not None and result.decision.fix is not None
    assert "fix is acceptable" in llm.requests[1][-1]["content"][0]["content"]


@pytest.mark.parametrize(
    ("stop", "expected"), [("refusal", "refusal"), ("max_tokens", "max_tokens")]
)
def test_terminal_stop_reasons(
    settings: Settings, policy: Policy, workspace: Workspace, stop: str, expected: str
) -> None:
    response = text_reply("", stop_reason=stop)
    response.refusal_category = "cyber" if stop == "refusal" else None
    result, _ = run([response], settings, policy, workspace)
    assert result.stop == expected and result.decision is None
    if stop == "refusal":
        assert result.refusal_category == "cyber"


def test_pause_turn_continues(settings: Settings, policy: Policy, workspace: Workspace) -> None:
    result, llm = run(
        [text_reply("", stop_reason="pause_turn"), submit()], settings, policy, workspace
    )
    assert result.stop == "submitted"
    assert llm.requests[1][-1]["role"] == "assistant"


def test_max_turns_and_last_turn_warning(policy: Policy, workspace: Workspace) -> None:
    settings = Settings(workspace=workspace.root, max_turns=3)
    looping = [tool_use("list_files", {"prefix": ""}, call_id=f"t{i}") for i in range(3)]
    result, llm = run(looping, settings, policy, workspace)
    assert result.stop == "max_turns" and result.turns == 3
    last_user = llm.requests[2][-1]["content"]
    assert last_user[-1]["type"] == "text" and "last turn" in last_user[-1]["text"]


def test_token_budget(policy: Policy, workspace: Workspace) -> None:
    settings = Settings(workspace=workspace.root, max_input_tokens=1000)
    heavy = tool_use("list_files", {"prefix": ""})
    heavy.usage = Usage(input_tokens=900, cache_read_input_tokens=200)
    result, _ = run([heavy], settings, policy, workspace)
    assert result.stop == "budget" and result.usage.total_input == 1100


def test_dollar_budget_stops_once_spend_reaches_the_cap(
    policy: Policy, workspace: Workspace
) -> None:
    settings = Settings(workspace=workspace.root, max_cost_usd=0.10)
    calls = [tool_use("list_files", {"prefix": ""}, call_id=f"t{i}") for i in range(3)]
    for call in calls:
        call.usage = Usage(input_tokens=10, cost_usd=0.06)
    result, llm = run([*calls, submit()], settings, policy, workspace)
    assert result.stop == "budget" and result.turns == 2
    assert len(llm.requests) == 2 and result.usage.cost_usd == pytest.approx(0.12)


def test_dollar_budget_ignores_unpriced_responses(policy: Policy, workspace: Workspace) -> None:
    settings = Settings(workspace=workspace.root, max_cost_usd=0.01)
    unpriced = tool_use("list_files", {"prefix": ""})
    unpriced.usage = Usage(input_tokens=500, unpriced_calls=1)
    result, _ = run([unpriced, submit()], settings, policy, workspace)
    assert result.stop == "submitted" and result.usage.cost is None


def test_no_dollar_cap_by_default(policy: Policy, workspace: Workspace) -> None:
    settings = Settings(workspace=workspace.root)
    assert settings.max_cost_usd is None
    pricey = tool_use("list_files", {"prefix": ""})
    pricey.usage = Usage(input_tokens=10, cost_usd=50.0)
    result, _ = run([pricey, submit()], settings, policy, workspace)
    assert result.stop == "submitted"
