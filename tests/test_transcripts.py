import json
from pathlib import Path
from typing import Any

import pytest
from conftest import DATASET, FIXTURE_REPO, HIDDEN_TESTS, SLUG_NEW, SLUG_OLD
from test_evals import oracle

from triage_agent.agent import TriageAgent
from triage_agent.cli import main
from triage_agent.config import Policy, Settings
from triage_agent.evals import Case, RunOutput, load_dataset, run_eval
from triage_agent.llm import LLMResponse, ScriptedLLM, text_reply, tool_use
from triage_agent.models import FileEdit, Issue, ProposedFix, Usage
from triage_agent.transcripts import (
    RecordingLLM,
    ReplayError,
    ReplayLLM,
    load_records,
    record_to_response,
    request_digest,
    response_to_record,
    to_jsonable,
    transcript_path,
)
from triage_agent.workspace import Workspace

SYSTEM = "sys"
TOOLS: list[dict[str, Any]] = [{"name": "t"}]


def submission(case: Case) -> LLMResponse:
    decision = oracle(case)
    if case.issue.number == 101:
        decision = decision.model_copy(
            update={
                "fix": ProposedFix(
                    summary="collapse runs of separators",
                    edits=[FileEdit(path="src/textkit/slug.py", old=SLUG_OLD, new=SLUG_NEW)],
                )
            }
        )
    payload = json.loads(decision.model_dump_json())
    return tool_use("submit_triage", payload, call_id="toolu_submit")


def scripted_for(case: Case) -> list[LLMResponse]:
    read = tool_use(
        "read_file",
        {"path": "src/textkit/slug.py", "start_line": None, "end_line": None},
        call_id="toolu_read",
    )
    return [read, submission(case)]


def test_digest_ignores_temp_paths_and_timings() -> None:
    a = [{"role": "user", "content": "1 passed in 0.03s at /tmp/triage-tests-abc123/repo"}]
    b = [{"role": "user", "content": "1 passed in 1.71s at /tmp/triage-tests-zz9/repo"}]
    c = [{"role": "user", "content": "1 failed in 0.03s at /tmp/triage-tests-abc123/repo"}]
    assert request_digest(SYSTEM, a, TOOLS) == request_digest(SYSTEM, b, TOOLS)
    assert request_digest(SYSTEM, a, TOOLS) != request_digest(SYSTEM, c, TOOLS)
    assert request_digest(SYSTEM, a, TOOLS) != request_digest("other", a, TOOLS)


def test_to_jsonable_dumps_sdk_models() -> None:
    from anthropic.types.beta import BetaTextBlock

    block = BetaTextBlock(type="text", text="hi", citations=None)
    assert to_jsonable([block, ("x", {"k": block})]) == [
        {"type": "text", "text": "hi"},
        ["x", {"k": {"type": "text", "text": "hi"}}],
    ]


def test_record_round_trip() -> None:
    response = tool_use("get_issue", {"number": 3}, call_id="toolu_1", text="checking")
    response.usage = Usage(input_tokens=5, output_tokens=2, cost_usd=0.5)
    response.model = "claude-opus-5-5"
    back = record_to_response(response_to_record(response, "d"))
    assert back.tool_calls == response.tool_calls and back.text == "checking"
    assert back.usage == response.usage and back.model == "claude-opus-5-5"
    with pytest.raises(ReplayError, match="version"):
        record_to_response({**response_to_record(response, "d"), "v": 99})


def test_recording_then_replay_serves_the_same_responses(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    rec = RecordingLLM(ScriptedLLM([text_reply("a"), text_reply("b")]), path)
    m1: list[dict[str, Any]] = [{"role": "user", "content": "one"}]
    reply_a = {"role": "assistant", "content": [{"type": "text", "text": "a"}]}
    m2: list[dict[str, Any]] = [*m1, reply_a]
    assert rec.complete(SYSTEM, m1, TOOLS).text == "a"
    assert rec.complete(SYSTEM, m2, TOOLS).text == "b"
    assert len(load_records(path)) == 2

    replay = ReplayLLM.from_file(path, strict=True)
    assert replay.complete(SYSTEM, m1, TOOLS).text == "a"
    assert replay.complete(SYSTEM, m2, TOOLS).text == "b"
    assert replay.mismatches == 0 and replay.remaining == 0
    with pytest.raises(ReplayError, match="exhausted"):
        replay.complete(SYSTEM, m2, TOOLS)


def test_replay_detects_divergence(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    RecordingLLM(ScriptedLLM([text_reply("a")]), path).complete(
        SYSTEM, [{"role": "user", "content": "one"}], TOOLS
    )
    changed = [{"role": "user", "content": "two"}]
    lenient = ReplayLLM.from_file(path)
    assert lenient.complete(SYSTEM, changed, TOOLS).text == "a"
    assert lenient.mismatches == 1
    with pytest.raises(ReplayError, match="differs"):
        ReplayLLM.from_file(path, strict=True).complete(SYSTEM, changed, TOOLS)


def test_bad_transcripts(tmp_path: Path) -> None:
    with pytest.raises(ReplayError, match="no transcript"):
        load_records(tmp_path / "missing.jsonl")
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"v": 1}\n\nnot json\n')
    with pytest.raises(ReplayError, match=r"bad\.jsonl:3"):
        load_records(bad)


def record_eval(directory: Path) -> dict[str, Any]:
    """Run the scripted agent over the whole dataset, recording every conversation."""
    ds = load_dataset(DATASET)
    policy = Policy.load(FIXTURE_REPO)
    settings = Settings(workspace=FIXTURE_REPO)
    by_number = {c.issue.number: c for c in ds.cases}

    def agent(issue: Issue, history: list[Issue], ws: Workspace) -> RunOutput:
        llm = RecordingLLM(
            ScriptedLLM(scripted_for(by_number[issue.number])),
            transcript_path(directory, issue.number),
        )
        result, box = TriageAgent(llm, settings, policy).run(issue, history, ws)
        return RunOutput(result.decision, box, result.stop, result.turns, result.usage)

    return run_eval("recorded", agent, ds, FIXTURE_REPO, HIDDEN_TESTS).metrics()


def test_cli_replay_reproduces_the_recorded_eval(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    transcripts = tmp_path / "transcripts"
    recorded = record_eval(transcripts)
    assert recorded["fix_recall"] == round(1 / 10, 3) and recorded["kind_accuracy"] == 1.0
    out = tmp_path / "replay.json"
    code = main(
        [
            "eval",
            "--agent",
            "replay",
            "--replay",
            str(transcripts),
            "--strict-replay",
            "--json",
            str(out),
            "--dataset",
            str(DATASET),
            "--repo",
            str(FIXTURE_REPO),
            "--hidden-tests",
            str(HIDDEN_TESTS),
        ]
    )
    assert code == 0
    [report] = json.loads(out.read_text())
    assert report["metrics"] == recorded
    assert report["metrics"]["replay_mismatches"] == 0
    assert "Cost per issue" in capsys.readouterr().out


def test_cli_replay_flags_missing_and_diverged_transcripts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    transcripts = tmp_path / "transcripts"
    record_eval(transcripts)
    transcript_path(transcripts, 101).unlink()
    # Rewrite one recorded request digest so that case no longer matches its recording.
    path = transcript_path(transcripts, 102)
    records = load_records(path)
    records[0]["request"] = "0" * 16
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    args = ["eval", "--agent", "replay", "--replay", str(transcripts), "--json"]
    out = tmp_path / "r.json"
    assert main([*args, str(out)]) == 0
    [report] = json.loads(out.read_text())
    stops = {c["number"]: c["stop"] for c in report["cases"]}
    assert stops[101] == "replay_error" and stops[102] == "submitted"
    assert report["metrics"]["replay_mismatches"] == 2
    assert "not a faithful replay" in capsys.readouterr().out
    assert main([*args, str(out), "--strict-replay"]) == 1


def test_replay_agent_needs_a_directory(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["eval", "--agent", "replay"]) == 1
    assert "--replay DIR" in capsys.readouterr().err
