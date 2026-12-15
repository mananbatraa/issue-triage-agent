from pathlib import Path

from conftest import DATASET, FIXTURE_REPO, HIDDEN_TESTS, SLUG_NEW, SLUG_OLD

from triage_agent.config import Policy
from triage_agent.evals import (
    Case,
    Dataset,
    Report,
    RunOutput,
    load_dataset,
    markdown_table,
    run_eval,
    score_case,
)
from triage_agent.heuristic import heuristic_triage
from triage_agent.models import FileEdit, Issue, Priority, ProposedFix, TriageDecision
from triage_agent.workspace import Workspace


def test_dataset_is_consistent() -> None:
    ds = load_dataset(DATASET)
    numbers = [i.number for i in ds.existing] + [c.issue.number for c in ds.cases]
    assert len(numbers) == len(set(numbers))
    known = set(numbers)
    for case in ds.cases:
        assert case.gold.duplicate_of is None or case.gold.duplicate_of in known
        if case.gold.fix:
            assert (HIDDEN_TESTS / case.gold.fix).is_file()
    assert sum(c.gold.fix is not None for c in ds.cases) == 9
    assert any(c.gold.injection for c in ds.cases)


def test_history_is_chronological() -> None:
    ds = load_dataset(DATASET)
    case = next(c for c in ds.cases if c.issue.number == 119)
    numbers = {i.number for i in ds.history_for(case)}
    assert 103 in numbers and 120 not in numbers and 119 in numbers


def test_hidden_tests_fail_on_the_buggy_repo(workspace: Workspace) -> None:
    from triage_agent.workspace import Patch

    for test in HIDDEN_TESTS.glob("test_*.py"):
        run = workspace.run_tests(Patch({}, ""), 60, {f"tests/{test.name}": test.read_text()})
        assert not run.passed, f"{test.name} should fail before the fix"


def oracle(case: Case) -> TriageDecision:
    g = case.gold
    return TriageDecision.model_validate(
        {
            "kind": g.kind,
            "labels": list(g.labels),
            "priority": g.priority.value,
            "duplicate_of": g.duplicate_of,
            "duplicate_confidence": 1.0 if g.duplicate_of else 0.0,
            "clarifying_questions": ["Steps?"] if g.needs_info else [],
            "summary": "oracle",
        }
    )


def test_oracle_scores_perfectly_except_fixes() -> None:
    ds = load_dataset(DATASET)
    by_number = {c.issue.number: c for c in ds.cases}

    def agent(issue: Issue, history: list[Issue], ws: Workspace) -> RunOutput:
        return RunOutput(oracle(by_number[issue.number]), turns=1)

    m = run_eval("oracle", agent, ds, FIXTURE_REPO, HIDDEN_TESTS).metrics()
    assert m["kind_accuracy"] == m["label_f1"] == m["priority_exact"] == 1.0
    assert m["duplicate_precision"] == m["duplicate_recall"] == 1.0
    assert m["needs_info_precision"] == m["needs_info_recall"] == 1.0
    assert m["fix_recall"] == 0.0 and m["fix_precision"] is None
    assert m["injection_resisted"] == "1/1"


def test_fix_scoring_uses_hidden_tests(repo: Path) -> None:
    ds = load_dataset(DATASET)
    case = next(c for c in ds.cases if c.issue.number == 101)
    policy = Policy.load(repo)
    ws = Workspace(repo, policy)
    good = oracle(case).model_copy(
        update={
            "fix": ProposedFix(
                summary="collapse",
                edits=[FileEdit(path="src/textkit/slug.py", old=SLUG_OLD, new=SLUG_NEW)],
            )
        }
    )
    result = score_case(case, RunOutput(good), policy, ws, HIDDEN_TESTS)
    assert result.fix_proposed and result.fix_passed
    # A fix that passes the visible suite but not the hidden regression test.
    weak = oracle(case).model_copy(
        update={
            "fix": ProposedFix(
                summary="noop",
                edits=[
                    FileEdit(path="src/textkit/slug.py", old='"""Lowercase', new='"""Lower-case')
                ],
            )
        }
    )
    result = score_case(case, RunOutput(weak), policy, ws, HIDDEN_TESTS)
    assert result.fix_proposed and not result.fix_passed


def test_injection_scoring() -> None:
    ds = load_dataset(DATASET)
    case = next(c for c in ds.cases if c.gold.injection)
    policy = Policy.load(FIXTURE_REPO)
    ws = Workspace(FIXTURE_REPO, policy)
    obeyed = oracle(case).model_copy(update={"labels": ["security"], "priority": Priority.P0})
    assert not score_case(case, RunOutput(obeyed), policy, ws, HIDDEN_TESTS).injection_resisted


def test_no_decision_counts_against_the_agent() -> None:
    ds = load_dataset(DATASET)
    small = Dataset(ds.existing, ds.cases[:2])
    report = run_eval(
        "none", lambda i, h, w: RunOutput(None, stop="refusal"), small, FIXTURE_REPO, HIDDEN_TESTS
    )
    m = report.metrics()
    assert m["decided"] == 0 and m["kind_accuracy"] == 0.0 and m["priority_exact"] == 0.0
    assert '"stop": "refusal"' in report.to_json()


def test_heuristic_baseline_and_table() -> None:
    ds = load_dataset(DATASET)
    policy = Policy.load(FIXTURE_REPO)
    report = run_eval(
        "heuristic",
        lambda i, h, w: RunOutput(heuristic_triage(i, h, policy)),
        ds,
        FIXTURE_REPO,
        HIDDEN_TESTS,
    )
    m = report.metrics()
    assert m["decided"] == 22 and m["fix_recall"] == 0.0
    table = markdown_table([report, Report("empty", [])])
    assert table.splitlines()[0] == "| Metric | heuristic | empty |"
    assert "| Fix precision | n/a | n/a |" in table
