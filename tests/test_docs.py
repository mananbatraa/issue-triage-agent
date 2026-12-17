"""README drift tests: numbers and tables in the README must match the code and the data."""

from __future__ import annotations

import re

import yaml
from conftest import DATASET, FIXTURE_REPO, HIDDEN_TESTS, ROOT

from triage_agent.config import Policy
from triage_agent.evals import RunOutput, load_dataset, markdown_table, run_eval
from triage_agent.heuristic import heuristic_triage
from triage_agent.models import Issue
from triage_agent.workspace import Workspace

README = (ROOT / "README.md").read_text(encoding="utf-8")


def _section(title: str) -> str:
    start = README.index(title)
    end = README.find("\n#", start + len(title))
    return README[start : end if end != -1 else None]


def test_heuristic_eval_table_matches_a_fresh_run() -> None:
    policy = Policy.load(FIXTURE_REPO)

    def heuristic(issue: Issue, history: list[Issue], _ws: Workspace) -> RunOutput:
        return RunOutput(heuristic_triage(issue, history, policy), turns=0)

    dataset = load_dataset(DATASET)
    report = run_eval("heuristic", heuristic, dataset, FIXTURE_REPO, HIDDEN_TESTS)
    table = markdown_table([report])
    assert table in README, f"README eval table is stale; current run:\n{table}"


def test_dataset_counts_in_readme() -> None:
    dataset = load_dataset(DATASET)
    fixable = sum(1 for c in dataset.cases if c.gold.fix)
    seeded = len(list(HIDDEN_TESTS.glob("test_*.py")))
    words = {5: "five", 6: "six", 7: "seven", 8: "eight"}
    section = _section("## Evaluation")
    assert f"its issue\nhistory ({len(dataset.existing)} issues)" in section
    assert f"{len(dataset.cases)} new issues" in section
    assert f"for {fixable} bug reports" in section
    assert f"{words.get(seeded, str(seeded))} seeded bugs" in section


def test_every_action_input_is_in_the_inputs_table() -> None:
    action = yaml.safe_load((ROOT / "action.yml").read_text(encoding="utf-8"))
    table = _section("### Action inputs")
    rows = {
        name: row
        for row in table.splitlines()
        if row.startswith("| `")
        for name in re.findall(r"`([a-z-]+)`", row.split("|")[1])
    }
    for name, spec in action["inputs"].items():
        assert name in rows, f"action input {name} missing from README"
        default = spec.get("default")
        if default and not str(default).startswith("${{"):
            assert f"`{default}`" in rows[name] or f'`"{default}"`' in rows[name], (
                f"README default for {name} differs from action.yml ({default!r})"
            )
    for name in rows:
        assert name in action["inputs"], f"README lists unknown action input {name}"


def test_module_map_lists_every_module() -> None:
    package = ROOT / "src" / "triage_agent"
    listing = _section("## Development")
    for path in sorted(package.glob("*.py")):
        if path.name == "__init__.py":
            continue
        assert re.search(rf"\b{re.escape(path.name)}\b", listing), f"{path.name} not in README"


def test_readme_does_not_pin_a_stale_test_count() -> None:
    # Counts in prose go stale every run; PROGRESS.md records them instead.
    assert not re.search(r"pytest\s+#\s*\d+ tests", README)
