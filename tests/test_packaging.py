"""Static checks on the Action manifest and workflows, so YAML mistakes fail locally."""

from pathlib import Path

import yaml
from conftest import ROOT

from triage_agent.cli import build_parser


def load(path: Path) -> dict:  # type: ignore[type-arg]
    data = yaml.safe_load(path.read_text())
    assert isinstance(data, dict), path
    return data


def test_action_manifest() -> None:
    action = load(ROOT / "action.yml")
    assert action["runs"]["using"] == "composite"
    inputs = action["inputs"]
    assert inputs["dry-run"]["default"] == "true"
    script = action["runs"]["steps"][-1]["run"]
    for name in inputs:
        if name not in ("anthropic-api-key", "github-token"):
            assert f"inputs.{name}" in str(action["runs"]["steps"][-1]["env"]), name
    assert "triage-agent" in script


def test_action_flags_exist_in_cli() -> None:
    help_text = build_parser()._subparsers._group_actions[0].choices["run"].format_help()  # type: ignore[union-attr]
    for flag in ("--agent", "--event", "--event-name", "--issue"):
        assert flag in help_text


def test_workflows_parse() -> None:
    for path in (ROOT / ".github" / "workflows").glob("*.yml"):
        workflow = load(path)
        assert workflow["jobs"], path


def test_dogfood_workflow_is_dry_run() -> None:
    workflow = load(ROOT / ".github" / "workflows" / "triage.yml")
    step = workflow["jobs"]["triage"]["steps"][-1]
    assert step["uses"] == "./" and step["with"]["dry-run"] == "true"
