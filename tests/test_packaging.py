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
    help_text = build_parser()._subparsers._group_actions[0].choices["run"].format_help()  # type: ignore[union-attr,index]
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


def test_every_env_var_is_documented() -> None:
    import re

    source = (ROOT / "src" / "triage_agent" / "config.py").read_text()
    names = set(re.findall(r'"((?:TRIAGE|GITHUB)_[A-Z_]+)"', source))
    assert "TRIAGE_GITHUB_MAX_WAIT" in names
    readme = (ROOT / "README.md").read_text()
    example = (ROOT / ".env.example").read_text()
    for name in sorted(names):
        assert f"`{name}`" in readme or name in readme, f"{name} missing from README"
        assert name in example, f"{name} missing from .env.example"


def test_eval_job_replays_committed_transcripts() -> None:
    steps = load(ROOT / ".github" / "workflows" / "ci.yml")["jobs"]["eval"]["steps"]
    runs = "\n".join(str(step.get("run", "")) for step in steps)
    assert "--record eval-results/transcripts" in runs
    assert "--agent replay --replay evals/transcripts --strict-replay" in runs


def test_package_ships_py_typed_marker() -> None:
    # Without it, mypy treats triage_agent as untyped for anyone importing it (tests included).
    assert (ROOT / "src" / "triage_agent" / "py.typed").is_file()
