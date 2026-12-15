from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from triage_agent.config import FixPolicy, Policy, Settings
from triage_agent.models import Issue
from triage_agent.workspace import Workspace

ROOT = Path(__file__).resolve().parent.parent
FIXTURE_REPO = ROOT / "evals" / "fixture_repo"
HIDDEN_TESTS = ROOT / "evals" / "hidden_tests"
DATASET = ROOT / "evals" / "dataset.yml"


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    target = tmp_path / "repo"
    shutil.copytree(FIXTURE_REPO, target, ignore=shutil.ignore_patterns("__pycache__"))
    return target


@pytest.fixture
def policy(repo: Path) -> Policy:
    return Policy.load(repo)


@pytest.fixture
def workspace(repo: Path, policy: Policy) -> Workspace:
    return Workspace(repo, policy)


@pytest.fixture
def settings(repo: Path) -> Settings:
    return Settings(workspace=repo, dry_run=False, max_turns=6, test_timeout_s=60)


@pytest.fixture
def fix_policy() -> FixPolicy:
    return FixPolicy(
        enabled=True, allowed_paths=["src/**", "tests/**"], max_files=2, max_changed_lines=10
    )


def make_issue(
    number: int = 1, title: str = "Something broke", body: str = "details", **kw: object
) -> Issue:
    return Issue(number=number, title=title, body=body, **kw)  # type: ignore[arg-type]


SLUG_OLD = 'return re.sub(r"[^a-z0-9]", "-", lowered).strip("-")'
SLUG_NEW = 'return re.sub(r"[^a-z0-9]+", "-", lowered).strip("-")'
