from pathlib import Path

import pytest

from triage_agent.config import DEFAULT_MODEL, ConfigError, Policy, Settings


def test_settings_defaults() -> None:
    s = Settings.from_env({})
    assert s.model == DEFAULT_MODEL
    assert s.dry_run is True
    assert s.fallbacks is True
    assert s.effort == "high"
    assert s.workspace == Path()


def test_settings_from_env() -> None:
    s = Settings.from_env(
        {
            "GITHUB_TOKEN": "t",
            "GITHUB_REPOSITORY": "o/r",
            "TRIAGE_DRY_RUN": "false",
            "TRIAGE_MAX_TURNS": "3",
            "TRIAGE_EFFORT": "medium",
            "TRIAGE_FALLBACKS": "0",
            "GITHUB_API_URL": "https://ghe.example/api/v3/",
            "GITHUB_WORKSPACE": "/w",
            "TRIAGE_GITHUB_MAX_RETRIES": "0",
            "TRIAGE_GITHUB_MAX_WAIT": "600",
        }
    )
    assert (s.github_max_retries, s.github_max_wait_s) == (0, 600)
    assert (s.github_token, s.repository, s.dry_run, s.max_turns) == ("t", "o/r", False, 3)
    assert s.effort == "medium" and s.fallbacks is False
    assert s.github_api_url == "https://ghe.example/api/v3"
    assert s.workspace == Path("/w")


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"TRIAGE_DRY_RUN": "maybe"}, "TRIAGE_DRY_RUN"),
        ({"TRIAGE_MAX_TURNS": "x"}, "TRIAGE_MAX_TURNS"),
        ({"TRIAGE_MAX_TURNS": "0"}, ">= 1"),
        ({"TRIAGE_EFFORT": "huge"}, "TRIAGE_EFFORT"),
        ({"TRIAGE_MAX_INPUT_TOKENS": "10"}, "TRIAGE_MAX_INPUT_TOKENS"),
        ({"TRIAGE_GITHUB_MAX_RETRIES": "-1"}, "TRIAGE_GITHUB_MAX_RETRIES"),
        ({"TRIAGE_GITHUB_MAX_WAIT": "soon"}, "TRIAGE_GITHUB_MAX_WAIT"),
    ],
)
def test_settings_rejects_bad_values(env: dict[str, str], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        Settings.from_env(env)


def test_policy_defaults_when_file_missing(tmp_path: Path) -> None:
    p = Policy.load(tmp_path)
    assert p.fix.enabled is False
    assert "bug" in p.labels
    assert "priority: p1" in p.allowed_label_set()
    assert {"needs-info", "duplicate"} <= p.allowed_label_set()


def test_policy_loads_yaml(tmp_path: Path) -> None:
    (tmp_path / ".github").mkdir()
    (tmp_path / ".github" / "triage-agent.yml").write_text(
        "labels: [bug, ui]\nduplicate_threshold: 0.9\nfix:\n  enabled: true\n  max_files: 2\n"
    )
    p = Policy.load(tmp_path)
    assert p.labels == ["bug", "ui"]
    assert p.duplicate_threshold == 0.9
    assert p.fix.enabled and p.fix.max_files == 2


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("labels: [bug\n", "not valid YAML"),
        ("- a\n- b\n", "must be a mapping"),
        ("unknown_key: 1\n", "invalid"),
        ("fix:\n  test_command: []\n", "invalid"),
        ("duplicate_threshold: 2\n", "invalid"),
    ],
)
def test_policy_rejects_bad_files(tmp_path: Path, content: str, message: str) -> None:
    (tmp_path / ".github").mkdir()
    (tmp_path / ".github" / "triage-agent.yml").write_text(content)
    with pytest.raises(ConfigError, match=message):
        Policy.load(tmp_path)


def test_empty_policy_file_is_defaults(tmp_path: Path) -> None:
    (tmp_path / ".github").mkdir()
    (tmp_path / ".github" / "triage-agent.yml").write_text("")
    assert Policy.load(tmp_path) == Policy()


@pytest.mark.parametrize(("raw", "want"), [("", None), ("0.5", 0.5), (" 2 ", 2.0)])
def test_max_cost_usd(raw: str, want: float | None) -> None:
    assert Settings.from_env({"TRIAGE_MAX_COST_USD": raw}).max_cost_usd == want


@pytest.mark.parametrize("raw", ["abc", "0", "-1", "inf", "nan"])
def test_max_cost_usd_rejects_bad_values(raw: str) -> None:
    with pytest.raises(ConfigError, match="TRIAGE_MAX_COST_USD"):
        Settings.from_env({"TRIAGE_MAX_COST_USD": raw})
