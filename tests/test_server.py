import json
import shutil
import socket
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx2 as httpx
import pytest
from conftest import FIXTURE_REPO
from test_github_app import NOW, PRIVATE_PEM, iso, make_tarball

from triage_agent.config import ConfigError, Settings
from triage_agent.fake_github import FakeGitHub
from triage_agent.github import GitHub, GitHubError, RestGitHub
from triage_agent.github_app import InstallationTokens, download_repository
from triage_agent.models import Issue
from triage_agent.server import (
    AppTriage,
    Dispatcher,
    Job,
    Submitted,
    WebhookServer,
    route,
    sign,
    verify_signature,
)

SECRET = "s3cret"


def payload(
    action: str = "opened",
    number: int = 4,
    sender: dict[str, Any] | None = None,
    installation: int | None = 7,
    **issue: Any,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "action": action,
        "issue": {"number": number, "user": {"login": "ann"}, "labels": [], **issue},
        "repository": {"full_name": "o/r"},
        "sender": sender or {"login": "ann", "type": "User"},
    }
    if installation is not None:
        body["installation"] = {"id": installation}
    return body


def job(number: int = 4, delivery: str = "d1", repo: str = "o/r") -> Job:
    found, why = route(
        "issues", {**payload(number=number), "repository": {"full_name": repo}}, delivery
    )
    assert found is not None, why
    return found


# --- signatures ---------------------------------------------------------------------------


def test_signature_round_trip() -> None:
    body = b'{"zen": "Keep it logically awesome."}'
    header = sign(SECRET, body)
    assert header.startswith("sha256=") and len(header) == 7 + 64
    assert verify_signature(SECRET, body, header)


@pytest.mark.parametrize(
    "header",
    [None, "", "sha1=abc", sign("other", b"{}"), sign(SECRET, b"{} "), "sha256=" + "0" * 64],
)
def test_signature_rejects(header: str | None) -> None:
    assert not verify_signature(SECRET, b"{}", header)


# --- routing ------------------------------------------------------------------------------


def test_route_issue_opened() -> None:
    found, why = route("issues", payload(), "abc")
    assert found == Job("abc", "issues", "o/r", 7, 4, "issues.opened", {})
    assert found.key == ("o/r", 4)
    assert why == "issues.opened"


@pytest.mark.parametrize(
    ("event", "body", "reason"),
    [
        ("ping", {"zen": "hi"}, "pong"),
        ("push", payload(), "not handled"),
        ("issues", payload(sender={"login": "triage-agent[bot]", "type": "Bot"}), "bot"),
        ("issues", payload(sender={"login": "renovate[bot]"}), "bot"),
        ("issues", payload("closed"), "not triaged"),
        ("issues", payload(pull_request={}), "pull request"),
        ("issues", payload(installation=None), "no installation"),
        ("issue_comment", {**payload("created"), "comment": {"user": {"login": "bob"}}}, "author"),
    ],
)
def test_route_ignores(event: str, body: dict[str, Any], reason: str) -> None:
    found, why = route(event, body)
    assert found is None
    assert reason in why


def test_route_author_comment_waits_for_policy_check() -> None:
    # The needs-info label name lives in the repo's policy, so routing can't check it yet.
    body = {**payload("created"), "comment": {"user": {"login": "ann"}}}
    found, _ = route("issue_comment", body, "d")
    assert found is not None and found.event_name == "issue_comment"


# --- dispatcher ---------------------------------------------------------------------------


def wait_for(cond: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met in time")
        time.sleep(0.01)


def test_dispatcher_dedupes_coalesces_and_applies_backpressure() -> None:
    d = Dispatcher(lambda _job: None, workers=1, queue_size=2)  # not started: jobs stay queued
    assert d.submit(job(4, "d1")) is Submitted.QUEUED
    assert d.submit(job(4, "d1")) is Submitted.DUPLICATE  # GitHub redelivery
    assert d.submit(job(4, "d2")) is Submitted.COALESCED  # same issue still queued
    assert d.submit(job(4, "d2")) is Submitted.DUPLICATE
    assert d.submit(job(4, "x", repo="O/R")) is Submitted.COALESCED  # repo names are case-blind
    assert d.submit(job(5, "d3")) is Submitted.QUEUED
    assert d.submit(job(6, "d4")) is Submitted.FULL
    # A rejected delivery is not remembered, so GitHub's redelivery can still get in.
    d.start()
    wait_for(lambda: d.stats()["processed"] == 2)
    assert d.submit(job(6, "d4")) is Submitted.QUEUED
    assert d.stop(5)
    stats = d.stats()
    assert stats["queued"] == 3 and stats["coalesced"] == 2 and stats["duplicates"] == 2
    assert stats["rejected"] == 1 and stats["processed"] == 3 and stats["queue_depth"] == 0


def test_dispatcher_survives_failures() -> None:
    def process(j: Job) -> None:
        if j.issue_number == 1:
            raise RuntimeError("boom")

    d = Dispatcher(process, workers=1)
    d.start()
    d.submit(job(1, "a"))
    d.submit(job(2, "b"))
    assert d.stop(5)
    assert d.stats()["failed"] == 1 and d.stats()["processed"] == 1


def test_dispatcher_never_runs_one_issue_concurrently() -> None:
    lock = threading.Lock()
    running: dict[int, int] = {}
    overlap: list[int] = []
    order: list[str] = []

    def process(j: Job) -> None:
        with lock:
            running[j.issue_number] = running.get(j.issue_number, 0) + 1
            if running[j.issue_number] > 1:
                overlap.append(j.issue_number)
            order.append(j.delivery)
        time.sleep(0.05)
        with lock:
            running[j.issue_number] -= 1

    d = Dispatcher(process, workers=4)
    d.start()
    d.submit(job(4, "first"))
    wait_for(lambda: d.stats()["in_flight"] == 1)
    # Issue #4 is running, not pending: a new event queues a fresh run (it may carry an
    # answer to the bot's questions), which must wait for the first run to finish.
    assert d.submit(job(4, "second")) is Submitted.QUEUED
    d.submit(job(5, "other"))
    assert d.stop(5)
    assert overlap == []
    assert order.index("first") < order.index("second")
    assert d.stats()["processed"] == 3


def test_dispatcher_refuses_after_stop() -> None:
    d = Dispatcher(lambda _j: None, workers=1)
    d.start()
    assert d.stop(5)
    assert d.submit(job(9, "late")) is Submitted.FULL


# --- AppTriage ----------------------------------------------------------------------------


class FakeTokens(InstallationTokens):
    def __init__(self) -> None:
        self.minted: list[int] = []
        self.invalidated: list[int] = []

    def token(self, installation_id: int) -> str:
        self.minted.append(installation_id)
        return f"ghs_{installation_id}"

    def invalidate(self, installation_id: int) -> None:
        self.invalidated.append(installation_id)


def copy_fixture(_repo: str, _token: str, dest: Path) -> int:
    shutil.copytree(FIXTURE_REPO, dest, ignore=shutil.ignore_patterns("__pycache__"))
    return 1


BUG = Issue(
    number=4,
    title="slugify crash on empty string",
    body="Calling slugify('') raises IndexError. Steps: run `slugify('')`. Expected ''.",
    author="ann",
)


def app_triage(gh: GitHub, **settings: Any) -> tuple[AppTriage, FakeTokens, list[tuple[str, str]]]:
    tokens = FakeTokens()
    made: list[tuple[str, str]] = []

    def factory(repo: str, token: str) -> GitHub:
        made.append((repo, token))
        return gh

    app = AppTriage(
        Settings(dry_run=False, **settings),
        tokens,
        "heuristic",
        github_factory=factory,
        downloader=copy_fixture,
    )
    return app, tokens, made


def test_app_triage_labels_issue_with_installation_token() -> None:
    gh = FakeGitHub.with_issues([BUG])
    app, tokens, made = app_triage(gh)
    report = app(job(4))
    assert tokens.minted == [7]
    assert made == [("o/r", "ghs_7")]
    assert "bug" in gh.issues[4].labels
    assert "#4" in report and app.reports == [report]


def test_app_triage_rechecks_event_with_repository_policy() -> None:
    gh = FakeGitHub.with_issues([BUG])
    app, _, made = app_triage(gh)
    body = {**payload("created"), "comment": {"user": {"login": "ann"}}}
    found, _ = route("issue_comment", body, "c1")
    assert found is not None
    report = app(found)
    assert "Nothing to triage" in report and "not waiting" in report
    assert made == []  # no GitHub client, no API calls


def test_app_triage_invalidates_rejected_token() -> None:
    class Revoked(FakeGitHub):
        def get_issue(self, number: int) -> Issue:
            raise GitHubError("Bad credentials", 401)

    app, tokens, _ = app_triage(Revoked.with_issues([BUG]))
    with pytest.raises(GitHubError):
        app(job(4))
    assert tokens.invalidated == [7]


def test_app_triage_dry_run_writes_nothing() -> None:
    gh = FakeGitHub.with_issues([BUG])
    app, _, _ = app_triage(gh)
    app.settings = app.settings.model_copy(update={"dry_run": True})
    app(job(4))
    assert gh.issues[4].labels == ()


# --- HTTP server --------------------------------------------------------------------------


@pytest.fixture
def server_for() -> Iterator[Callable[[Dispatcher], str]]:
    servers: list[tuple[WebhookServer, threading.Thread]] = []

    def start(dispatcher: Dispatcher) -> str:
        srv = WebhookServer(("127.0.0.1", 0), SECRET, dispatcher)
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        servers.append((srv, thread))
        host, port = srv.server_address[:2]
        return f"http://{host!s}:{port}"

    yield start
    for srv, thread in servers:
        srv.shutdown()
        srv.server_close()
        thread.join(5)


def post(
    url: str, event: str, body: Any, secret: str = SECRET, delivery: str = "d-1"
) -> httpx.Response:
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    headers = {
        "X-GitHub-Event": event,
        "X-GitHub-Delivery": delivery,
        "X-Hub-Signature-256": sign(secret, data),
        "Content-Type": "application/json",
    }
    return httpx.post(url + "/webhook", content=data, headers=headers)


def test_http_webhook_flow(server_for: Callable[[Dispatcher], str]) -> None:
    gh = FakeGitHub.with_issues([BUG])
    app, _, _ = app_triage(gh)
    dispatcher = Dispatcher(app, workers=2)
    dispatcher.start()
    url = server_for(dispatcher)

    pong = post(url, "ping", {"zen": "hi", "hook_id": 1})
    assert pong.status_code == 200 and pong.json()["reason"] == "pong"

    queued = post(url, "issues", payload())
    assert queued.status_code == 202
    assert queued.json() == {"status": "queued", "issue": 4, "reason": "issues.opened"}
    again = post(url, "issues", payload())  # same delivery id: a redelivery
    assert again.status_code == 202 and again.json()["status"] == "duplicate delivery"

    wait_for(lambda: dispatcher.stats()["processed"] == 1)
    assert "bug" in gh.issues[4].labels
    health = httpx.get(url + "/healthz")
    assert health.status_code == 200
    assert health.json()["status"] == "ok" and health.json()["processed"] == 1
    assert dispatcher.stop(5)


def raw_status(url: str, request: bytes) -> int:
    """Send a hand-written request (httpx refuses to lie about Content-Length)."""
    host, port = url.removeprefix("http://").split(":")
    with socket.create_connection((host, int(port)), timeout=5) as sock:
        sock.sendall(request)
        return int(sock.recv(1024).split()[1])


def test_http_rejections(server_for: Callable[[Dispatcher], str]) -> None:
    dispatcher = Dispatcher(lambda _j: None, workers=1, queue_size=1)  # not started
    url = server_for(dispatcher)
    assert post(url, "issues", payload(), secret="wrong").status_code == 401
    unsigned = httpx.post(url + "/webhook", content=b"{}", headers={"X-GitHub-Event": "ping"})
    assert unsigned.status_code == 401
    assert post(url, "issues", b"not json").status_code == 400
    assert post(url, "issues", [1, 2]).status_code == 400
    no_event = httpx.post(
        url + "/webhook", content=b"{}", headers={"X-Hub-Signature-256": sign(SECRET, b"{}")}
    )
    assert no_event.status_code == 400
    assert httpx.get(url + "/nope").status_code == 404
    assert httpx.post(url + "/other", content=b"{}").status_code == 404
    assert raw_status(url, b"POST /webhook HTTP/1.1\r\nContent-Length: 999999999\r\n\r\n") == 413
    assert raw_status(url, b"POST /webhook HTTP/1.1\r\nContent-Length: lots\r\n\r\n") == 411
    ignored = post(url, "issues", payload(sender={"login": "x[bot]", "type": "Bot"}))
    assert ignored.status_code == 200 and ignored.json()["status"] == "ignored"
    assert post(url, "issues", payload(number=1), delivery="a").status_code == 202
    full = post(url, "issues", payload(number=2), delivery="b")
    assert full.status_code == 503 and full.json()["status"] == "queue full"


# --- the whole App path over HTTP mocks ---------------------------------------------------


def test_app_end_to_end_with_real_clients(tmp_path: Path) -> None:
    """Token minting, tarball download, policy load and REST writes, all through one mock."""
    files = {
        str(p.relative_to(FIXTURE_REPO)): p.read_text()
        for p in FIXTURE_REPO.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    tarball = make_tarball(files)
    calls: list[str] = []
    issue_json = {
        "number": 4,
        "title": BUG.title,
        "body": BUG.body,
        "state": "open",
        "labels": [],
        "user": {"login": "ann", "type": "User"},
    }

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(f"{req.method} {req.url.path}")
        path = req.url.path
        if path == "/app/installations/7/access_tokens":
            return httpx.Response(201, json={"token": "ghs_e2e", "expires_at": iso(NOW + 3600)})
        assert req.headers["authorization"] == "Bearer ghs_e2e", path
        if path == "/repos/o/r/tarball":
            return httpx.Response(200, content=tarball)
        if path == "/repos/o/r/issues/4":
            return httpx.Response(200, json=issue_json)
        if path in ("/repos/o/r/issues/4/comments", "/repos/o/r/issues") and req.method == "GET":
            return httpx.Response(200, json=[issue_json] if path.endswith("issues") else [])
        if req.method == "POST" and path == "/repos/o/r/issues/4/comments":
            return httpx.Response(201, json={"id": 99})
        if req.method == "POST" and path == "/repos/o/r/issues/4/labels":
            return httpx.Response(200, json=[])
        return httpx.Response(404, json={"message": f"unexpected {req.method} {path}"})

    transport = httpx.MockTransport(handler)
    settings = Settings(dry_run=False)
    tokens = InstallationTokens("42", PRIVATE_PEM, transport=transport, clock=lambda: NOW)
    app = AppTriage(
        settings,
        tokens,
        "heuristic",
        github_factory=lambda repo, tok: RestGitHub(repo, tok, transport=transport),
        downloader=lambda repo, tok, dest: download_repository(
            repo, tok, dest, transport=transport
        ),
    )
    report = app(job(4))
    assert "#4" in report
    assert calls[:2] == ["POST /app/installations/7/access_tokens", "GET /repos/o/r/tarball"]
    assert "POST /repos/o/r/issues/4/labels" in calls
    assert "POST /repos/o/r/issues/4/comments" in calls


def test_require_app_settings(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"TRIAGE_APP_ID.*TRIAGE_WEBHOOK_SECRET"):
        Settings.from_env({}).require_app()
    key_file = tmp_path / "app.pem"
    key_file.write_text(PRIVATE_PEM)
    s = Settings.from_env(
        {
            "TRIAGE_APP_ID": "42",
            "TRIAGE_APP_PRIVATE_KEY_FILE": str(key_file),
            "TRIAGE_WEBHOOK_SECRET": "x",
            "TRIAGE_SERVE_PORT": "9000",
            "TRIAGE_WORKERS": "3",
        }
    )
    assert s.require_app() == ("42", PRIVATE_PEM.strip() + "\n", "x")
    assert s.serve_port == 9000 and s.workers == 3
    assert "PRIVATE KEY" not in repr(s) and "'x'" not in repr(s)
    inline = Settings.from_env({"TRIAGE_APP_PRIVATE_KEY": PRIVATE_PEM.replace("\n", "\\n")})
    assert inline.app_private_key == PRIVATE_PEM.strip() + "\n"


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"TRIAGE_APP_PRIVATE_KEY": "x", "TRIAGE_APP_PRIVATE_KEY_FILE": "y"}, "not both"),
        ({"TRIAGE_APP_PRIVATE_KEY": "not a key"}, "PEM"),
        ({"TRIAGE_APP_PRIVATE_KEY_FILE": "/nonexistent/key.pem"}, "TRIAGE_APP_PRIVATE_KEY_FILE"),
        ({"TRIAGE_WORKERS": "0"}, "TRIAGE_WORKERS"),
        ({"TRIAGE_QUEUE_SIZE": "x"}, "TRIAGE_QUEUE_SIZE"),
    ],
)
def test_app_settings_reject_bad_values(env: dict[str, str], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        Settings.from_env(env)


# --- the `serve` command ------------------------------------------------------------------


def test_serve_command_requires_app_settings(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from triage_agent.cli import main

    for name in ("TRIAGE_APP_ID", "TRIAGE_APP_PRIVATE_KEY", "TRIAGE_WEBHOOK_SECRET"):
        monkeypatch.delenv(name, raising=False)
    assert main(["serve", "--port", "0"]) == 1
    assert "TRIAGE_APP_ID" in capsys.readouterr().err


def test_serve_process_answers_and_stops_on_sigterm(tmp_path: Path) -> None:
    import os
    import re
    import signal
    import subprocess
    import sys

    env = {
        **os.environ,
        "TRIAGE_APP_ID": "42",
        "TRIAGE_APP_PRIVATE_KEY": PRIVATE_PEM,
        "TRIAGE_WEBHOOK_SECRET": SECRET,
        "TRIAGE_SERVE_HOST": "127.0.0.1",
    }
    proc = subprocess.Popen(
        [sys.executable, "-m", "triage_agent.cli", "serve", "--port", "0", "--agent", "heuristic"],
        env=env,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stderr is not None
        line = proc.stderr.readline()
        match = re.search(r"http://([\d.]+):(\d+)/webhook", line)
        assert match, line
        url = f"http://{match[1]}:{match[2]}"
        assert "dry run" in line
        assert httpx.get(url + "/healthz").json()["status"] == "ok"
        pong = post(url, "ping", {"zen": "hi"})
        assert pong.json()["reason"] == "pong"
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(10) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
