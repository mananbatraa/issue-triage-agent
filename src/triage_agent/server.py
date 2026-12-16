"""GitHub App mode: a webhook server that triages issues across every installation.

``triage-agent serve`` listens for GitHub webhooks, verifies ``X-Hub-Signature-256``, answers
within GitHub's 10-second window and does the real work on a small pool of worker threads:

* **Routing** reuses the Action's event rules (``runner.issue_from_event``), and drops every
  event a bot sent, so the App never reacts to its own labels and comments.
* **Delivery dedupe**: a redelivered ``X-GitHub-Delivery`` id is acknowledged, not re-run.
* **Coalescing**: while a job for an issue is still queued, more events for that issue are
  folded into it (the worker reads the issue fresh, so the newest state wins). Jobs for one
  issue never run concurrently, so two workers can't race to post the same triage comment.
* **Backpressure**: a full queue answers 503, which GitHub records as a failed delivery that
  can be redelivered; nothing is silently dropped.

Each job mints an installation token, downloads the repository tarball into a temporary
workspace, loads that repository's ``.github/triage-agent.yml`` and runs the same
``triage_issue`` the Action runs.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import queue
import signal
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .config import Policy, Settings
from .github import GitHub, GitHubError, RestGitHub
from .github_app import InstallationTokens, download_repository
from .llm import LLM
from .runner import issue_from_event, triage_issue

log = logging.getLogger(__name__)

SIGNATURE_HEADER = "X-Hub-Signature-256"
MAX_BODY_BYTES = 25 * 1024 * 1024
"""GitHub caps webhook payloads at 25 MB."""
HANDLED_EVENTS = frozenset({"issues", "issue_comment"})


def sign(secret: str, body: bytes) -> str:
    """The ``X-Hub-Signature-256`` value GitHub sends for ``body``."""
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def verify_signature(secret: str, body: bytes, header: str | None) -> bool:
    """Constant-time check of a webhook signature. A missing header never verifies."""
    if not header or not header.startswith("sha256="):
        return False
    return hmac.compare_digest(sign(secret, body), header.strip())


@dataclass(frozen=True)
class Job:
    delivery: str
    event_name: str
    repository: str
    installation_id: int
    issue_number: int
    reason: str
    payload: dict[str, Any] = field(repr=False, compare=False)

    @property
    def key(self) -> tuple[str, int]:
        return (self.repository.lower(), self.issue_number)


def _sent_by_bot(payload: dict[str, Any]) -> bool:
    sender = payload.get("sender") or {}
    return sender.get("type") == "Bot" or str(sender.get("login", "")).endswith("[bot]")


def route(event_name: str, payload: dict[str, Any], delivery: str = "") -> tuple[Job | None, str]:
    """Turn one webhook into a job, or (None, why it needs no work)."""
    if event_name == "ping":
        return None, "pong"
    if event_name not in HANDLED_EVENTS:
        return None, f"event {event_name} is not handled"
    if _sent_by_bot(payload):
        return None, "sent by a bot"
    number, why = issue_from_event(event_name, payload, None)
    if number is None:
        return None, why
    installation = (payload.get("installation") or {}).get("id")
    repository = (payload.get("repository") or {}).get("full_name")
    if not installation or not repository:
        return None, "event has no installation or repository"
    job = Job(delivery, event_name, str(repository), int(installation), number, why, payload)
    return job, why


class Submitted(StrEnum):
    QUEUED = "queued"
    COALESCED = "coalesced"
    DUPLICATE = "duplicate delivery"
    FULL = "queue full"


class Dispatcher:
    """Bounded job queue drained by worker threads (see the module docstring)."""

    def __init__(
        self,
        process: Callable[[Job], object],
        workers: int = 2,
        queue_size: int = 100,
        remember_deliveries: int = 2000,
    ) -> None:
        self._process = process
        self._queue: queue.Queue[Job | None] = queue.Queue(maxsize=queue_size)
        self._cond = threading.Condition()
        self._pending: set[tuple[str, int]] = set()
        self._running: set[tuple[str, int]] = set()
        self._seen: OrderedDict[str, None] = OrderedDict()
        self._remember = remember_deliveries
        self._closing = False
        self._threads = [
            threading.Thread(target=self._work, name=f"triage-worker-{i}", daemon=True)
            for i in range(workers)
        ]
        self.counts: dict[str, int] = {
            "received": 0,
            "queued": 0,
            "coalesced": 0,
            "duplicates": 0,
            "rejected": 0,
            "processed": 0,
            "failed": 0,
        }

    def start(self) -> None:
        for thread in self._threads:
            thread.start()

    def submit(self, job: Job) -> Submitted:
        with self._cond:
            self.counts["received"] += 1
            if job.delivery and job.delivery in self._seen:
                self.counts["duplicates"] += 1
                return Submitted.DUPLICATE
            if self._closing:
                self.counts["rejected"] += 1
                return Submitted.FULL
            if job.key in self._pending:
                self._remember_delivery(job.delivery)
                self.counts["coalesced"] += 1
                return Submitted.COALESCED
            try:
                self._queue.put_nowait(job)
            except queue.Full:
                self.counts["rejected"] += 1
                return Submitted.FULL
            self._pending.add(job.key)
            self._remember_delivery(job.delivery)
            self.counts["queued"] += 1
            return Submitted.QUEUED

    def _remember_delivery(self, delivery: str) -> None:
        if not delivery:
            return
        self._seen[delivery] = None
        while len(self._seen) > self._remember:
            self._seen.popitem(last=False)

    def _work(self) -> None:
        while True:
            job = self._queue.get()
            try:
                if job is None:
                    return
                self._run(job)
            finally:
                self._queue.task_done()

    def _run(self, job: Job) -> None:
        with self._cond:
            # Leave the pending set first: an event that arrives while this job runs may
            # carry new information (the author answered), so it must queue a fresh run.
            self._pending.discard(job.key)
            while job.key in self._running:
                self._cond.wait()
            self._running.add(job.key)
        started = time.monotonic()
        ok = False
        try:
            self._process(job)
            ok = True
        except Exception:
            log.exception("triage of %s#%d failed", job.repository, job.issue_number)
        finally:
            with self._cond:
                self._running.discard(job.key)
                self.counts["processed" if ok else "failed"] += 1
                self._cond.notify_all()
        log.info(
            "%s#%d (%s) done in %.1fs",
            job.repository,
            job.issue_number,
            job.reason,
            time.monotonic() - started,
        )

    def stats(self) -> dict[str, int]:
        with self._cond:
            return {
                **self.counts,
                "queue_depth": self._queue.qsize(),
                "in_flight": len(self._running),
            }

    def stop(self, timeout: float = 300.0) -> bool:
        """Refuse new jobs, finish the queued ones, and return False if time ran out."""
        with self._cond:
            self._closing = True
        deadline = time.monotonic() + timeout
        for _ in self._threads:
            try:
                self._queue.put(None, timeout=max(0.0, deadline - time.monotonic()))
            except queue.Full:
                return False
        for thread in self._threads:
            thread.join(max(0.0, deadline - time.monotonic()))
        return not any(thread.is_alive() for thread in self._threads)


GitHubFactory = Callable[[str, str], GitHub]
Downloader = Callable[[str, str, Path], object]


class AppTriage:
    """Processes one job: token, workspace download, policy, then ``triage_issue``."""

    def __init__(
        self,
        settings: Settings,
        tokens: InstallationTokens,
        agent_kind: str = "claude",
        *,
        github_factory: GitHubFactory | None = None,
        downloader: Downloader | None = None,
        llm_factory: Callable[[Settings], LLM] | None = None,
    ) -> None:
        self.settings = settings
        self.tokens = tokens
        self.agent_kind = agent_kind
        self._github_factory = github_factory or self._rest_github
        self._download = downloader or self._download_tarball
        self._llm_factory = llm_factory
        self.reports: list[str] = []

    def _rest_github(self, repository: str, token: str) -> GitHub:
        return RestGitHub(
            repository,
            token,
            self.settings.github_api_url,
            max_retries=self.settings.github_max_retries,
            max_wait_s=self.settings.github_max_wait_s,
        )

    def _download_tarball(self, repository: str, token: str, dest: Path) -> object:
        return download_repository(
            repository,
            token,
            dest,
            api_url=self.settings.github_api_url,
            max_bytes=self.settings.max_repo_mb * 1024 * 1024,
        )

    def __call__(self, job: Job) -> str:
        try:
            report = self._triage(job)
        except GitHubError as exc:
            if exc.status == 401:
                self.tokens.invalidate(job.installation_id)
            raise
        log.info("%s#%d: %s", job.repository, job.issue_number, report.splitlines()[0])
        self.reports.append(report)
        del self.reports[:-50]
        return report

    def _triage(self, job: Job) -> str:
        token = self.tokens.token(job.installation_id)
        with tempfile.TemporaryDirectory(prefix="triage-ws-") as tmp:
            workspace = Path(tmp) / "repo"
            self._download(job.repository, token, workspace)
            policy = Policy.load(workspace)
            number, why = issue_from_event(job.event_name, job.payload, policy)
            if number is None:
                return f"Nothing to triage in {job.repository}: {why}."
            settings = self.settings.model_copy(
                update={"workspace": workspace, "repository": job.repository, "github_token": token}
            )
            github = self._github_factory(job.repository, token)
            try:
                issue = github.get_issue(number)
                llm = self._llm_factory(settings) if self._llm_factory else None
                return triage_issue(issue, github, settings, policy, self.agent_kind, llm)
            finally:
                close = getattr(github, "close", None)
                if callable(close):
                    close()


class WebhookServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], secret: str, dispatcher: Dispatcher) -> None:
        self.secret = secret
        self.dispatcher = dispatcher
        super().__init__(address, _Handler)


class _Handler(BaseHTTPRequestHandler):
    server: WebhookServer
    server_version = "issue-triage-agent"
    sys_version = ""

    def log_message(self, format: str, *args: Any) -> None:
        log.debug("%s " + format, self.address_string(), *args)

    def _reply(self, status: int, body: dict[str, Any]) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path in ("/healthz", "/livez"):
            self._reply(200, {"status": "ok", **self.server.dispatcher.stats()})
        else:
            self._reply(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path not in ("/", "/webhook"):
            self._reply(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._reply(411, {"error": "Content-Length required"})
            return
        if length < 0 or length > MAX_BODY_BYTES:
            self.close_connection = True
            self._reply(413, {"error": "payload too large"})
            return
        body = self.rfile.read(length)
        if not verify_signature(self.server.secret, body, self.headers.get(SIGNATURE_HEADER)):
            log.warning("rejected webhook with a bad signature from %s", self.address_string())
            self._reply(401, {"error": "bad signature"})
            return
        event_name = self.headers.get("X-GitHub-Event")
        if not event_name:
            self._reply(400, {"error": "missing X-GitHub-Event"})
            return
        try:
            payload = json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._reply(400, {"error": "body is not JSON"})
            return
        if not isinstance(payload, dict):
            self._reply(400, {"error": "body is not a JSON object"})
            return
        delivery = self.headers.get("X-GitHub-Delivery", "")
        job, why = route(event_name, payload, delivery)
        if job is None:
            self._reply(200, {"status": "ignored", "reason": why})
            return
        result = self.server.dispatcher.submit(job)
        status = 503 if result is Submitted.FULL else 202
        self._reply(status, {"status": str(result), "issue": job.issue_number, "reason": why})


def serve(settings: Settings, agent_kind: str = "claude") -> int:
    """Run the App server until SIGTERM/SIGINT, then drain queued jobs."""
    app_id, private_key, secret = settings.require_app()
    tokens = InstallationTokens(app_id, private_key, settings.github_api_url)
    dispatcher = Dispatcher(
        AppTriage(settings, tokens, agent_kind), settings.workers, settings.queue_size
    )
    server = WebhookServer((settings.serve_host, settings.serve_port), secret, dispatcher)
    dispatcher.start()

    def shutdown(signum: int, _frame: object) -> None:
        log.info("signal %d: shutting down", signum)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    host, port = server.server_address[:2]
    log.warning(
        "triage-agent App server on http://%s:%s/webhook (%s, %d workers, %s)",
        host,
        port,
        agent_kind,
        settings.workers,
        "dry run" if settings.dry_run else "applying changes",
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()
        drained = dispatcher.stop()
        tokens.close()
    if not drained:
        log.warning("stopped with triage jobs still running")
    return 0
