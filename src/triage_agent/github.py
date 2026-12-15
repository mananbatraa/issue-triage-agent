"""GitHub access: a small protocol plus a REST implementation on httpx2.

The agent and the executor only talk to :class:`GitHub`; tests and the eval harness swap in
:class:`triage_agent.fake_github.FakeGitHub`.
"""

from __future__ import annotations

import base64
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import quote

import httpx2 as httpx

from .models import Comment, Issue

log = logging.getLogger(__name__)

IDEMPOTENT = frozenset({"GET", "HEAD", "PUT", "PATCH", "DELETE"})
"""Methods safe to resend after a lost response. POST (comments, blobs, PRs) is not: a 502 can
arrive after GitHub already created the object, so a resend could post a second comment."""
TRANSIENT = frozenset({500, 502, 503, 504})
SECONDARY_LIMIT_WAIT_S = 60.0
"""GitHub: without retry-after, wait at least a minute after a secondary rate limit."""


class GitHubError(RuntimeError):
    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class PullRequest:
    number: int
    url: str


class GitHub(Protocol):
    def get_issue(self, number: int) -> Issue: ...

    def list_issues(self, limit: int = 300) -> list[Issue]: ...

    def add_labels(self, number: int, labels: list[str]) -> None: ...

    def remove_label(self, number: int, label: str) -> None: ...

    def create_comment(self, number: int, body: str) -> int: ...

    def update_comment(self, comment_id: int, body: str) -> None: ...

    def close_issue(self, number: int, reason: str) -> None: ...

    def default_branch(self) -> str: ...

    def branch_exists(self, branch: str) -> bool: ...

    def commit_files(
        self, base_branch: str, new_branch: str, files: dict[str, str], message: str
    ) -> str: ...

    def create_pull_request(
        self, head: str, base: str, title: str, body: str, draft: bool
    ) -> PullRequest: ...


def _is_bot(user: dict[str, Any] | None) -> bool:
    if not user:
        return False
    return user.get("type") == "Bot" or str(user.get("login", "")).endswith("[bot]")


def issue_from_json(data: dict[str, Any], comments: list[Comment] | None = None) -> Issue:
    user = data.get("user") or {}
    return Issue(
        number=int(data["number"]),
        title=str(data.get("title") or ""),
        body=data.get("body") or "",
        state=str(data.get("state") or "open"),
        labels=tuple(
            str(label["name"]) if isinstance(label, dict) else str(label)
            for label in data.get("labels") or []
        ),
        author=str(user.get("login") or "ghost"),
        author_is_bot=_is_bot(user),
        is_pull_request="pull_request" in data,
        comments=tuple(comments or ()),
    )


class RestGitHub:
    """GitHub REST v3 client scoped to one repository."""

    def __init__(
        self,
        repository: str,
        token: str,
        api_url: str = "https://api.github.com",
        transport: httpx.BaseTransport | None = None,
        timeout: float = 30.0,
        max_retries: int = 4,
        max_wait_s: float = 90.0,
        backoff_s: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if repository.count("/") != 1:
            raise ValueError(f"repository must be owner/name, got {repository!r}")
        self.repository = repository
        self.max_retries = max_retries
        self.max_wait_s = max_wait_s
        self.backoff_s = backoff_s
        self._sleep = sleep
        self._clock = clock
        self._client = httpx.Client(
            base_url=api_url.rstrip("/"),
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "issue-triage-agent",
            },
            timeout=timeout,
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def _rate_limit_wait(self, response: httpx.Response, attempt: int) -> float | None:
        """Seconds to wait if ``response`` is a primary or secondary rate limit, else None."""
        if response.status_code not in (403, 429):
            return None
        headers = response.headers
        retry_after = headers.get("retry-after")
        if retry_after is not None:
            try:
                return max(0.0, float(retry_after))
            except ValueError:
                return SECONDARY_LIMIT_WAIT_S
        if headers.get("x-ratelimit-remaining") == "0" and headers.get("x-ratelimit-reset"):
            try:
                return max(0.0, float(headers["x-ratelimit-reset"]) - self._clock()) + 1.0
            except ValueError:
                return SECONDARY_LIMIT_WAIT_S
        if response.status_code == 429 or "rate limit" in response.text.lower():
            return SECONDARY_LIMIT_WAIT_S * (1 << attempt)
        return None  # a plain 403: missing permission, not worth retrying

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        """One API call with retries.

        Rate limits (429, or 403 with retry-after / exhausted quota / "secondary rate limit")
        are retried for every method, because GitHub rejected the request without acting on
        it. Network errors and 5xx are retried only for idempotent methods. A wait longer than
        ``max_wait_s`` fails fast instead of holding the Actions job.
        """
        attempt = 0
        while True:
            try:
                response = self._client.request(method, f"/repos/{self.repository}{path}", **kwargs)
            except httpx.HTTPError as exc:
                if method in IDEMPOTENT and attempt < self.max_retries:
                    self._backoff(method, path, attempt, f"network error: {exc}")
                    attempt += 1
                    continue
                raise GitHubError(f"{method} {path}: {exc}") from exc
            if response.status_code < 400:
                break
            message = f"{method} {path} -> {response.status_code}: {response.text[:300]}"
            wait = self._rate_limit_wait(response, attempt)
            if wait is not None:
                if attempt >= self.max_retries:
                    raise GitHubError(f"{message} (rate limited, gave up)", response.status_code)
                if wait > self.max_wait_s:
                    raise GitHubError(
                        f"{message} (rate limited for {wait:.0f}s, longer than the "
                        f"{self.max_wait_s:.0f}s this run may wait)",
                        response.status_code,
                    )
                log.warning("%s %s rate limited; waiting %.1fs", method, path, wait)
                self._sleep(wait)
                attempt += 1
                continue
            if (
                response.status_code in TRANSIENT
                and method in IDEMPOTENT
                and attempt < self.max_retries
            ):
                self._backoff(method, path, attempt, f"HTTP {response.status_code}")
                attempt += 1
                continue
            raise GitHubError(message, response.status_code)
        if response.status_code == 204 or not response.content:
            return None
        return response.json()

    def _backoff(self, method: str, path: str, attempt: int, why: str) -> None:
        delay = min(self.backoff_s * (1 << attempt), self.max_wait_s)
        log.warning("%s %s failed (%s); retry %d in %.1fs", method, path, why, attempt + 1, delay)
        self._sleep(delay)

    def _paged(self, path: str, limit: int, params: dict[str, Any] | None = None) -> list[Any]:
        items: list[Any] = []
        page = 1
        while len(items) < limit:
            batch = self._request(
                "GET", path, params={**(params or {}), "per_page": 100, "page": page}
            )
            if not batch:
                break
            items.extend(batch)
            if len(batch) < 100:
                break
            page += 1
        return items[:limit]

    def get_issue(self, number: int) -> Issue:
        data = self._request("GET", f"/issues/{number}")
        raw_comments = self._paged(f"/issues/{number}/comments", 300)
        comments = [
            Comment(
                id=int(c["id"]),
                author=str((c.get("user") or {}).get("login") or "ghost"),
                body=c.get("body") or "",
                author_is_bot=_is_bot(c.get("user")),
            )
            for c in raw_comments
        ]
        return issue_from_json(data, comments)

    def list_issues(self, limit: int = 300) -> list[Issue]:
        raw = self._paged(
            "/issues", limit, {"state": "all", "sort": "created", "direction": "desc"}
        )
        return [issue for issue in map(issue_from_json, raw) if not issue.is_pull_request]

    def add_labels(self, number: int, labels: list[str]) -> None:
        if labels:
            self._request("POST", f"/issues/{number}/labels", json={"labels": labels})

    def remove_label(self, number: int, label: str) -> None:
        try:
            self._request("DELETE", f"/issues/{number}/labels/{quote(label, safe='')}")
        except GitHubError as exc:
            if exc.status != 404:
                raise

    def create_comment(self, number: int, body: str) -> int:
        data = self._request("POST", f"/issues/{number}/comments", json={"body": body})
        return int(data["id"])

    def update_comment(self, comment_id: int, body: str) -> None:
        self._request("PATCH", f"/issues/comments/{comment_id}", json={"body": body})

    def close_issue(self, number: int, reason: str) -> None:
        self._request(
            "PATCH", f"/issues/{number}", json={"state": "closed", "state_reason": reason}
        )

    def default_branch(self) -> str:
        data = self._request("GET", "")
        return str(data["default_branch"])

    def branch_exists(self, branch: str) -> bool:
        try:
            self._request("GET", f"/git/ref/heads/{branch}")
        except GitHubError as exc:
            if exc.status == 404:
                return False
            raise
        return True

    def commit_files(
        self, base_branch: str, new_branch: str, files: dict[str, str], message: str
    ) -> str:
        """Create ``new_branch`` from ``base_branch`` with one commit changing ``files``."""
        ref = self._request("GET", f"/git/ref/heads/{base_branch}")
        base_sha = str(ref["object"]["sha"])
        base_commit = self._request("GET", f"/git/commits/{base_sha}")
        tree_entries = []
        for path, content in sorted(files.items()):
            blob = self._request(
                "POST",
                "/git/blobs",
                json={
                    "content": base64.b64encode(content.encode()).decode(),
                    "encoding": "base64",
                },
            )
            tree_entries.append(
                {"path": path, "mode": "100644", "type": "blob", "sha": blob["sha"]}
            )
        tree = self._request(
            "POST",
            "/git/trees",
            json={"base_tree": base_commit["tree"]["sha"], "tree": tree_entries},
        )
        commit = self._request(
            "POST",
            "/git/commits",
            json={"message": message, "tree": tree["sha"], "parents": [base_sha]},
        )
        self._request(
            "POST", "/git/refs", json={"ref": f"refs/heads/{new_branch}", "sha": commit["sha"]}
        )
        return str(commit["sha"])

    def create_pull_request(
        self, head: str, base: str, title: str, body: str, draft: bool
    ) -> PullRequest:
        data = self._request(
            "POST",
            "/pulls",
            json={"head": head, "base": base, "title": title, "body": body, "draft": draft},
        )
        return PullRequest(number=int(data["number"]), url=str(data["html_url"]))
