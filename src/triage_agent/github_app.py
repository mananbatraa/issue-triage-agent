"""GitHub App plumbing: app JWTs, cached installation tokens and repository downloads.

The App server (``triage-agent serve``) has no Actions checkout and no ``GITHUB_TOKEN``. For
each webhook it mints a short-lived installation token for the installation that sent it and
downloads the repository's default branch as a tarball, so the agent gets the same workspace
it would have in an Action run. No ``git`` binary is needed.
"""

from __future__ import annotations

import logging
import tarfile
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath

import httpx2 as httpx
import jwt

from .github import GitHubError

log = logging.getLogger(__name__)

JWT_LIFETIME_S = 540
"""GitHub accepts app JWTs valid for at most 10 minutes; stay under it with clock drift."""
JWT_BACKDATE_S = 60
TOKEN_REFRESH_MARGIN_S = 300
"""Installation tokens last an hour. Refresh five minutes early so a job never starts with a
token that expires halfway through a fix PR."""


def app_jwt(app_id: str, private_key: str, now: float | None = None) -> str:
    """An RS256 JWT that authenticates as the App itself (``/app/...`` endpoints only)."""
    issued = int(time.time() if now is None else now) - JWT_BACKDATE_S
    payload = {"iat": issued, "exp": issued + JWT_BACKDATE_S + JWT_LIFETIME_S, "iss": app_id}
    return jwt.encode(payload, private_key, algorithm="RS256")


@dataclass(frozen=True)
class _Token:
    value: str
    expires_at: float


class InstallationTokens:
    """Installation access tokens, cached per installation until shortly before expiry.

    Thread safe: the server's workers share one instance. Two workers asking for the same
    installation at once mint one token, not two.
    """

    def __init__(
        self,
        app_id: str,
        private_key: str,
        api_url: str = "https://api.github.com",
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.app_id = app_id
        self._key = private_key
        self._clock = clock
        self._lock = threading.Lock()
        self._cache: dict[int, _Token] = {}
        self._client = httpx.Client(
            base_url=api_url.rstrip("/"),
            headers={
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "issue-triage-agent",
            },
            timeout=30.0,
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def token(self, installation_id: int) -> str:
        with self._lock:
            cached = self._cache.get(installation_id)
            now = self._clock()
            if cached and cached.expires_at - TOKEN_REFRESH_MARGIN_S > now:
                return cached.value
            fresh = self._mint(installation_id, now)
            self._cache[installation_id] = fresh
            return fresh.value

    def invalidate(self, installation_id: int) -> None:
        """Forget a token GitHub rejected (revoked, or the App was reinstalled)."""
        with self._lock:
            self._cache.pop(installation_id, None)

    def _mint(self, installation_id: int, now: float) -> _Token:
        bearer = app_jwt(self.app_id, self._key, now)
        try:
            response = self._client.post(
                f"/app/installations/{installation_id}/access_tokens",
                headers={"Authorization": f"Bearer {bearer}"},
            )
        except httpx.HTTPError as exc:
            raise GitHubError(f"installation token for {installation_id}: {exc}") from exc
        if response.status_code != 201:
            raise GitHubError(
                f"installation token for {installation_id} -> {response.status_code}: "
                f"{response.text[:300]}",
                response.status_code,
            )
        data = response.json()
        try:
            expires = datetime.fromisoformat(str(data["expires_at"]).replace("Z", "+00:00"))
            return _Token(str(data["token"]), expires.timestamp())
        except (KeyError, ValueError) as exc:
            raise GitHubError(f"unexpected installation token response: {exc}") from exc


class RepositoryDownloadError(GitHubError):
    """The tarball was too big, malformed, or tried to write outside the workspace."""


def _strip_top_dir(name: str) -> str | None:
    """GitHub tarballs nest everything under ``owner-repo-sha/``; drop that component."""
    parts = PurePosixPath(name).parts
    if len(parts) <= 1:
        return None
    return str(PurePosixPath(*parts[1:]))


def extract_tarball(archive: Path, dest: Path) -> int:
    """Extract a GitHub tarball into ``dest`` and return the number of files written.

    Uses tarfile's ``data`` filter, which refuses absolute paths, ``..``, links that leave the
    destination, device files and setuid bits. Any refusal fails the whole download rather
    than leaving a half-extracted workspace for the agent to read.
    """
    dest.mkdir(parents=True, exist_ok=True)
    files = 0
    try:
        with tarfile.open(archive, mode="r:gz") as tar:
            for member in tar:
                stripped = _strip_top_dir(member.name)
                if stripped is None:
                    continue
                renamed = member.replace(name=stripped, deep=False)
                if renamed.islnk() and renamed.linkname:
                    linked = _strip_top_dir(renamed.linkname)
                    if linked is None:
                        raise RepositoryDownloadError(f"bad hard link {member.name!r}")
                    renamed = renamed.replace(linkname=linked, deep=False)
                try:
                    tar.extract(renamed, dest, filter="data")
                except tarfile.FilterError as exc:
                    raise RepositoryDownloadError(f"refused tarball member: {exc}") from exc
                if renamed.isfile():
                    files += 1
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise RepositoryDownloadError(f"could not extract repository tarball: {exc}") from exc
    return files


def download_repository(
    repository: str,
    token: str,
    dest: Path,
    *,
    ref: str = "",
    api_url: str = "https://api.github.com",
    max_bytes: int = 200 * 1024 * 1024,
    transport: httpx.BaseTransport | None = None,
) -> int:
    """Download ``repository`` at ``ref`` (default branch when empty) into ``dest``."""
    path = f"/repos/{repository}/tarball" + (f"/{ref}" if ref else "")
    with (
        httpx.Client(
            base_url=api_url.rstrip("/"),
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "issue-triage-agent",
            },
            timeout=120.0,
            follow_redirects=True,
            transport=transport,
        ) as client,
        tempfile.TemporaryDirectory(prefix="triage-tarball-") as tmp,
    ):
        archive = Path(tmp) / "repo.tar.gz"
        try:
            with client.stream("GET", path) as response:
                if response.status_code != 200:
                    response.read()
                    raise GitHubError(
                        f"GET {path} -> {response.status_code}: {response.text[:300]}",
                        response.status_code,
                    )
                size = 0
                with archive.open("wb") as fh:
                    for chunk in response.iter_bytes():
                        size += len(chunk)
                        if size > max_bytes:
                            raise RepositoryDownloadError(
                                f"{repository} tarball is larger than {max_bytes // 2**20} MiB"
                            )
                        fh.write(chunk)
        except httpx.HTTPError as exc:
            raise GitHubError(f"GET {path}: {exc}") from exc
        files = extract_tarball(archive, dest)
    log.info("downloaded %s (%d files, %d bytes)", repository, files, size)
    return files
