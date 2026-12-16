import io
import os
import tarfile
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import httpx2 as httpx
import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from triage_agent.github import GitHubError
from triage_agent.github_app import (
    InstallationTokens,
    RepositoryDownloadError,
    app_jwt,
    download_repository,
    extract_tarball,
)

_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
PRIVATE_PEM = _KEY.private_bytes(
    serialization.Encoding.PEM,
    serialization.PrivateFormat.PKCS8,
    serialization.NoEncryption(),
).decode()
PUBLIC_PEM = _KEY.public_key().public_bytes(
    serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
)
NOW = 1_800_000_000.0


def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).isoformat().replace("+00:00", "Z")


def test_app_jwt_claims() -> None:
    token = app_jwt("12345", PRIVATE_PEM, now=NOW)
    claims = jwt.decode(
        token, PUBLIC_PEM, algorithms=["RS256"], options={"verify_exp": False, "verify_iat": False}
    )
    assert claims["iss"] == "12345"
    assert claims["iat"] == NOW - 60  # backdated for clock drift
    assert claims["exp"] - NOW <= 600  # GitHub's 10 minute maximum
    assert claims["exp"] > NOW


class Clock:
    def __init__(self) -> None:
        self.now = NOW

    def __call__(self) -> float:
        return self.now


def token_service(
    expires_in: float = 3600, status: int = 201
) -> tuple[Callable[[httpx.Request], httpx.Response], list[httpx.Request], Clock]:
    seen: list[httpx.Request] = []
    clock = Clock()

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        if status != 201:
            return httpx.Response(status, json={"message": "Not Found"})
        return httpx.Response(
            201, json={"token": f"ghs_{len(seen)}", "expires_at": iso(clock.now + expires_in)}
        )

    return handler, seen, clock


def tokens_for(
    handler: Callable[[httpx.Request], httpx.Response], clock: Clock
) -> InstallationTokens:
    return InstallationTokens(
        "42", PRIVATE_PEM, transport=httpx.MockTransport(handler), clock=clock
    )


def test_installation_token_minted_with_app_jwt_and_cached() -> None:
    handler, seen, clock = token_service()
    tokens = tokens_for(handler, clock)
    assert tokens.token(7) == "ghs_1"
    assert tokens.token(7) == "ghs_1"
    assert len(seen) == 1
    req = seen[0]
    assert req.method == "POST" and req.url.path == "/app/installations/7/access_tokens"
    bearer = req.headers["authorization"].removeprefix("Bearer ")
    claims = jwt.decode(
        bearer, PUBLIC_PEM, algorithms=["RS256"], options={"verify_exp": False, "verify_iat": False}
    )
    assert claims["iss"] == "42"
    # Separate installations get separate tokens.
    assert tokens.token(8) == "ghs_2"


def test_installation_token_refreshed_before_expiry_and_on_invalidate() -> None:
    handler, _, clock = token_service()
    tokens = tokens_for(handler, clock)
    tokens.token(7)
    clock.now += 3600 - 301  # still more than 5 minutes left
    assert tokens.token(7) == "ghs_1"
    clock.now += 2  # inside the refresh margin
    assert tokens.token(7) == "ghs_2"
    tokens.invalidate(7)
    assert tokens.token(7) == "ghs_3"


def test_installation_token_errors() -> None:
    handler, _, clock = token_service(status=404)
    with pytest.raises(GitHubError) as err:
        tokens_for(handler, clock).token(7)
    assert err.value.status == 404

    def bad(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(201, json={"token": "x"})

    with pytest.raises(GitHubError, match="unexpected"):
        tokens_for(bad, Clock()).token(7)


def test_concurrent_workers_mint_one_token() -> None:
    seen: list[int] = []

    def slow(req: httpx.Request) -> httpx.Response:
        seen.append(1)
        time.sleep(0.05)
        return httpx.Response(201, json={"token": "ghs_x", "expires_at": iso(NOW + 3600)})

    tokens = tokens_for(slow, Clock())
    results: list[str] = []
    threads = [threading.Thread(target=lambda: results.append(tokens.token(7))) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == ["ghs_x"] * 6
    assert len(seen) == 1


def make_tarball(
    files: dict[str, str], extra: Callable[[tarfile.TarFile], None] | None = None
) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", format=tarfile.PAX_FORMAT) as tar:
        tar.pax_headers = {"comment": "abc123"}  # GitHub stores the commit sha here
        root = tarfile.TarInfo("o-r-abc123")
        root.type = tarfile.DIRTYPE
        tar.addfile(root)
        for name, content in files.items():
            data = content.encode()
            info = tarfile.TarInfo(f"o-r-abc123/{name}")
            info.size = len(data)
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(data))
        if extra:
            extra(tar)
    return buf.getvalue()


def test_extract_tarball_strips_top_directory(tmp_path: Path) -> None:
    archive = tmp_path / "a.tar.gz"
    archive.write_bytes(
        make_tarball(
            {
                "README.md": "hi",
                "src/pkg/mod.py": "x = 1\n",
                ".github/triage-agent.yml": "labels: [bug]\n",
            }
        )
    )
    dest = tmp_path / "ws"
    assert extract_tarball(archive, dest) == 3
    assert (dest / "src/pkg/mod.py").read_text() == "x = 1\n"
    assert (dest / ".github/triage-agent.yml").is_file()
    assert not (dest / "o-r-abc123").exists()


def _member(
    name: str, kind: bytes = tarfile.REGTYPE, link: str = ""
) -> Callable[[tarfile.TarFile], None]:
    def add(tar: tarfile.TarFile) -> None:
        info = tarfile.TarInfo(name)
        info.type = kind
        info.linkname = link
        tar.addfile(info, io.BytesIO(b""))

    return add


@pytest.mark.parametrize(
    "extra",
    [
        _member("o-r-abc123/../../escape.txt"),
        _member("o-r-abc123/link", tarfile.SYMTYPE, "/etc/passwd"),
        _member("o-r-abc123/up", tarfile.SYMTYPE, "../../outside"),
        _member("o-r-abc123/dev", tarfile.CHRTYPE),
    ],
)
def test_extract_tarball_refuses_escapes(
    tmp_path: Path, extra: Callable[[tarfile.TarFile], None]
) -> None:
    archive = tmp_path / "a.tar.gz"
    archive.write_bytes(make_tarball({"ok.txt": "ok"}, extra))
    with pytest.raises(RepositoryDownloadError):
        extract_tarball(archive, tmp_path / "ws")
    assert not (tmp_path / "escape.txt").exists()


def test_extract_tarball_rejects_garbage(tmp_path: Path) -> None:
    archive = tmp_path / "a.tar.gz"
    archive.write_bytes(b"not a tarball")
    with pytest.raises(RepositoryDownloadError):
        extract_tarball(archive, tmp_path / "ws")


def test_download_repository_follows_redirect(tmp_path: Path) -> None:
    body = make_tarball({"src/a.py": "a = 1\n"})
    seen: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(f"{req.url.host}{req.url.path}")
        if req.url.path == "/repos/o/r/tarball":
            assert req.headers["authorization"] == "Bearer ghs_t"
            return httpx.Response(
                302, headers={"location": "https://codeload.github.com/o/r/legacy.tar.gz/main"}
            )
        return httpx.Response(200, content=body)

    files = download_repository(
        "o/r", "ghs_t", tmp_path / "ws", transport=httpx.MockTransport(handler)
    )
    assert files == 1
    assert (tmp_path / "ws/src/a.py").read_text() == "a = 1\n"
    assert seen == [
        "api.github.com/repos/o/r/tarball",
        "codeload.github.com/o/r/legacy.tar.gz/main",
    ]


def test_download_repository_ref_limit_and_errors(tmp_path: Path) -> None:
    body = make_tarball({"big.txt": os.urandom(20_000).hex()})
    paths: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        paths.append(req.url.path)
        if req.url.path.endswith("/missing"):
            return httpx.Response(404, json={"message": "Not Found"})
        return httpx.Response(200, content=body)

    transport = httpx.MockTransport(handler)
    with pytest.raises(RepositoryDownloadError, match="larger than"):
        download_repository(
            "o/r", "t", tmp_path / "a", ref="dev", max_bytes=100, transport=transport
        )
    assert paths[-1] == "/repos/o/r/tarball/dev"
    with pytest.raises(GitHubError) as err:
        download_repository("o/r", "t", tmp_path / "b", ref="missing", transport=transport)
    assert err.value.status == 404
