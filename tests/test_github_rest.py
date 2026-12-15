import base64
import json
from collections.abc import Callable
from typing import Any

import httpx2 as httpx
import pytest

from triage_agent.github import GitHubError, RestGitHub

Handler = Callable[[httpx.Request], httpx.Response]


sleeps: list[float] = []
NOW = 1_700_000_000.0


def client(handler: Handler, **kw: Any) -> tuple[RestGitHub, list[httpx.Request]]:
    seen: list[httpx.Request] = []
    sleeps.clear()

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    gh = RestGitHub(
        "o/r",
        "tok",
        transport=httpx.MockTransport(record),
        sleep=sleeps.append,
        clock=lambda: NOW,
        **kw,
    )
    return gh, seen


def test_rejects_bad_repository() -> None:
    with pytest.raises(ValueError):
        RestGitHub("nope", "t")


def test_get_issue_with_comments_and_bots() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/repos/o/r/issues/5":
            return httpx.Response(
                200,
                json={
                    "number": 5,
                    "title": "T",
                    "body": None,
                    "state": "open",
                    "labels": [{"name": "bug"}],
                    "user": {"login": "ann", "type": "User"},
                },
            )
        assert req.url.path == "/repos/o/r/issues/5/comments"
        return httpx.Response(
            200,
            json=[
                {"id": 1, "body": "hi", "user": {"login": "ann", "type": "User"}},
                {"id": 2, "body": "beep", "user": {"login": "triage[bot]", "type": "Bot"}},
            ],
        )

    gh, seen = client(handler)
    issue = gh.get_issue(5)
    assert (issue.title, issue.body, issue.labels, issue.author) == ("T", "", ("bug",), "ann")
    assert [c.author_is_bot for c in issue.comments] == [False, True]
    assert seen[0].headers["Authorization"] == "Bearer tok"
    assert seen[0].headers["X-GitHub-Api-Version"] == "2022-11-28"


def test_list_issues_paginates_and_drops_prs() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        page = int(req.url.params["page"])
        assert req.url.params["state"] == "all" and req.url.params["per_page"] == "100"
        start = (page - 1) * 100
        count = 100 if page == 1 else 30
        rows = [
            {"number": n, "title": f"i{n}", "user": {"login": "x"}}
            for n in range(start, start + count)
        ]
        rows[0]["pull_request"] = {}
        return httpx.Response(200, json=rows)

    gh, seen = client(handler)
    issues = gh.list_issues(limit=500)
    assert len(seen) == 2 and len(issues) == 128
    assert all(not i.is_pull_request for i in issues)
    gh2, seen2 = client(handler)
    assert len(gh2.list_issues(limit=50)) == 49 and len(seen2) == 1


def test_write_calls() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "DELETE":
            return httpx.Response(404, json={"message": "Label does not exist"})
        if req.url.path.endswith("/comments") and req.method == "POST":
            return httpx.Response(201, json={"id": 77})
        return httpx.Response(200, json={})

    gh, seen = client(handler)
    gh.add_labels(5, ["bug"])
    gh.add_labels(5, [])
    gh.remove_label(5, "needs info/x")
    assert gh.create_comment(5, "hello") == 77
    gh.update_comment(77, "edited")
    gh.close_issue(5, "not_planned")
    calls = [(r.method, r.url.path) for r in seen]
    assert seen[1].url.raw_path.endswith(b"/labels/needs%20info%2Fx")
    assert calls == [
        ("POST", "/repos/o/r/issues/5/labels"),
        ("DELETE", "/repos/o/r/issues/5/labels/needs info/x"),
        ("POST", "/repos/o/r/issues/5/comments"),
        ("PATCH", "/repos/o/r/issues/comments/77"),
        ("PATCH", "/repos/o/r/issues/5"),
    ]
    assert json.loads(seen[-1].content) == {"state": "closed", "state_reason": "not_planned"}


def test_errors_raise() -> None:
    gh, seen = client(lambda req: httpx.Response(403, text="Resource not accessible"))
    with pytest.raises(GitHubError) as info:
        gh.get_issue(1)
    assert info.value.status == 403 and "not accessible" in str(info.value)
    assert len(seen) == 1 and sleeps == []  # a permission error is not retried
    gh2, seen2 = client(lambda req: httpx.Response(500, text="boom"))
    with pytest.raises(GitHubError):
        gh2.remove_label(1, "x")
    assert len(seen2) == 5 and sleeps == [1.0, 2.0, 4.0, 8.0]

    def broken(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=req)

    gh3, seen3 = client(broken, max_retries=1)
    with pytest.raises(GitHubError, match="down"):
        gh3.default_branch()
    assert len(seen3) == 2


def flaky(*responses: httpx.Response) -> Handler:
    queue = list(responses)

    def handler(req: httpx.Request) -> httpx.Response:
        return queue.pop(0) if len(queue) > 1 else queue[0]

    return handler


OK_COMMENT = httpx.Response(201, json={"id": 9})


@pytest.mark.parametrize(
    ("limited", "wait"),
    [
        (httpx.Response(429, headers={"retry-after": "7"}), 7.0),
        (httpx.Response(403, headers={"retry-after": "3"}, text="secondary rate limit"), 3.0),
        (
            httpx.Response(
                403,
                headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset": str(int(NOW) + 20)},
                text="API rate limit exceeded",
            ),
            21.0,
        ),
        (httpx.Response(403, text="You have exceeded a secondary rate limit"), 60.0),
        (httpx.Response(429), 60.0),
    ],
)
def test_rate_limits_are_waited_out_even_for_posts(limited: httpx.Response, wait: float) -> None:
    gh, seen = client(flaky(limited, OK_COMMENT))
    assert gh.create_comment(1, "hi") == 9
    assert len(seen) == 2 and sleeps == [wait]


def test_secondary_limit_backs_off_exponentially() -> None:
    limited = httpx.Response(403, text="secondary rate limit")
    gh, _ = client(flaky(limited, limited, OK_COMMENT), max_wait_s=600)
    assert gh.create_comment(1, "hi") == 9
    assert sleeps == [60.0, 120.0]


def test_long_rate_limit_fails_fast() -> None:
    reset = str(int(NOW) + 3600)
    limited = httpx.Response(
        403, headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset": reset}
    )
    gh, seen = client(flaky(limited, OK_COMMENT))
    with pytest.raises(GitHubError, match="longer than the 90s"):
        gh.create_comment(1, "hi")
    assert len(seen) == 1 and sleeps == []


def test_rate_limit_gives_up_after_max_retries() -> None:
    gh, seen = client(lambda req: httpx.Response(429, headers={"retry-after": "1"}), max_retries=2)
    with pytest.raises(GitHubError, match="gave up"):
        gh.get_issue(1)
    assert len(seen) == 3 and sleeps == [1.0, 1.0]


def test_unparseable_retry_after_uses_the_documented_minute() -> None:
    limited = httpx.Response(429, headers={"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"})
    gh, _ = client(flaky(limited, OK_COMMENT))
    assert gh.create_comment(1, "hi") == 9
    assert sleeps == [60.0]


def test_server_errors_retry_reads_but_not_creates() -> None:
    gh, seen = client(
        flaky(httpx.Response(502), httpx.Response(200, json={"default_branch": "dev"}))
    )
    assert gh.default_branch() == "dev"
    assert len(seen) == 2 and sleeps == [1.0]
    # A 502 on POST may come after GitHub created the comment: resending could post it twice.
    gh2, seen2 = client(flaky(httpx.Response(502), OK_COMMENT))
    with pytest.raises(GitHubError) as info:
        gh2.create_comment(1, "hi")
    assert info.value.status == 502 and len(seen2) == 1


def test_network_errors_retry_only_idempotent_calls() -> None:
    calls = {"n": 0}

    def drops_once(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ReadTimeout("slow", request=req)
        if req.method == "POST":
            return OK_COMMENT
        return httpx.Response(204)

    gh, _ = client(drops_once)
    gh.update_comment(5, "x")  # PATCH: retried
    assert calls["n"] == 2
    calls["n"] = 0
    with pytest.raises(GitHubError, match="slow"):
        gh.create_comment(1, "hi")  # POST: not retried
    assert calls["n"] == 1


def test_branch_exists() -> None:
    gh, _ = client(lambda req: httpx.Response(200, json={"ref": "x"}))
    assert gh.branch_exists("x")
    gh2, _ = client(lambda req: httpx.Response(404, json={}))
    assert not gh2.branch_exists("x")


def test_commit_files_and_pull_request() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        path, method = req.url.path, req.method
        if path == "/repos/o/r" and method == "GET":
            return httpx.Response(200, json={"default_branch": "main"})
        if path == "/repos/o/r/git/ref/heads/main":
            return httpx.Response(200, json={"object": {"sha": "base"}})
        if path == "/repos/o/r/git/commits/base":
            return httpx.Response(200, json={"tree": {"sha": "basetree"}})
        if path == "/repos/o/r/git/blobs":
            body = json.loads(req.content)
            return httpx.Response(
                201, json={"sha": "blob-" + base64.b64decode(body["content"]).decode()}
            )
        if path == "/repos/o/r/git/trees":
            return httpx.Response(201, json={"sha": "newtree"})
        if path == "/repos/o/r/git/commits":
            return httpx.Response(201, json={"sha": "newcommit"})
        if path == "/repos/o/r/git/refs":
            return httpx.Response(201, json={})
        if path == "/repos/o/r/pulls":
            return httpx.Response(201, json={"number": 9, "html_url": "https://gh/pull/9"})
        raise AssertionError(path)

    gh, seen = client(handler)
    assert gh.default_branch() == "main"
    sha = gh.commit_files("main", "fix/1", {"b.py": "B", "a.py": "A"}, "msg")
    assert sha == "newcommit"
    tree = json.loads(next(r for r in seen if r.url.path.endswith("/trees")).content)
    assert tree["base_tree"] == "basetree"
    assert [e["path"] for e in tree["tree"]] == ["a.py", "b.py"]
    assert tree["tree"][0]["sha"] == "blob-A"
    commit = json.loads(next(r for r in seen if r.url.path.endswith("/git/commits")).content)
    assert commit == {"message": "msg", "tree": "newtree", "parents": ["base"]}
    ref = json.loads(seen[-1].content)
    assert ref == {"ref": "refs/heads/fix/1", "sha": "newcommit"}
    pr = gh.create_pull_request("fix/1", "main", "T", "B", draft=True)
    assert (pr.number, pr.url) == (9, "https://gh/pull/9")
    assert json.loads(seen[-1].content)["draft"] is True
    gh.close()
