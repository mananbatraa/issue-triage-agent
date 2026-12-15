import base64
import json
from collections.abc import Callable

import httpx2 as httpx
import pytest

from triage_agent.github import GitHubError, RestGitHub

Handler = Callable[[httpx.Request], httpx.Response]


def client(handler: Handler) -> tuple[RestGitHub, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    return RestGitHub("o/r", "tok", transport=httpx.MockTransport(record)), seen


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
    gh, _ = client(lambda req: httpx.Response(403, text="rate limited"))
    with pytest.raises(GitHubError) as info:
        gh.get_issue(1)
    assert info.value.status == 403 and "rate limited" in str(info.value)
    gh2, _ = client(lambda req: httpx.Response(500, text="boom"))
    with pytest.raises(GitHubError):
        gh2.remove_label(1, "x")

    def broken(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=req)

    gh3, _ = client(broken)
    with pytest.raises(GitHubError, match="down"):
        gh3.default_branch()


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
