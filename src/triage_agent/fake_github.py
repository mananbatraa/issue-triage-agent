"""In-memory GitHub used by tests, the eval harness and `--offline` runs."""

from __future__ import annotations

from dataclasses import dataclass, field

from .github import GitHubError, PullRequest
from .models import Comment, Issue


@dataclass
class FakeGitHub:
    issues: dict[int, Issue] = field(default_factory=dict)
    branches: dict[str, dict[str, str]] = field(default_factory=lambda: {"main": {}})
    pulls: list[dict[str, object]] = field(default_factory=list)
    closed: dict[int, str] = field(default_factory=dict)
    calls: list[tuple[str, object]] = field(default_factory=list)
    main_branch: str = "main"
    _next_comment_id: int = 1000

    @classmethod
    def with_issues(cls, issues: list[Issue]) -> FakeGitHub:
        return cls(issues={issue.number: issue for issue in issues})

    def _issue(self, number: int) -> Issue:
        try:
            return self.issues[number]
        except KeyError:
            raise GitHubError(f"issue {number} not found", 404) from None

    def get_issue(self, number: int) -> Issue:
        return self._issue(number)

    def list_issues(self, limit: int = 300) -> list[Issue]:
        return sorted(self.issues.values(), key=lambda i: -i.number)[:limit]

    def add_labels(self, number: int, labels: list[str]) -> None:
        issue = self._issue(number)
        merged = tuple(dict.fromkeys([*issue.labels, *labels]))
        self.issues[number] = issue.model_copy(update={"labels": merged})
        self.calls.append(("add_labels", (number, tuple(labels))))

    def remove_label(self, number: int, label: str) -> None:
        issue = self._issue(number)
        labels = tuple(name for name in issue.labels if name != label)
        self.issues[number] = issue.model_copy(update={"labels": labels})
        self.calls.append(("remove_label", (number, label)))

    def create_comment(self, number: int, body: str) -> int:
        issue = self._issue(number)
        self._next_comment_id += 1
        comment = Comment(
            id=self._next_comment_id, author="triage-agent[bot]", body=body, author_is_bot=True
        )
        self.issues[number] = issue.model_copy(update={"comments": (*issue.comments, comment)})
        self.calls.append(("create_comment", (number, body)))
        return comment.id

    def update_comment(self, comment_id: int, body: str) -> None:
        for number, issue in self.issues.items():
            for index, comment in enumerate(issue.comments):
                if comment.id == comment_id:
                    updated = list(issue.comments)
                    updated[index] = comment.model_copy(update={"body": body})
                    self.issues[number] = issue.model_copy(update={"comments": tuple(updated)})
                    self.calls.append(("update_comment", (comment_id, body)))
                    return
        raise GitHubError(f"comment {comment_id} not found", 404)

    def close_issue(self, number: int, reason: str) -> None:
        issue = self._issue(number)
        self.issues[number] = issue.model_copy(update={"state": "closed"})
        self.closed[number] = reason
        self.calls.append(("close_issue", (number, reason)))

    def default_branch(self) -> str:
        return self.main_branch

    def branch_exists(self, branch: str) -> bool:
        return branch in self.branches

    def commit_files(
        self, base_branch: str, new_branch: str, files: dict[str, str], message: str
    ) -> str:
        if base_branch not in self.branches:
            raise GitHubError(f"branch {base_branch} not found", 404)
        if new_branch in self.branches:
            raise GitHubError(f"branch {new_branch} exists", 422)
        self.branches[new_branch] = {**self.branches[base_branch], **files}
        self.calls.append(("commit_files", (new_branch, tuple(sorted(files)), message)))
        return f"sha-{len(self.branches)}"

    def create_pull_request(
        self, head: str, base: str, title: str, body: str, draft: bool
    ) -> PullRequest:
        number = 5000 + len(self.pulls) + 1
        self.pulls.append(
            {
                "number": number,
                "head": head,
                "base": base,
                "title": title,
                "body": body,
                "draft": draft,
            }
        )
        self.calls.append(("create_pull_request", (head, title)))
        return PullRequest(number=number, url=f"https://github.com/o/r/pull/{number}")

    @property
    def write_calls(self) -> list[tuple[str, object]]:
        return list(self.calls)
