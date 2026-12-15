from triage_agent.models import Issue
from triage_agent.similarity import IssueIndex, tokenize

ISSUES = [
    Issue(
        number=1,
        title="truncate output is longer than width",
        body="truncate('abcdefghij', 6) returns 9 characters with the suffix",
    ),
    Issue(number=2, title="Add mode() to stats", body="most common value"),
    Issue(number=3, title="parse_bool rejects capitalised Yes", body="case-insensitive please"),
    Issue(number=4, title="Pull request", body="truncate", is_pull_request=True),
]


def test_tokenize_drops_stopwords_and_stems() -> None:
    assert tokenize("The values are being returned") == ["valu", "return"]


def test_search_ranks_the_duplicate_first() -> None:
    index = IssueIndex(ISSUES)
    query = Issue(
        number=9,
        title="truncate result exceeds the width",
        body="suffix makes it longer than width",
    )
    matches = index.search(query, limit=3)
    assert matches[0].issue.number == 1
    assert 0 < matches[0].score <= 1
    assert all(m.issue.number != 4 for m in matches)


def test_search_excludes_self_and_handles_no_overlap() -> None:
    index = IssueIndex(ISSUES)
    assert index.search(ISSUES[0], exclude=1) == [] or all(
        m.issue.number != 1 for m in index.search(ISSUES[0], exclude=1)
    )
    assert index.search("zebra quantum") == []


def test_identical_issue_scores_one() -> None:
    index = IssueIndex(ISSUES)
    twin = Issue(number=10, title=ISSUES[1].title, body=ISSUES[1].body)
    assert index.search(twin)[0].score == 1.0


def test_empty_index() -> None:
    assert IssueIndex([]).search("anything") == []
