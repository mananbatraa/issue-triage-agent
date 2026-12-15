"""Duplicate candidate search: TF-IDF cosine similarity over issue titles and bodies.

The LLM makes the final duplicate call; this index only decides which issues it gets to see.
Scores are cosine similarities in [0, 1], so a threshold means the same thing on any corpus.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .models import Issue

_TOKEN = re.compile(r"[a-z0-9_]+")
_STOP = frozenset(
    re.findall(
        r"[a-z]+",
        "a an the and or but if then else of to in on at by for with from as is are was were be "
        "been being it its this that these those i you he she we they me my our your their them "
        "not no can could should would will just when what which who how why do does did doing "
        "have has had there here so than too very also into out up down over under again some any "
        "all more most such only own same both each few other am get got using use used after "
        "before while about please",
    )
)


def _stem(token: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1]


def _terms(issue: Issue) -> Counter[str]:
    counts = Counter(tokenize(issue.title))
    counts = counts + counts  # title terms count double
    counts.update(tokenize(issue.body[:4000]))
    return counts


@dataclass(frozen=True)
class Match:
    issue: Issue
    score: float


class IssueIndex:
    def __init__(self, issues: list[Issue]) -> None:
        self._issues = [i for i in issues if not i.is_pull_request]
        self._terms = [_terms(i) for i in self._issues]
        df: Counter[str] = Counter()
        for terms in self._terms:
            df.update(terms.keys())
        n = len(self._issues) + 1
        self._idf = {term: math.log(n / count) + 1.0 for term, count in df.items()}
        self._vectors = [self._vector(t) for t in self._terms]

    def _vector(self, terms: Counter[str]) -> dict[str, float]:
        vec = {t: (1.0 + math.log(c)) * self._idf.get(t, 1.0) for t, c in terms.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query: Issue | str, limit: int = 5, exclude: int | None = None) -> list[Match]:
        if isinstance(query, str):
            query = Issue(number=-1, title=query)
        qvec = self._vector(_terms(query))
        scored: list[Match] = []
        for issue, vec in zip(self._issues, self._vectors, strict=True):
            if issue.number in (exclude, query.number):
                continue
            score = sum(w * vec.get(t, 0.0) for t, w in qvec.items())
            if score > 0:
                scored.append(Match(issue, round(score, 4)))
        scored.sort(key=lambda m: (-m.score, m.issue.number))
        return scored[:limit]
