"""Okapi BM25 over corpus sections. Small on purpose: no index server, no embeddings."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable

from jarvis.corpus import Section

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    """
    a an and any are as at be been before by can do does each every for from has have how if in
    is it its long many may me more much must my of on or per should than that the their them
    then there these they this to until was were what when where which who whom whose why will
    with within would you your we our i
    """.split()
)


def stem(token: str) -> str:
    """Conservative suffix stripping: enough to match 'audited' with 'audits'."""
    for suffix, keep in (("ations", 4), ("ation", 4), ("ing", 4), ("ies", 3), ("ed", 4), ("es", 4)):
        if token.endswith(suffix) and len(token) - len(suffix) >= keep:
            return token[: -len(suffix)]
    if token.endswith("s") and not token.endswith("ss") and len(token) > 3:
        token = token[:-1]
    if token.endswith("e") and len(token) > 4:
        token = token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25Index:
    def __init__(
        self,
        sections: Iterable[Section],
        titles: dict[str, str] | None = None,
        k1: float = 1.4,
        b: float = 0.6,
    ) -> None:
        self._sections = list(sections)
        self._k1, self._b = k1, b
        titles = titles or {}
        self._tf = [
            Counter(tokenize(f"{titles.get(s.doc_id, '')} {s.title} {s.title} {s.text}"))
            for s in self._sections
        ]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg = sum(self._len) / len(self._len) if self._len else 0.0
        self._df = Counter(term for tf in self._tf for term in tf)

    def idf(self, term: str) -> float:
        n, df = len(self._sections), self._df.get(term, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int = 5) -> list[tuple[Section, float]]:
        terms = set(tokenize(query))
        scored: list[tuple[Section, float]] = []
        for section, tf, length in zip(self._sections, self._tf, self._len, strict=True):
            score = 0.0
            for term in terms & tf.keys():
                norm = self._k1 * (1 - self._b + self._b * length / self._avg)
                score += self.idf(term) * tf[term] * (self._k1 + 1) / (tf[term] + norm)
            if score > 0:
                scored.append((section, score))
        scored.sort(key=lambda item: (-item[1], item[0].doc_id, item[0].section))
        return scored[:top_k]
