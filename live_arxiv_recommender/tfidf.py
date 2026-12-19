"""TF-IDF vectoriser written from scratch on the standard library only.

Choices, stated plainly:
- Tokens are lowercase alphanumeric runs of length at least 2 that are
  not pure numbers and not in a small English stopword list.
- Term frequency is sublinear: 1 + log(count).
- Inverse document frequency is smoothed: log((1 + N) / (1 + df)) + 1.
- Vectors are sparse dicts, L2-normalised, so cosine similarity is a
  plain dot product over shared terms.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Sequence

from .errors import EmptyVocabularyError

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    """
    a an and are as at be by for from has have in into is it its of on or
    our that the their this to use used using via we were will with within
    without these those than then such can also more most other over under
    between each both all any not no but if when which while where who whom
    how what there here been being do does did done i you he she they them
    his her hers ours yours mine me him us my your yours
    """.split()
)


def tokenise(text: str) -> list[str]:
    """Split text into content tokens."""
    tokens = []
    for token in TOKEN_PATTERN.findall(text.lower()):
        if len(token) < 2 or token.isdigit() or token in STOPWORDS:
            continue
        tokens.append(token)
    return tokens


class TfidfIndex:
    """Fitted TF-IDF model over a fixed document collection."""

    def __init__(self) -> None:
        self.idf: dict[str, float] = {}
        self.vectors: list[dict[str, float]] = []
        self.document_count: int = 0

    @property
    def vocabulary_size(self) -> int:
        return len(self.idf)

    def fit(self, documents: Sequence[str]) -> "TfidfIndex":
        if not documents:
            raise EmptyVocabularyError("Cannot fit TF-IDF on zero documents")
        tokenised = [tokenise(document) for document in documents]
        document_frequency: Counter[str] = Counter()
        for tokens in tokenised:
            document_frequency.update(set(tokens))
        if not document_frequency:
            raise EmptyVocabularyError(
                "TF-IDF vocabulary is empty after tokenisation"
            )
        total = len(documents)
        self.idf = {
            term: math.log((1 + total) / (1 + frequency)) + 1.0
            for term, frequency in document_frequency.items()
        }
        self.document_count = total
        self.vectors = [self._vectorise(tokens) for tokens in tokenised]
        return self

    def _vectorise(self, tokens: Sequence[str]) -> dict[str, float]:
        counts = Counter(token for token in tokens if token in self.idf)
        vector = {
            term: (1.0 + math.log(count)) * self.idf[term]
            for term, count in counts.items()
        }
        norm = math.sqrt(sum(weight * weight for weight in vector.values()))
        if norm == 0.0:
            return {}
        return {term: weight / norm for term, weight in vector.items()}

    def transform(self, text: str) -> dict[str, float]:
        """Vectorise new text against the fitted vocabulary."""
        return self._vectorise(tokenise(text))


def cosine(left: dict[str, float], right: dict[str, float]) -> float:
    """Cosine similarity of two L2-normalised sparse vectors."""
    if not left or not right:
        return 0.0
    if len(left) > len(right):
        left, right = right, left
    return sum(weight * right.get(term, 0.0) for term, weight in left.items())
