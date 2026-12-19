"""Ranking methods: content-based TF-IDF plus two honest baselines.

Baselines, labelled for what they are:
- recency: newest papers first. The arXiv API exposes no citation or
  click counts, so no true popularity signal exists in this source.
- category popularity: papers whose categories are most frequent in the
  live catalogue first, recency as tie-break. This is a catalogue
  frequency proxy, not reader popularity.
"""

from __future__ import annotations

from collections import Counter
from typing import Sequence

from .client import Paper
from .errors import ConfigError
from .tfidf import TfidfIndex, cosine

METHODS = ("content_tfidf", "recency", "category_popularity")


def _check_k(k: int, catalogue_size: int) -> None:
    if k < 1:
        raise ConfigError(f"k must be at least 1, got {k}")
    if catalogue_size < 2:
        raise ConfigError("Catalogue needs at least 2 papers to recommend")


def content_ranking(
    papers: Sequence[Paper], index: TfidfIndex, seed_index: int, k: int
) -> list[tuple[int, float]]:
    """Top-k papers by TF-IDF cosine to the seed, seed excluded."""
    _check_k(k, len(papers))
    seed_vector = index.vectors[seed_index]
    scored = [
        (position, cosine(seed_vector, index.vectors[position]))
        for position in range(len(papers))
        if position != seed_index
    ]
    scored.sort(key=lambda item: (-item[1], papers[item[0]].arxiv_id))
    return scored[:k]


def recency_ranking(
    papers: Sequence[Paper], seed_index: int, k: int
) -> list[tuple[int, float]]:
    """Top-k newest papers, seed excluded. Score is the publish epoch."""
    _check_k(k, len(papers))
    scored = [
        (position, papers[position].published.timestamp())
        for position in range(len(papers))
        if position != seed_index
    ]
    scored.sort(key=lambda item: (-item[1], papers[item[0]].arxiv_id))
    return scored[:k]


def category_popularity_ranking(
    papers: Sequence[Paper], seed_index: int, k: int
) -> list[tuple[int, float]]:
    """Top-k by summed catalogue frequency of the paper categories."""
    _check_k(k, len(papers))
    frequency: Counter[str] = Counter()
    for paper in papers:
        frequency.update(paper.categories)
    scored = [
        (
            position,
            float(sum(frequency[category] for category in papers[position].categories)),
        )
        for position in range(len(papers))
        if position != seed_index
    ]
    scored.sort(
        key=lambda item: (
            -item[1],
            -papers[item[0]].published.timestamp(),
            papers[item[0]].arxiv_id,
        )
    )
    return scored[:k]


def rank_all_methods(
    papers: Sequence[Paper], index: TfidfIndex, seed_index: int, k: int
) -> dict[str, list[tuple[int, float]]]:
    """Rankings from every method for one seed paper."""
    return {
        "content_tfidf": content_ranking(papers, index, seed_index, k),
        "recency": recency_ranking(papers, seed_index, k),
        "category_popularity": category_popularity_ranking(
            papers, seed_index, k
        ),
    }
