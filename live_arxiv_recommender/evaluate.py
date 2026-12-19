"""Offline evaluation against a transparent category-based relevance proxy.

There is no real user click, save, or citation data in the arXiv API, so
no such signal is invented here. Relevance is defined from real catalogue
metadata only:

- gain 2: candidate shares the seed primary category
- gain 1: candidate shares some other category with the seed
- gain 0: no shared category

NDCG@k uses these graded gains. Recall@k and precision@k treat gain >= 1
as relevant. This measures whether content similarity recovers topical
neighbourhoods better than the baselines. It does not measure reader
satisfaction, and the report says so in plain words.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter
from typing import Sequence

from .client import Paper
from .recommender import METHODS, rank_all_methods
from .tfidf import TfidfIndex, tokenise


def relevance_gain(seed: Paper, candidate: Paper) -> int:
    if candidate.primary_category == seed.primary_category:
        return 2
    if set(candidate.categories) & set(seed.categories):
        return 1
    return 0


def dcg(gains: Sequence[int]) -> float:
    return sum(
        gain / math.log2(rank + 2) for rank, gain in enumerate(gains)
    )


def ndcg_at_k(
    ranked_positions: Sequence[int],
    seed_index: int,
    papers: Sequence[Paper],
    k: int,
) -> float:
    seed = papers[seed_index]
    gains = [relevance_gain(seed, papers[position]) for position in ranked_positions[:k]]
    ideal_gains = sorted(
        (
            relevance_gain(seed, papers[position])
            for position in range(len(papers))
            if position != seed_index
        ),
        reverse=True,
    )[:k]
    ideal = dcg(ideal_gains)
    if ideal == 0.0:
        return 0.0
    return dcg(gains) / ideal


def recall_precision_at_k(
    ranked_positions: Sequence[int],
    seed_index: int,
    papers: Sequence[Paper],
    k: int,
) -> tuple[float, float]:
    seed = papers[seed_index]
    total_relevant = sum(
        1
        for position in range(len(papers))
        if position != seed_index and relevance_gain(seed, papers[position]) >= 1
    )
    hits = sum(
        1
        for position in ranked_positions[:k]
        if relevance_gain(seed, papers[position]) >= 1
    )
    recall = hits / total_relevant if total_relevant else 0.0
    precision = hits / k if k else 0.0
    return recall, precision


def evaluate_all_seeds(
    papers: Sequence[Paper], index: TfidfIndex, k: int
) -> tuple[dict, list[dict]]:
    """Score every paper as a seed. Returns aggregate and per-seed rows."""
    per_seed: list[dict] = []
    for seed_index, seed in enumerate(papers):
        rankings = rank_all_methods(papers, index, seed_index, k)
        row: dict = {
            "arxiv_id": seed.arxiv_id,
            "primary_category": seed.primary_category,
            "abstract_tokens": len(tokenise(seed.abstract)),
            "published": seed.published.isoformat(),
            "methods": {},
        }
        for method in METHODS:
            positions = [position for position, _ in rankings[method]]
            recall, precision = recall_precision_at_k(
                positions, seed_index, papers, k
            )
            row["methods"][method] = {
                "ndcg": ndcg_at_k(positions, seed_index, papers, k),
                "recall": recall,
                "precision": precision,
                "top_ids": [papers[position].arxiv_id for position in positions],
            }
        per_seed.append(row)

    aggregate: dict = {}
    for method in METHODS:
        aggregate[method] = {
            metric: statistics.fmean(
                row["methods"][method][metric] for row in per_seed
            )
            for metric in ("ndcg", "recall", "precision")
        }
        aggregate[method]["ndcg_median"] = statistics.median(
            row["methods"][method]["ndcg"] for row in per_seed
        )
    return aggregate, per_seed


def _slice_summary(rows: Sequence[dict]) -> dict:
    summary: dict = {"seed_count": len(rows)}
    for method in METHODS:
        summary[method] = {
            "ndcg_mean": (
                statistics.fmean(row["methods"][method]["ndcg"] for row in rows)
                if rows
                else 0.0
            ),
            "precision_mean": (
                statistics.fmean(
                    row["methods"][method]["precision"] for row in rows
                )
                if rows
                else 0.0
            ),
        }
    return summary


def cold_start_slices(
    papers: Sequence[Paper], per_seed: Sequence[dict]
) -> dict:
    """Slice seed performance where a recommender is expected to struggle.

    - newest_decile: the 10 percent most recently published seeds, which
      have had no time to accumulate any external signal.
    - short_abstract_quartile: bottom quartile by abstract token count,
      where the content vector is thinnest.
    - rare_primary_category: seeds whose primary category has at most 5
      papers in the catalogue, so few relevant neighbours exist.
    """
    by_id = {row["arxiv_id"]: row for row in per_seed}
    ordered_by_date = sorted(papers, key=lambda paper: paper.published)
    decile_size = max(1, len(papers) // 10)
    newest = ordered_by_date[-decile_size:]

    token_counts = sorted(row["abstract_tokens"] for row in per_seed)
    quartile_cut = token_counts[max(0, len(token_counts) // 4 - 1)]
    short_rows = [
        row for row in per_seed if row["abstract_tokens"] <= quartile_cut
    ]

    primary_counts = Counter(paper.primary_category for paper in papers)
    rare_rows = [
        by_id[paper.arxiv_id]
        for paper in papers
        if primary_counts[paper.primary_category] <= 5
    ]

    return {
        "definitions": {
            "newest_decile": "10 percent most recently published seed papers",
            "short_abstract_quartile": (
                f"seed abstract token count at or below the first quartile "
                f"cut of {quartile_cut} tokens"
            ),
            "rare_primary_category": (
                "seed primary category has at most 5 papers in the catalogue"
            ),
        },
        "newest_decile": _slice_summary(
            [by_id[paper.arxiv_id] for paper in newest]
        ),
        "short_abstract_quartile": _slice_summary(short_rows),
        "rare_primary_category": _slice_summary(rare_rows),
        "all_seeds": _slice_summary(list(per_seed)),
    }


def error_analysis(
    papers: Sequence[Paper], per_seed: Sequence[dict], k: int
) -> dict:
    """Real failure findings from this run, not generic commentary."""
    by_id = {paper.arxiv_id: paper for paper in papers}
    ranked_by_content = sorted(
        per_seed, key=lambda row: row["methods"]["content_tfidf"]["ndcg"]
    )
    worst = ranked_by_content[:5]
    best = ranked_by_content[-5:][::-1]

    def describe(row: dict) -> dict:
        paper = by_id[row["arxiv_id"]]
        top = row["methods"]["content_tfidf"]["top_ids"]
        return {
            "arxiv_id": paper.arxiv_id,
            "title": paper.title,
            "primary_category": paper.primary_category,
            "categories": list(paper.categories),
            "abstract_tokens": row["abstract_tokens"],
            "content_ndcg": row["methods"]["content_tfidf"]["ndcg"],
            "content_precision": row["methods"]["content_tfidf"]["precision"],
            "recency_ndcg": row["methods"]["recency"]["ndcg"],
            "top_recommendation_categories": [
                by_id[top_id].primary_category for top_id in top
            ],
        }

    confusion: Counter[str] = Counter()
    zero_hit_seeds = 0
    for row in per_seed:
        seed = by_id[row["arxiv_id"]]
        top = row["methods"]["content_tfidf"]["top_ids"]
        hits = 0
        for top_id in top:
            candidate = by_id[top_id]
            if relevance_gain(seed, candidate) >= 1:
                hits += 1
            else:
                confusion[
                    f"{seed.primary_category} -> {candidate.primary_category}"
                ] += 1
        if hits == 0:
            zero_hit_seeds += 1

    token_counts = [row["abstract_tokens"] for row in per_seed]
    median_tokens = statistics.median(token_counts)
    short_rows = [
        row for row in per_seed if row["abstract_tokens"] <= median_tokens
    ]
    long_rows = [
        row for row in per_seed if row["abstract_tokens"] > median_tokens
    ]

    def mean_ndcg(rows: Sequence[dict]) -> float:
        return (
            statistics.fmean(
                row["methods"]["content_tfidf"]["ndcg"] for row in rows
            )
            if rows
            else 0.0
        )

    def mean_relevant_neighbours(rows: Sequence[dict]) -> float:
        counts = []
        for row in rows:
            seed = by_id[row["arxiv_id"]]
            counts.append(
                sum(
                    1
                    for paper in papers
                    if paper.arxiv_id != seed.arxiv_id
                    and relevance_gain(seed, paper) >= 1
                )
            )
        return statistics.fmean(counts) if counts else 0.0

    primary_counts = Counter(paper.primary_category for paper in papers)
    rare_rows = [
        row
        for row in per_seed
        if primary_counts[row["primary_category"]] <= 5
    ]
    per_category: dict[str, dict] = {}
    for category, count in sorted(primary_counts.items()):
        rows = [row for row in per_seed if row["primary_category"] == category]
        per_category[category] = {
            "papers": count,
            "content_ndcg_mean": mean_ndcg(rows),
        }

    return {
        "k": k,
        "worst_seeds": [describe(row) for row in worst],
        "best_seeds": [describe(row) for row in best],
        "zero_hit_seeds": zero_hit_seeds,
        "zero_hit_seed_rate": zero_hit_seeds / len(per_seed) if per_seed else 0.0,
        "top_category_confusions": [
            {"pair": pair, "non_relevant_in_top_k": count}
            for pair, count in confusion.most_common(10)
        ],
        "abstract_length_split": {
            "median_abstract_tokens": median_tokens,
            "at_or_below_median_ndcg_mean": mean_ndcg(short_rows),
            "above_median_ndcg_mean": mean_ndcg(long_rows),
        },
        "per_primary_category": per_category,
        "mean_relevant_neighbours": {
            "all_seeds": mean_relevant_neighbours(list(per_seed)),
            "rare_primary_category_seeds": mean_relevant_neighbours(rare_rows),
        },
    }
