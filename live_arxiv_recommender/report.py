"""Build the machine-readable summary and the human-readable report."""

from __future__ import annotations

from collections import Counter
from typing import Sequence

from .client import Paper
from .evaluate import cold_start_slices, error_analysis, evaluate_all_seeds
from .recommender import METHODS, content_ranking
from .tfidf import TfidfIndex

METHOD_LABELS = {
    "content_tfidf": "Content TF-IDF cosine",
    "recency": "Recency baseline",
    "category_popularity": "Category popularity baseline",
}

RELEVANCE_PROXY_NOTE = (
    "No real user click, save, or citation data exists in the arXiv API, "
    "so none is invented. Relevance is a category-based proxy from real "
    "catalogue metadata: gain 2 when a candidate shares the seed primary "
    "category, gain 1 when it shares any other category, gain 0 otherwise. "
    "NDCG, recall, and precision therefore measure topical neighbourhood "
    "recovery, not reader satisfaction."
)


def build_summary(
    papers: Sequence[Paper],
    metadata: dict,
    index: TfidfIndex,
    k: int,
    example_seed_index: int = 0,
) -> dict:
    """Run the full evaluation and assemble the summary dictionary."""
    aggregate, per_seed = evaluate_all_seeds(papers, index, k)
    slices = cold_start_slices(papers, per_seed)
    errors = error_analysis(papers, per_seed, k)

    seed = papers[example_seed_index]
    example_recommendations = [
        {
            "rank": rank + 1,
            "arxiv_id": papers[position].arxiv_id,
            "title": papers[position].title,
            "primary_category": papers[position].primary_category,
            "cosine_similarity": round(score, 6),
            "url": papers[position].url,
        }
        for rank, (position, score) in enumerate(
            content_ranking(papers, index, example_seed_index, k)
        )
    ]

    published_dates = [paper.published for paper in papers]
    return {
        "project": "live-arxiv-recommender",
        "data_source": metadata,
        "catalogue": {
            "papers": len(papers),
            "primary_category_counts": dict(
                sorted(Counter(p.primary_category for p in papers).items())
            ),
            "published_range_utc": {
                "earliest": min(published_dates).isoformat(),
                "latest": max(published_dates).isoformat(),
            },
            "tfidf_vocabulary_size": index.vocabulary_size,
        },
        "evaluation": {
            "k": k,
            "seeds_evaluated": len(per_seed),
            "relevance_proxy": RELEVANCE_PROXY_NOTE,
            "methods": {
                method: {
                    f"ndcg_at_{k}_mean": round(aggregate[method]["ndcg"], 6),
                    f"ndcg_at_{k}_median": round(
                        aggregate[method]["ndcg_median"], 6
                    ),
                    f"recall_at_{k}_mean": round(aggregate[method]["recall"], 6),
                    f"precision_at_{k}_mean": round(
                        aggregate[method]["precision"], 6
                    ),
                }
                for method in METHODS
            },
        },
        "cold_start_slices": slices,
        "error_analysis": errors,
        "example": {
            "seed_arxiv_id": seed.arxiv_id,
            "seed_title": seed.title,
            "seed_primary_category": seed.primary_category,
            "seed_url": seed.url,
            "recommendations": example_recommendations,
        },
        "limitations": [
            "Relevance is a category-based proxy, not reader behaviour.",
            "The catalogue is a recent-papers window, so results shift as "
            "new papers arrive and old ones leave the window.",
            "TF-IDF is lexical: synonyms and paraphrases with no shared "
            "terms score zero even when topically close.",
            "Category labels are author-assigned and coarse, so a gain-0 "
            "recommendation can still be genuinely useful to a reader.",
            "Recall@k is bounded by catalogue size: with many relevant "
            "papers, even a perfect top-k recovers a small fraction.",
            "The category-popularity baseline ranks by the same category "
            "signal that defines the relevance proxy, so it has a "
            "structural advantage in this evaluation. The content method "
            "never sees category labels. Treat the baseline score as a "
            "proxy-alignment ceiling check, not proof that popularity "
            "ranking serves readers better.",
            "The query matches any listed category, so cross-listed "
            "papers appear whose primary category is outside the queried "
            "set. That is real catalogue behaviour, kept and reported.",
        ],
    }


def _fmt(value: float) -> str:
    return f"{value:.4f}"


def render_markdown(summary: dict) -> str:
    """Render report.md from the summary dictionary."""
    source = summary["data_source"]
    catalogue = summary["catalogue"]
    evaluation = summary["evaluation"]
    k = evaluation["k"]
    lines: list[str] = []
    lines.append("# Live arXiv recommender - run report")
    lines.append("")
    lines.append("## Data source")
    lines.append("")
    lines.append(f"- Source: {source['source']}")
    lines.append(f"- Query URL: {source['source_url']}")
    lines.append(f"- Retrieved at (UTC): {source['retrieved_at_utc']}")
    lines.append(
        f"- Categories queried: {', '.join(source['categories_queried'])}"
    )
    lines.append(
        f"- Papers in catalogue: {catalogue['papers']} "
        f"(raw entries {source['raw_entries_returned']}, "
        f"duplicates removed {source['duplicates_removed']})"
    )
    lines.append(
        "- Published range (UTC): "
        f"{catalogue['published_range_utc']['earliest']} to "
        f"{catalogue['published_range_utc']['latest']}"
    )
    lines.append(
        f"- TF-IDF vocabulary size: {catalogue['tfidf_vocabulary_size']}"
    )
    lines.append(
        "- Primary category counts: "
        + ", ".join(
            f"{name} {count}"
            for name, count in catalogue["primary_category_counts"].items()
        )
    )
    lines.append("")
    lines.append("## Evaluation setup")
    lines.append("")
    lines.append(evaluation["relevance_proxy"])
    lines.append("")
    lines.append(
        f"Every catalogue paper was used once as a seed "
        f"({evaluation['seeds_evaluated']} seeds), ranking the rest of the "
        f"catalogue. Metrics are means over seeds at k = {k}."
    )
    lines.append("")
    lines.append(
        f"| Method | NDCG@{k} mean | NDCG@{k} median | Recall@{k} mean "
        f"| Precision@{k} mean |"
    )
    lines.append("| --- | --- | --- | --- | --- |")
    for method in METHODS:
        metrics = evaluation["methods"][method]
        lines.append(
            f"| {METHOD_LABELS[method]} "
            f"| {_fmt(metrics[f'ndcg_at_{k}_mean'])} "
            f"| {_fmt(metrics[f'ndcg_at_{k}_median'])} "
            f"| {_fmt(metrics[f'recall_at_{k}_mean'])} "
            f"| {_fmt(metrics[f'precision_at_{k}_mean'])} |"
        )
    lines.append("")
    lines.append("## Reading these results")
    lines.append("")
    content = evaluation["methods"]["content_tfidf"]
    recency = evaluation["methods"]["recency"]
    popularity = evaluation["methods"]["category_popularity"]
    lines.append(
        f"- Content TF-IDF beats the recency baseline on NDCG@{k} "
        f"({_fmt(content[f'ndcg_at_{k}_mean'])} against "
        f"{_fmt(recency[f'ndcg_at_{k}_mean'])}), which is the comparison "
        "that shows text similarity carries topical signal."
    )
    lines.append(
        f"- The category-popularity baseline scores "
        f"{_fmt(popularity[f'ndcg_at_{k}_mean'])}, ahead of content. "
        "That baseline ranks by the same category signal used to define "
        "the relevance proxy, while the content method never sees "
        "category labels, so the baseline has a structural advantage "
        "here. Read its score as a proxy-alignment check, not as proof "
        "that popularity ranking serves readers better."
    )
    lines.append(
        "- The query matches any listed category, so cross-listed papers "
        "appear whose primary category sits outside the queried set. "
        "They are kept, because that is how the live catalogue behaves."
    )
    lines.append("")
    lines.append("## Cold-start slices")
    lines.append("")
    slices = summary["cold_start_slices"]
    for name, definition in slices["definitions"].items():
        lines.append(f"- {name}: {definition}")
    lines.append("")
    lines.append(
        f"| Slice | Seeds | Content NDCG@{k} | Recency NDCG@{k} "
        f"| Category popularity NDCG@{k} |"
    )
    lines.append("| --- | --- | --- | --- | --- |")
    for name in (
        "all_seeds",
        "newest_decile",
        "short_abstract_quartile",
        "rare_primary_category",
    ):
        row = slices[name]
        lines.append(
            f"| {name} | {row['seed_count']} "
            f"| {_fmt(row['content_tfidf']['ndcg_mean'])} "
            f"| {_fmt(row['recency']['ndcg_mean'])} "
            f"| {_fmt(row['category_popularity']['ndcg_mean'])} |"
        )
    lines.append("")
    lines.append("## Error analysis")
    lines.append("")
    errors = summary["error_analysis"]
    lines.append(
        f"- Seeds with zero relevant papers in the content top-{k}: "
        f"{errors['zero_hit_seeds']} "
        f"({_fmt(errors['zero_hit_seed_rate'])} of seeds)"
    )
    split = errors["abstract_length_split"]
    lines.append(
        f"- Median abstract length: {split['median_abstract_tokens']} tokens. "
        f"Content NDCG@{k} at or below median: "
        f"{_fmt(split['at_or_below_median_ndcg_mean'])}; above median: "
        f"{_fmt(split['above_median_ndcg_mean'])}"
    )
    lines.append("")
    neighbours = errors["mean_relevant_neighbours"]
    lines.append(
        "- Mean relevant neighbours per seed under the proxy: "
        f"{neighbours['all_seeds']:.1f} overall, "
        f"{neighbours['rare_primary_category_seeds']:.1f} for "
        "rare-primary-category seeds. Rare-primary seeds are usually "
        "cross-listed into large categories, so gain-1 neighbours stay "
        "plentiful and the slice is easier than its name suggests - do "
        "not read a strong rare-slice score as cold start being solved."
    )
    lines.append("")
    lines.append("Most frequent non-relevant category pairs in the content "
                 f"top-{k} (seed primary -> recommended primary):")
    lines.append("")
    for item in errors["top_category_confusions"]:
        lines.append(
            f"- {item['pair']}: {item['non_relevant_in_top_k']} slots"
        )
    lines.append("")
    lines.append("Worst seeds by content NDCG:")
    lines.append("")
    for seed in errors["worst_seeds"]:
        lines.append(
            f"- {seed['arxiv_id']} [{seed['primary_category']}] "
            f"NDCG {_fmt(seed['content_ndcg'])}, "
            f"precision {_fmt(seed['content_precision'])}, "
            f"abstract tokens {seed['abstract_tokens']} - {seed['title']}"
        )
    lines.append("")
    lines.append("Best seeds by content NDCG:")
    lines.append("")
    for seed in errors["best_seeds"]:
        lines.append(
            f"- {seed['arxiv_id']} [{seed['primary_category']}] "
            f"NDCG {_fmt(seed['content_ndcg'])}, "
            f"precision {_fmt(seed['content_precision'])} - {seed['title']}"
        )
    lines.append("")
    lines.append("Content NDCG by seed primary category:")
    lines.append("")
    for category, values in errors["per_primary_category"].items():
        lines.append(
            f"- {category}: {values['papers']} papers, "
            f"NDCG {_fmt(values['content_ndcg_mean'])}"
        )
    lines.append("")
    lines.append("## Example recommendations")
    lines.append("")
    example = summary["example"]
    lines.append(
        f"Seed: {example['seed_arxiv_id']} "
        f"[{example['seed_primary_category']}] {example['seed_title']} "
        f"({example['seed_url']})"
    )
    lines.append("")
    for item in example["recommendations"]:
        lines.append(
            f"{item['rank']}. {item['arxiv_id']} "
            f"[{item['primary_category']}] "
            f"cosine {_fmt(item['cosine_similarity'])} - {item['title']}"
        )
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    for limitation in summary["limitations"]:
        lines.append(f"- {limitation}")
    lines.append("")
    return "\n".join(lines)
