"""Command line entry point.

Example:
    python -m live_arxiv_recommender --max-results 200 --k 10

Fetches the live arXiv catalogue, evaluates all methods, and writes
summary.json plus report.md into the output directory. Any named error
stops the run with exit code 2 and a clear message - there is no
fallback to stale or bundled data.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .client import fetch_catalogue
from .errors import ConfigError, RecommenderError, UnknownPaperError
from .report import build_summary, render_markdown
from .tfidf import TfidfIndex

DEFAULT_CATEGORIES = ("cs.LG", "cs.AI", "cs.CL")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="live-arxiv-recommender",
        description=(
            "Content-based recommender over the live arXiv catalogue, "
            "evaluated against recency and category-popularity baselines."
        ),
    )
    parser.add_argument(
        "--categories",
        default=",".join(DEFAULT_CATEGORIES),
        help="Comma-separated arXiv categories (default: cs.LG,cs.AI,cs.CL)",
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=200,
        help="Catalogue size to request, 1 to 500 (default: 200)",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=10,
        help="Ranking depth for recommendations and metrics (default: 10)",
    )
    parser.add_argument(
        "--seed-id",
        default=None,
        help="arXiv id to use as the example seed (default: newest paper)",
    )
    parser.add_argument(
        "--out-dir",
        default="outputs",
        help="Directory for summary.json and report.md (default: outputs)",
    )
    return parser.parse_args(argv)


def run(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    categories = [part.strip() for part in args.categories.split(",") if part.strip()]
    if args.k < 1:
        raise ConfigError(f"--k must be at least 1, got {args.k}")

    papers, metadata = fetch_catalogue(categories, args.max_results)
    if args.k >= len(papers):
        raise ConfigError(
            f"--k ({args.k}) must be smaller than the catalogue size "
            f"({len(papers)})"
        )

    seed_index = 0
    if args.seed_id:
        matches = [
            position
            for position, paper in enumerate(papers)
            if paper.arxiv_id == args.seed_id
        ]
        if not matches:
            raise UnknownPaperError(
                f"Seed id {args.seed_id!r} is not in the live catalogue of "
                f"{len(papers)} papers; widen --max-results or pick another id"
            )
        seed_index = matches[0]

    index = TfidfIndex().fit([paper.document_text for paper in papers])
    summary = build_summary(papers, metadata, index, args.k, seed_index)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    report_path = out_dir / "report.md"
    summary_path.write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    report_path.write_text(render_markdown(summary), encoding="utf-8")

    methods = summary["evaluation"]["methods"]
    print(
        f"Catalogue: {len(papers)} live papers from "
        f"{metadata['source_url']}"
    )
    print(f"Retrieved at (UTC): {metadata['retrieved_at_utc']}")
    for method, metrics in methods.items():
        print(
            f"{method}: NDCG@{args.k} "
            f"{metrics[f'ndcg_at_{args.k}_mean']:.4f}, "
            f"Recall@{args.k} {metrics[f'recall_at_{args.k}_mean']:.4f}, "
            f"Precision@{args.k} "
            f"{metrics[f'precision_at_{args.k}_mean']:.4f}"
        )
    print(f"Wrote {summary_path} and {report_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        return run(argv)
    except RecommenderError as error:
        print(f"ERROR ({type(error).__name__}): {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
