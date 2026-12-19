"""Allow running as: python -m live_arxiv_recommender"""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
