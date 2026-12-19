"""Unit tests. All fixtures here are tiny, hand-labelled test data only.

They exist to verify arithmetic and error paths. They are never used as
project data - every real run fetches the live arXiv catalogue.
"""

import io
import math
import unittest
import urllib.error
from datetime import datetime, timezone

from live_arxiv_recommender.client import (
    Paper,
    build_query_url,
    fetch_catalogue,
    parse_atom_feed,
    validate_url,
)
from live_arxiv_recommender.errors import (
    ArxivFetchError,
    ArxivParseError,
    ConfigError,
    DisallowedHostError,
    EmptyCatalogueError,
    EmptyVocabularyError,
    SchemaValidationError,
)
from live_arxiv_recommender.evaluate import (
    cold_start_slices,
    dcg,
    evaluate_all_seeds,
    ndcg_at_k,
    recall_precision_at_k,
    relevance_gain,
)
from live_arxiv_recommender.recommender import (
    category_popularity_ranking,
    content_ranking,
    recency_ranking,
)
from live_arxiv_recommender.tfidf import TfidfIndex, cosine, tokenise


def make_paper(arxiv_id, title, abstract, categories, day):
    return Paper(
        arxiv_id=arxiv_id,
        title=title,
        abstract=abstract,
        authors=("Test Author",),
        categories=tuple(categories),
        primary_category=categories[0],
        published=datetime(2026, 12, day, tzinfo=timezone.utc),
        updated=datetime(2026, 12, day, tzinfo=timezone.utc),
        url=f"https://arxiv.org/abs/{arxiv_id}",
    )


FIXTURE_PAPERS = [
    make_paper(
        "2612.00001",
        "Neural network optimisation",
        "gradient descent training neural network loss optimisation",
        ["cs.LG"],
        1,
    ),
    make_paper(
        "2612.00002",
        "Deep neural training",
        "neural network gradient training deep learning loss",
        ["cs.LG", "cs.AI"],
        2,
    ),
    make_paper(
        "2612.00003",
        "Language model prompting",
        "language model text generation prompting tokens",
        ["cs.CL"],
        3,
    ),
    make_paper(
        "2612.00004",
        "Token generation for language models",
        "language tokens generation model text decoding",
        ["cs.CL", "cs.AI"],
        4,
    ),
]

FEED_TEMPLATE = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
{entries}
</feed>
"""

ENTRY_TEMPLATE = """
<entry>
  <id>http://arxiv.org/abs/{arxiv_id}v1</id>
  <title>{title}</title>
  <summary>{summary}</summary>
  <published>2026-12-01T00:00:00Z</published>
  <updated>2026-12-01T00:00:00Z</updated>
  <author><name>Test Author</name></author>
  <category term="{category}"/>
  <arxiv:primary_category term="{category}"/>
</entry>
"""


def fixture_feed():
    entries = "".join(
        ENTRY_TEMPLATE.format(
            arxiv_id=paper.arxiv_id,
            title=paper.title,
            summary=paper.abstract,
            category=paper.primary_category,
        )
        for paper in FIXTURE_PAPERS
    )
    return FEED_TEMPLATE.format(entries=entries).encode("utf-8")


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
        return False


class TestClientValidation(unittest.TestCase):
    def test_allowlist_accepts_arxiv_api(self):
        validate_url("https://export.arxiv.org/api/query?search_query=cat:cs.LG")

    def test_allowlist_rejects_other_host(self):
        with self.assertRaises(DisallowedHostError):
            validate_url("https://example.com/api/query")

    def test_allowlist_rejects_plain_http(self):
        with self.assertRaises(DisallowedHostError):
            validate_url("http://export.arxiv.org/api/query")

    def test_build_query_url(self):
        url = build_query_url(["cs.LG", "cs.CL"], 50)
        self.assertIn("export.arxiv.org", url)
        self.assertIn("max_results=50", url)

    def test_build_query_url_rejects_bad_category(self):
        with self.assertRaises(ConfigError):
            build_query_url(["cs.LG; DROP"], 50)

    def test_build_query_url_rejects_bad_max_results(self):
        with self.assertRaises(ConfigError):
            build_query_url(["cs.LG"], 0)


class TestParsing(unittest.TestCase):
    def test_parse_fixture_feed(self):
        papers, raw, duplicates = parse_atom_feed(fixture_feed())
        self.assertEqual(len(papers), 4)
        self.assertEqual(raw, 4)
        self.assertEqual(duplicates, 0)
        self.assertEqual(papers[0].arxiv_id, "2612.00001")

    def test_parse_rejects_malformed_xml(self):
        with self.assertRaises(ArxivParseError):
            parse_atom_feed(b"<feed><entry>")

    def test_parse_rejects_missing_summary(self):
        entry = ENTRY_TEMPLATE.format(
            arxiv_id="2612.00009",
            title="No summary here",
            summary="",
            category="cs.LG",
        )
        payload = FEED_TEMPLATE.format(entries=entry).encode("utf-8")
        with self.assertRaises(SchemaValidationError):
            parse_atom_feed(payload)

    def test_parse_empty_feed_raises(self):
        payload = FEED_TEMPLATE.format(entries="").encode("utf-8")
        with self.assertRaises(EmptyCatalogueError):
            parse_atom_feed(payload)

    def test_parse_counts_duplicates(self):
        entry = ENTRY_TEMPLATE.format(
            arxiv_id="2612.00001",
            title="Duplicate",
            summary="duplicate entry abstract text",
            category="cs.LG",
        )
        payload = FEED_TEMPLATE.format(entries=entry + entry).encode("utf-8")
        papers, raw, duplicates = parse_atom_feed(payload)
        self.assertEqual((len(papers), raw, duplicates), (1, 2, 1))


class TestFetching(unittest.TestCase):
    def test_fetch_retries_then_succeeds(self):
        attempts = {"count": 0}

        def flaky_opener(request, timeout):
            attempts["count"] += 1
            if attempts["count"] < 3:
                raise urllib.error.URLError("temporary failure")
            return FakeResponse(fixture_feed())

        papers, metadata = fetch_catalogue(
            ["cs.LG"], 10, opener=flaky_opener, sleep=lambda _: None
        )
        self.assertEqual(len(papers), 4)
        self.assertEqual(attempts["count"], 3)
        self.assertIn("retrieved_at_utc", metadata)

    def test_fetch_exhausts_retries_loudly(self):
        def dead_opener(request, timeout):
            raise urllib.error.URLError("connection refused")

        with self.assertRaises(ArxivFetchError):
            fetch_catalogue(
                ["cs.LG"],
                10,
                opener=dead_opener,
                sleep=lambda _: None,
                retries=2,
            )

    def test_fetch_non_retryable_http_fails_fast(self):
        calls = {"count": 0}

        def not_found_opener(request, timeout):
            calls["count"] += 1
            raise urllib.error.HTTPError(
                request.full_url, 404, "not found", None, None
            )

        with self.assertRaises(ArxivFetchError):
            fetch_catalogue(
                ["cs.LG"], 10, opener=not_found_opener, sleep=lambda _: None
            )
        self.assertEqual(calls["count"], 1)


class TestTfidf(unittest.TestCase):
    def test_tokenise_filters(self):
        self.assertEqual(
            tokenise("The GPT-4 model, 2026! AI-driven"),
            ["gpt", "model", "ai", "driven"],
        )

    def test_identical_documents_have_cosine_one(self):
        index = TfidfIndex().fit(["neural network training"] * 2)
        self.assertAlmostEqual(
            cosine(index.vectors[0], index.vectors[1]), 1.0, places=9
        )

    def test_disjoint_documents_have_cosine_zero(self):
        index = TfidfIndex().fit(["neural network", "language tokens"])
        self.assertEqual(cosine(index.vectors[0], index.vectors[1]), 0.0)

    def test_empty_vocabulary_raises(self):
        with self.assertRaises(EmptyVocabularyError):
            TfidfIndex().fit(["the and of to"])


class TestRankingAndEvaluation(unittest.TestCase):
    def setUp(self):
        self.index = TfidfIndex().fit(
            [paper.document_text for paper in FIXTURE_PAPERS]
        )

    def test_content_ranking_prefers_same_topic(self):
        ranking = content_ranking(FIXTURE_PAPERS, self.index, 0, 3)
        self.assertEqual(ranking[0][0], 1)
        self.assertNotIn(0, [position for position, _ in ranking])

    def test_recency_ranking_newest_first(self):
        ranking = recency_ranking(FIXTURE_PAPERS, 0, 3)
        self.assertEqual([position for position, _ in ranking], [3, 2, 1])

    def test_category_popularity_ranking(self):
        # Category frequencies are cs.LG 2, cs.AI 2, cs.CL 2, so papers 1
        # and 3 both score 4 and the recency tie-break puts paper 3 first.
        ranking = category_popularity_ranking(FIXTURE_PAPERS, 0, 3)
        self.assertEqual(ranking[0][0], 3)
        self.assertEqual(ranking[0][1], 4.0)
        self.assertEqual(ranking[1][0], 1)

    def test_relevance_gain_levels(self):
        self.assertEqual(
            relevance_gain(FIXTURE_PAPERS[0], FIXTURE_PAPERS[1]), 2
        )
        self.assertEqual(
            relevance_gain(FIXTURE_PAPERS[1], FIXTURE_PAPERS[3]), 1
        )
        self.assertEqual(
            relevance_gain(FIXTURE_PAPERS[0], FIXTURE_PAPERS[2]), 0
        )

    def test_dcg_hand_computed(self):
        expected = 2 / math.log2(2) + 1 / math.log2(3)
        self.assertAlmostEqual(dcg([2, 1]), expected, places=12)

    def test_perfect_ranking_ndcg_is_one(self):
        # Seed 0 gains: paper 1 = 2, papers 2 and 3 = 0, so [1, 2, 3]
        # is a perfect ranking.
        self.assertAlmostEqual(
            ndcg_at_k([1, 2, 3], 0, FIXTURE_PAPERS, 3), 1.0, places=9
        )

    def test_recall_precision_hand_computed(self):
        recall, precision = recall_precision_at_k(
            [1, 2], 0, FIXTURE_PAPERS, 2
        )
        self.assertAlmostEqual(recall, 1.0)
        self.assertAlmostEqual(precision, 0.5)

    def test_evaluate_all_seeds_shape(self):
        aggregate, per_seed = evaluate_all_seeds(FIXTURE_PAPERS, self.index, 2)
        self.assertEqual(len(per_seed), 4)
        for method in ("content_tfidf", "recency", "category_popularity"):
            self.assertIn("ndcg", aggregate[method])
            self.assertGreaterEqual(aggregate[method]["ndcg"], 0.0)
            self.assertLessEqual(aggregate[method]["ndcg"], 1.0)

    def test_cold_start_slices_shape(self):
        _, per_seed = evaluate_all_seeds(FIXTURE_PAPERS, self.index, 2)
        slices = cold_start_slices(FIXTURE_PAPERS, per_seed)
        self.assertEqual(slices["all_seeds"]["seed_count"], 4)
        self.assertIn("newest_decile", slices)
        self.assertIn("rare_primary_category", slices)


if __name__ == "__main__":
    unittest.main()
