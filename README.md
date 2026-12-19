# Live arXiv recommender

A content-based paper recommender over the live arXiv catalogue, built
with the Python standard library only. It fetches recent papers at run
time, ranks neighbours for any seed paper with TF-IDF cosine similarity
written from scratch, and evaluates itself honestly against recency and
category-popularity baselines with NDCG@k, recall@k, and precision@k,
plus cold-start slices and a real error analysis of the run.

No data is bundled with this project. Every run fetches live data, and
if the fetch, parse, or schema validation fails, the run stops with a
named error instead of falling back to stale or invented data.

## Data source and retrieval

- Source: the public arXiv API at `https://export.arxiv.org/api/query`
- Default query: recent papers listing cs.LG, cs.AI, or cs.CL, newest
  first, 200 papers
- One request per run, inside the arXiv API terms of use
- The query matches any listed category, so cross-listed papers appear
  whose primary category sits outside the queried set. They are kept,
  because that is how the live catalogue behaves
- Every run records the exact query URL and retrieval timestamp (UTC)
  in `outputs/summary.json` and `outputs/report.md`

Verified run recorded in `outputs/`:

- Retrieved at: 2026-12-19T23:35:29+00:00 (UTC)
- Catalogue: 200 papers, 0 duplicates removed, published
  2026-12-17T13:37:32+00:00 to 2026-12-17T18:59:59+00:00
- Primary categories: cs.AI 54, cs.LG 51, cs.CL 27, cs.CV 21, cs.RO 15,
  and 16 smaller categories
- TF-IDF vocabulary: 6,202 terms

Your numbers will differ on a later run because the catalogue window
moves. That is expected and is the point of fetching live.

## Method

- Tokenisation: lowercase alphanumeric tokens of length at least 2,
  pure numbers and a small English stopword list removed
- TF-IDF from scratch: sublinear term frequency `1 + log(count)`,
  smoothed inverse document frequency `log((1 + N) / (1 + df)) + 1`,
  sparse L2-normalised vectors, cosine similarity as a dot product
- Document text is title (repeated once to weight it) plus abstract
- Baselines: recency (newest first) and category popularity (papers
  whose categories are most frequent in the catalogue first, recency
  tie-break). The arXiv API exposes no citation or click counts, so no
  true popularity signal exists in this source and none is claimed

## Evaluation, stated plainly

There is no real user click, save, or citation data in the arXiv API,
so none is invented. Relevance is a category-based proxy from real
catalogue metadata: gain 2 when a candidate shares the seed primary
category, gain 1 when it shares any other category, gain 0 otherwise.
Every catalogue paper is used once as a seed (200 seeds), ranking the
rest. NDCG, recall, and precision therefore measure topical
neighbourhood recovery, not reader satisfaction.

Verified results at k = 10, means over 200 seeds:

| Method | NDCG@10 mean | NDCG@10 median | Recall@10 mean | Precision@10 mean |
| --- | --- | --- | --- | --- |
| Content TF-IDF cosine | 0.5506 | 0.5646 | 0.0615 | 0.7195 |
| Recency baseline | 0.3963 | 0.3949 | 0.0581 | 0.6610 |
| Category popularity baseline | 0.5898 | 0.5818 | 0.0820 | 0.9450 |

Reading these results:

- Content TF-IDF beats recency on NDCG@10 (0.5506 against 0.3963),
  which is the comparison that shows text similarity carries topical
  signal beyond freshness.
- The category-popularity baseline scores ahead of content (0.5898).
  It ranks by the same category signal used to define the relevance
  proxy, while the content method never sees category labels, so the
  baseline has a structural advantage in this evaluation. Read its
  score as a proxy-alignment check, not as proof that popularity
  ranking serves readers better.
- Recall@10 is small for every method because each seed has about 121
  relevant neighbours on average under the proxy, so even a perfect
  top-10 recovers a small fraction. Precision is the more readable
  number at this catalogue size.

## Cold-start slices

| Slice | Seeds | Content NDCG@10 | Recency NDCG@10 | Category popularity NDCG@10 |
| --- | --- | --- | --- | --- |
| All seeds | 200 | 0.5506 | 0.3963 | 0.5898 |
| Newest decile | 20 | 0.5263 | 0.4140 | 0.5577 |
| Short abstract quartile (125 tokens or fewer) | 52 | 0.5611 | 0.3786 | 0.6010 |
| Rare primary category (5 papers or fewer) | 32 | 0.5949 | 0.4258 | 0.7643 |

- Newest papers score a little below average on content NDCG, as
  expected when nothing external has accumulated around them, but the
  drop is small because content needs no history.
- Short abstracts do not hurt in this run (0.5611 against 0.5506
  overall), while a median split shows longer abstracts slightly ahead
  (0.5612 above the 153.5-token median against 0.5400 at or below it).
  The length effect is weak and inconsistent, so no strong claim is
  made either way.
- Rare-primary-category seeds score above average, which looks like
  cold start solved and is not: those papers are usually cross-listed
  into large categories, so gain-1 neighbours stay plentiful (about 111
  relevant neighbours on average against 121 overall).

## Error analysis from the verified run

- Only 1 of 200 seeds had zero relevant papers in its content top-10.
- The most frequent non-relevant category pairs in the content top-10
  were cs.LG to cs.AI (60 slots), cs.AI to cs.LG (48), cs.CL to cs.AI
  (45), and cs.AI to cs.CL (44). These are neighbouring fields whose
  vocabulary overlaps heavily, and author-assigned categories are
  coarse, so many of these slots are plausibly useful papers that the
  proxy scores as misses.
- The worst seed was 2612.29450, "On Post-Hoc Dimensionality Reduction
  of Text Embeddings" (cs.CL, NDCG 0.0000): its top-10 filled with
  embedding papers from cs.CV, cs.LG, and cs.AI that share its
  vocabulary but not its listed categories. Topically sensible,
  proxy-scored as a total miss - the clearest single example of the
  proxy limit.
- cs.CL seeds were the hardest primary category for content ranking
  (NDCG 0.4123 over 27 papers), while cs.RO was the easiest sizeable
  one (0.7691 over 15 papers), consistent with robotics vocabulary
  being more distinctive than language-model vocabulary, which bleeds
  into cs.AI and cs.LG.

## How to run

Requires Python 3.11 or newer. No third-party dependencies.

```bash
python -m live_arxiv_recommender --max-results 200 --k 10
python -m live_arxiv_recommender --categories cs.LG,cs.AI --k 5
python -m live_arxiv_recommender --seed-id 2612.29450
```

Options: `--categories`, `--max-results` (1 to 500), `--k`,
`--seed-id` (example seed, default newest paper), `--out-dir`
(default `outputs`). Each run writes `summary.json` (machine-readable
metrics, slices, error analysis, example recommendations, source
metadata) and `report.md` (the same, human-readable).

## Error handling

Failures are loud and named, with no silent fallback:

- `DisallowedHostError` - URL outside the https host allowlist
  (`export.arxiv.org` only)
- `ArxivFetchError` - request failed after bounded exponential-backoff
  retries on HTTP 429, HTTP 5xx, and network errors; other HTTP errors
  fail immediately
- `ArxivParseError` - response was not well-formed Atom XML
- `SchemaValidationError` - an entry was missing a required field
  (id, title, abstract, authors, categories, timestamps); entries are
  never silently skipped, and duplicate ids are counted in the output
- `EmptyCatalogueError`, `EmptyVocabularyError`, `ConfigError`,
  `UnknownPaperError` - empty results, bad options, unknown seed id

The CLI prints the named error and exits with code 2.

## Tests

```bash
python -m unittest discover -s tests -v
```

27 unit tests cover the allowlist, query building, Atom parsing and
schema validation, retry behaviour, TF-IDF arithmetic against
hand-computed values, ranking, NDCG and recall against hand-computed
values, and cold-start slice shapes. Test fixtures are tiny and
hand-labelled, used only to verify arithmetic and error paths - never
as project data. CI runs the suite on Python 3.11 and 3.12
(`.github/workflows/ci.yml`).

## Limitations

- Relevance is a category-based proxy, not reader behaviour. A real
  deployment would need click, save, or citation signals to evaluate
  against, and those do not exist in this source.
- The category-popularity baseline has a structural advantage under
  this proxy, as explained above.
- TF-IDF is lexical: synonyms and paraphrases with no shared terms
  score zero even when topically close. Dense embeddings would be the
  natural next method to compare.
- Category labels are author-assigned and coarse, so a gain-0
  recommendation can still be genuinely useful.
- The catalogue is a recent-papers window, so results shift as new
  papers arrive. Metrics are a snapshot of the recorded retrieval,
  not a fixed benchmark.

## Licence

MIT. Copyright (c) 2026 Chrish Pep Felix A. See `LICENSE`.
