# Live arXiv recommender - run report

## Data source

- Source: arXiv API (export.arxiv.org)
- Query URL: https://export.arxiv.org/api/query?search_query=cat%3Acs.LG+OR+cat%3Acs.AI+OR+cat%3Acs.CL&start=0&max_results=200&sortBy=submittedDate&sortOrder=descending
- Retrieved at (UTC): 2026-12-19T23:35:29.310834+00:00
- Categories queried: cs.LG, cs.AI, cs.CL
- Papers in catalogue: 200 (raw entries 200, duplicates removed 0)
- Published range (UTC): 2026-12-17T13:37:32+00:00 to 2026-12-17T18:59:59+00:00
- TF-IDF vocabulary size: 6202
- Primary category counts: cond-mat.mtrl-sci 1, cs.AI 54, cs.CE 1, cs.CL 27, cs.CR 4, cs.CV 21, cs.CY 3, cs.DC 4, cs.IR 3, cs.LG 51, cs.MA 2, cs.RO 15, cs.SD 1, cs.SE 3, cs.SI 1, econ.GN 1, math.OC 1, q-bio.QM 2, q-fin.CP 1, stat.ME 1, stat.ML 3

## Evaluation setup

No real user click, save, or citation data exists in the arXiv API, so none is invented. Relevance is a category-based proxy from real catalogue metadata: gain 2 when a candidate shares the seed primary category, gain 1 when it shares any other category, gain 0 otherwise. NDCG, recall, and precision therefore measure topical neighbourhood recovery, not reader satisfaction.

Every catalogue paper was used once as a seed (200 seeds), ranking the rest of the catalogue. Metrics are means over seeds at k = 10.

| Method | NDCG@10 mean | NDCG@10 median | Recall@10 mean | Precision@10 mean |
| --- | --- | --- | --- | --- |
| Content TF-IDF cosine | 0.5506 | 0.5646 | 0.0615 | 0.7195 |
| Recency baseline | 0.3963 | 0.3949 | 0.0581 | 0.6610 |
| Category popularity baseline | 0.5898 | 0.5818 | 0.0819 | 0.9450 |

## Reading these results

- Content TF-IDF beats the recency baseline on NDCG@10 (0.5506 against 0.3963), which is the comparison that shows text similarity carries topical signal.
- The category-popularity baseline scores 0.5898, ahead of content. That baseline ranks by the same category signal used to define the relevance proxy, while the content method never sees category labels, so the baseline has a structural advantage here. Read its score as a proxy-alignment check, not as proof that popularity ranking serves readers better.
- The query matches any listed category, so cross-listed papers appear whose primary category sits outside the queried set. They are kept, because that is how the live catalogue behaves.

## Cold-start slices

- newest_decile: 10 percent most recently published seed papers
- short_abstract_quartile: seed abstract token count at or below the first quartile cut of 125 tokens
- rare_primary_category: seed primary category has at most 5 papers in the catalogue

| Slice | Seeds | Content NDCG@10 | Recency NDCG@10 | Category popularity NDCG@10 |
| --- | --- | --- | --- | --- |
| all_seeds | 200 | 0.5506 | 0.3963 | 0.5898 |
| newest_decile | 20 | 0.5263 | 0.4140 | 0.5577 |
| short_abstract_quartile | 52 | 0.5611 | 0.3786 | 0.6010 |
| rare_primary_category | 32 | 0.5949 | 0.4258 | 0.7643 |

## Error analysis

- Seeds with zero relevant papers in the content top-10: 1 (0.0050 of seeds)
- Median abstract length: 153.5 tokens. Content NDCG@10 at or below median: 0.5400; above median: 0.5612

- Mean relevant neighbours per seed under the proxy: 120.6 overall, 110.6 for rare-primary-category seeds. Rare-primary seeds are usually cross-listed into large categories, so gain-1 neighbours stay plentiful and the slice is easier than its name suggests - do not read a strong rare-slice score as cold start being solved.

Most frequent non-relevant category pairs in the content top-10 (seed primary -> recommended primary):

- cs.LG -> cs.AI: 60 slots
- cs.AI -> cs.LG: 48 slots
- cs.CL -> cs.AI: 45 slots
- cs.AI -> cs.CL: 44 slots
- cs.LG -> cs.CL: 33 slots
- cs.CL -> cs.LG: 24 slots
- cs.AI -> cs.CV: 21 slots
- cs.LG -> cs.CV: 19 slots
- cs.CV -> cs.AI: 17 slots
- cs.CV -> cs.CL: 14 slots

Worst seeds by content NDCG:

- 2612.29450 [cs.CL] NDCG 0.0000, precision 0.0000, abstract tokens 119 - On Post-Hoc Dimensionality Reduction of Text Embeddings
- 2612.29307 [cs.CL] NDCG 0.0331, precision 0.1000, abstract tokens 128 - Unveiling Depression on Social Media: Active Learning with Human-in-the-Loop Labeling for Mental Health Data Annotation and Analysis
- 2612.29132 [cs.CL] NDCG 0.0714, precision 0.2000, abstract tokens 171 - Recurva: Explicit Recursive Self-Improvement via Nested Loops
- 2612.28790 [cs.AI] NDCG 0.1260, precision 0.3000, abstract tokens 95 - Prediction of SLA Violation and Resolution Time in ITSM: Multi-Task Learning and Time Binning
- 2612.28930 [cs.CL] NDCG 0.1563, precision 0.3000, abstract tokens 138 - Accuracy within a Millisecond: Hybrid Memory-Based and Neural Next-Token Prediction on One CPU Core

Best seeds by content NDCG:

- 2612.29043 [cs.CE] NDCG 1.0000, precision 1.0000 - Modelling Templates: an open, object-oriented modelling language for engineers and agents
- 2612.29375 [cs.RO] NDCG 0.9351, precision 1.0000 - WAMology: What Matters in World Action Modeling
- 2612.28879 [cs.RO] NDCG 0.9302, precision 1.0000 - Native-RUA: Learning to Use Robots Beyond Action Policies
- 2612.28888 [cs.AI] NDCG 0.9286, precision 1.0000 - History-Aware and Scope-Constrained Skill Evolution for Coding Agents
- 2612.29156 [cs.LG] NDCG 0.9277, precision 1.0000 - Gated Delta Hyper-Connections: Separating Residual Mixing from State Retention

Content NDCG by seed primary category:

- cond-mat.mtrl-sci: 1 papers, NDCG 0.5868
- cs.AI: 54 papers, NDCG 0.5202
- cs.CE: 1 papers, NDCG 1.0000
- cs.CL: 27 papers, NDCG 0.4123
- cs.CR: 4 papers, NDCG 0.4247
- cs.CV: 21 papers, NDCG 0.5240
- cs.CY: 3 papers, NDCG 0.5354
- cs.DC: 4 papers, NDCG 0.6522
- cs.IR: 3 papers, NDCG 0.4790
- cs.LG: 51 papers, NDCG 0.5750
- cs.MA: 2 papers, NDCG 0.8885
- cs.RO: 15 papers, NDCG 0.7691
- cs.SD: 1 papers, NDCG 0.8669
- cs.SE: 3 papers, NDCG 0.5398
- cs.SI: 1 papers, NDCG 0.7412
- econ.GN: 1 papers, NDCG 0.7467
- math.OC: 1 papers, NDCG 0.8611
- q-bio.QM: 2 papers, NDCG 0.6405
- q-fin.CP: 1 papers, NDCG 0.2369
- stat.ME: 1 papers, NDCG 0.6521
- stat.ML: 3 papers, NDCG 0.4391

## Example recommendations

Seed: 2612.29450 [cs.CL] On Post-Hoc Dimensionality Reduction of Text Embeddings (https://arxiv.org/abs/2612.29450)

1. 2612.28747 [cs.CV] cosine 0.1452 - When Segmentation Shapes Explanation: A Preliminary Study of LIME Reliability in Administrative Document Image Classification
2. 2612.28734 [cs.CV] cosine 0.1182 - Street to Earth: Image Geo-localization with Earth Embedding Fields
3. 2612.29092 [cs.CV] cosine 0.1038 - Mosaic: Improving Out-of-Distribution Detection in Vision Transformers with Patch Representations
4. 2612.29133 [cs.LG] cosine 0.0998 - Iditarod: What Makes a Good Distributed Trace Representation?
5. 2612.29081 [cs.AI] cosine 0.0761 - From Relevance to Decision Value: Low-Overhead Trajectory-Grounded Memory Valuation and Selection for LLM Agents
6. 2612.28822 [cs.AI] cosine 0.0740 - ARGO: A Regional-Global Joint Method for Region-Flexible Weather Forecasting
7. 2612.29026 [cs.LG] cosine 0.0722 - What Does Logit Distillation Preserve in Pre-Trained Class-Incremental Learning?
8. 2612.28965 [cs.LG] cosine 0.0718 - Faster, lighter, better: compressed earth observation foundation models
9. 2612.29158 [math.OC] cosine 0.0697 - Curvilinear search via constraint curvature
10. 2612.29424 [cs.AI] cosine 0.0650 - FrontierCutBench: Benchmarking AI Agents for Professional Video Editing and Creation

## Limitations

- Relevance is a category-based proxy, not reader behaviour.
- The catalogue is a recent-papers window, so results shift as new papers arrive and old ones leave the window.
- TF-IDF is lexical: synonyms and paraphrases with no shared terms score zero even when topically close.
- Category labels are author-assigned and coarse, so a gain-0 recommendation can still be genuinely useful to a reader.
- Recall@k is bounded by catalogue size: with many relevant papers, even a perfect top-k recovers a small fraction.
- The category-popularity baseline ranks by the same category signal that defines the relevance proxy, so it has a structural advantage in this evaluation. The content method never sees category labels. Treat the baseline score as a proxy-alignment ceiling check, not proof that popularity ranking serves readers better.
- The query matches any listed category, so cross-listed papers appear whose primary category is outside the queried set. That is real catalogue behaviour, kept and reported.
