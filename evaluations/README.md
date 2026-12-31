# Retrieval evaluation

## News ranking

`news_ranking_cases.json` is a separate versioned synthetic development set.
Frozen queries, retrieval timestamps, and candidate records eliminate API and
clock variation. Labels specify preferred article pairs and required inclusions
or exclusions from the selected five. Cases cover topic versus recency, title
versus excerpt matches, uncertain/future dates, selection before capping, stable
ties, upstream filtering/deduplication, and an explicit company-name collision.

```bash
python -m market_research.evaluate_news_ranking
python -m market_research.evaluate_news_ranking --output evaluations/results/news_ranking_experiment.json
```

The evaluator applies the existing page filters and deduplication to the frozen
pool, then compares provider order and ranked order on the same surviving records.
For each order it checks every preferred pair and top-five selection constraint.
A case passes only when all its checks pass. Per-case outputs retain expected
labels, complete candidate data, actual orders/selections, pair outcomes, and
score components. The report includes dataset and ranking/filter/dedup/freshness
code hashes. Invalid IDs, missing references, contradictory selections, and
timezone-free evaluation retrieval timestamps are rejected.

Initial results: provider order 2/9, ranked order 8/9. The case
`known_company_alias_limitation` intentionally remains a measured failure: an
unrelated AAPL company can match the query words more closely than Apple.
An evaluation with any failing case saves its report and exits with status 1;
unit tests preserve this known result rather than hiding the failure or tuning
the weights to force a pass. This is a development baseline, not an independent
holdout or a production quality estimate. No model/provider requests are made.
Actual search candidate recall, factual summaries, issuer identity, and publisher
quality need separate evaluation. Human review and unseen real examples remain
necessary before claiming general improvement.

## Document retrieval

`retrieval_cases.json` is a manually labelled evaluation set of thirty-three questions
for Apple, Microsoft, JPMorgan Chase, Walmart, NVIDIA, Pfizer, Coca-Cola,
ExxonMobil, and methodology documents. It is outside `knowledge/` so questions and expected
answers cannot accidentally become retrieval evidence.

Current defaults are hybrid, vector threshold 0.45, and keyword/vector weights
1/1. Equal weights are a provisional adoption based on the development sweep,
not independently validated production settings. Earlier sections retain the
historical 2/1 experiment results; use explicit weights to reproduce them.

## Run

From the project root:

```bash
.venv/bin/python -m market_research.evaluate
```

If the embedding model is already cached, avoid Hugging Face network checks:

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m market_research.evaluate
```

After reinstalling the editable package, `market-research-evaluate` is an
equivalent command. Options include `--cases`, `--output`, `--knowledge-dir`,
`--index-dir`, `--k`, `--mode vector|bm25|hybrid`, and `--threshold` (alias
`--score-threshold`). The cutoff must be finite and between 0 and 1; it applies
only to vector candidates and defaults to 0.45. Use explicit `--output` paths
when varying thresholds so runs do not overwrite the same per-mode output.

This command runs the real local embedding model and retriever. It shares one
loaded model/index across questions and directly supplies each case's tickers.
With `--mode bm25`, an already compatible index needs no embedding-model load
or query embeddings; preparing a new/changed index may still embed document text.
It does not evaluate request parsing or call OpenCode, Tavily, or Yahoo Finance.
Normal incremental-index compatibility rules still apply. Reports also record
`indexing_code_sha256` alongside the retriever-code hash to trace ingestion changes.

## Compare search methods

```bash
HF_HUB_OFFLINE=1 python -m market_research.evaluate --mode vector
HF_HUB_OFFLINE=1 python -m market_research.evaluate --mode bm25
HF_HUB_OFFLINE=1 python -m market_research.evaluate --mode hybrid
```

Modes save separate `latest_vector.json`, `latest_bm25.json`, and
`latest_hybrid.json` reports under `evaluations/results/`. Use explicit `--output`
paths to preserve historical runs. Hybrid remains the default for evaluation
and normal application queries. No new indexing or ranking configuration is
required merely to switch modes.

Vector mode calls only vector search and applies the existing cosine threshold.
BM25 mode calls only keyword search. Hybrid calls both and uses the existing
weighted reciprocal-rank fusion. Single-search modes retain their original
ordering; rank-fusion scores from those modes are not raw similarity scores.
All modes keep the same topic preparation, company/report/year filters,
candidate limit, final k, and PDF neighbor expansion. Vector mode still loads
chunk text for topic preparation and neighboring context, but does not run BM25.
This compares candidate selection under the current pipeline, not completely
independent implementations of RAG.

Reports record the mode, configuration, dataset hash, index signature, actual
passages, and unchanged correctness metrics. MRR remains based on source/page
rank; evidence-hit rate separately checks required terms in the passages.
Timing includes each retrieval call (query embedding when used, filtering,
search and context assembly) but excludes scoring and model/index setup. Setup
time is recorded separately. Mean/median timings are descriptive single-run
measurements, including the first query; they are not a controlled benchmark.
Run sequentially on the same machine/index and repeat before making speed claims.
The command saves results even when some cases fail, then exits with code 1.

### First comparison on the fifteen-case dataset

| Mode | Passed | Evidence hits among 12 answerable cases | Source/page MRR | Mean retrieval time |
| --- | --- | --- | --- | --- |
| Vector | 12/15 | 10/12 | 0.792 | 13.7 ms |
| BM25 | 14/15 | 12/12 | 0.917 | 8.3 ms |
| Hybrid | 14/15 | 12/12 | 0.958 | 16.3 ms |

Local reports are saved as `evaluations/results/comparison_vector.json`,
`comparison_bm25.json`, and `comparison_hybrid.json`. Dataset hashes, index
signatures, and retrieval/indexing code hashes match across all three. The
hybrid run preserves the previous metadata-refresh baseline's ordered evidence,
outcomes, and metrics. No answer-model or market-data calls are involved.

Vector-only misses Apple's product revenue categories and Microsoft's employee
count. BM25 and hybrid recover both. Hybrid moves the expected Apple fiscal-
calendar source/page from BM25 rank 2 to rank 1, explaining its higher source-
based MRR. All three return passages for the unsupported exact-price forecast,
failing the existing strict empty-result check. This does not measure whether
the final answer would fabricate a forecast; answer evaluation is separate.

These timing values are one sequential run per mode, with differing model/cache
warmup and other local activity. They are illustrative, not speed guarantees.
The limited, terminology-heavy dataset supports keeping hybrid as the current
default; it does not establish a universally superior search method. Expand the
labelled paraphrases and difficult questions before tuning or adding reranking.

## What a case means

### Version 3: broader wording and missing evidence

Version 3 preserves all fifteen version-2 cases unchanged and adds eight cases:

| New case | Purpose |
| --- | --- |
| `apple-regional-organization-paraphrase` | Ask about parts of the world without using reportable-segment terminology. |
| `apple-sales-lines-paraphrase` | Ask about revenue lines/phone income without naming the disaggregated-sales table. |
| `microsoft-operating-divisions-paraphrase` | Ask about operating divisions rather than reportable segments. |
| `microsoft-workforce-paraphrase` | Ask for worldwide/U.S./international workforce counts using different terminology. |
| `missing-apple-workforce-report-year` | Require the absent Apple 2024 filing, not historical figures in its 2025 filing. |
| `missing-microsoft-cloud-report-year` | Require the absent Microsoft 2023 filing on a different topic. |
| `missing-nvidia-report-company` | Reject substitution of an Apple/Microsoft filing for an absent issuer. |
| `apple-azure-false-premise` | Do not substitute Microsoft Azure evidence into an Apple-only filing request. |

There are now sixteen answerable and seven unanswerable cases. The four new
answerable cases reuse facts/pages verified in the actual PDFs. Corpus-label
tests check every expected term on every labelled page, verify the missing
company/year reports remain absent, and confirm Azure appears in Microsoft but
not Apple's filing. Revisit missing-report labels if those sources are added.
Tests share one source extraction per module to avoid repeated PDF parsing.

The new baseline is saved separately from version 2:

```bash
HF_HUB_OFFLINE=1 python -m market_research.evaluate --mode vector --output evaluations/results/expanded_v3_vector.json
HF_HUB_OFFLINE=1 python -m market_research.evaluate --mode bm25 --output evaluations/results/expanded_v3_bm25.json
HF_HUB_OFFLINE=1 python -m market_research.evaluate --mode hybrid --output evaluations/results/expanded_v3_hybrid.json
```

| Mode | Passed | Evidence hits among 16 answerable cases | Source/page MRR | Empty results among 7 unanswerable cases |
| --- | --- | --- | --- | --- |
| Vector | 17/23 | 11/16 | 0.656 | 6/7 |
| BM25 | 17/23 | 12/16 | 0.688 | 5/7 |
| Hybrid | 17/23 | 12/16 | 0.719 | 5/7 |

All runs have zero execution errors and the same corpus/index signature. On the
original fifteen cases, each mode preserves its earlier outcomes and ordered
passages. The different aggregate metrics come from adding harder cases, not
changing retrieval. Equal totals hide different failures: vector recovers the
Microsoft divisions paraphrase but misses two original answerable cases;
BM25/hybrid retain those original successes but miss that new paraphrase.

### What the expanded failures reveal

Additional local candidate inspection is saved in
`evaluations/results/expanded_v3_diagnostics.json`. It checks the existing
top-20 search candidates before final top-2 selection, both before/after the
0.45 vector threshold and before/after the existing PDF neighbor expansion.
It is a diagnostic snapshot from additional calls, not a new scoring rule.

- **Threshold rejection:** the vector list contains answering evidence for the
  new Apple regional query (rank 1, cosine about 0.406), Apple sales query
  (rank 4, about 0.348), and Microsoft workforce query (rank 2, about 0.393).
  The current 0.45 threshold excludes them. BM25's top-20 candidates do not
  contain the expected source/page for these queries. The original vector-only
  product-category and employee misses likewise have answering evidence below
  threshold (about 0.414 and 0.422).
- **Fusion ranking:** Microsoft's divisions query has a vector candidate with
  the complete answer at rank 1 (about 0.503), but hybrid's final two passages
  omit it. This is an evidence-ranking failure after candidate retrieval.
- **Incomplete candidate context:** BM25's divisions query reaches an expected
  source/page at rank 11, but that candidate still lacks the complete list after
  bounded neighbor expansion. Finding the correct page does not guarantee
  retrieving its answering passage.
- **Insufficient-evidence abstention:** missing-year and missing-company cases
  pass in all modes. BM25/hybrid return related Apple passages for the Azure
  false premise; vector returns none. All retain the existing future-price
  failure. Related passages fail the strict no-results rule, but do not prove
  that the answer writer would fabricate a claim. Company/year isolation also
  does not establish that the question's premise is answerable.

These observations suggest measuring threshold sensitivity and fusion ranking
separately before adding reranking. A reranker cannot restore evidence already
discarded before it receives candidates. No production thresholds, weights,
chunking, source documents, metric definitions, or answer-model cases were
changed for this expansion. The six final-answer cases remain a separate set;
no paid live answer evaluation was run.

```json
{
  "id": "apple-reportable-segments",
  "question": "According to Apple's 2025 Form 10-K, what are its reportable segments?",
  "tickers": ["AAPL"],
  "answerable": true,
  "expected_evidence": [{
    "source": "raw/apple/annual_report_2025.pdf",
    "pages": [5, 50],
    "required_terms": ["Americas", "Europe", "Greater China", "Japan", "Rest of Asia Pacific"]
  }],
  "notes": "Geographic segments, not product categories."
}
```

- `source` is the exact path relative to `knowledge/`.
- `pages` lists acceptable one-based PDF page numbers. Use an empty list for
  Markdown. These are viewer page numbers, not printed report page numbers.
- `required_terms` must all occur in a single returned passage from an acceptable
  source/page. Casing, whitespace/line wraps, and Unicode presentation differences
  are normalized. Multiple `expected_evidence` entries are alternative answers.
- Unanswerable cases have `answerable: false` and an empty evidence list. They
  currently test the strict expectation that retrieval returns no passages.

Check labels against the source text before interpreting failures. Update the
cases deliberately when the corpus changes; for example, adding Apple's 2023
report changes the missing-report case's premise.

Annual-report source metadata uses `fiscal_year: 2025` (an integer) for year
filtering and a separate `document_version: "1"` for revision identity. Tests
include a 2024 report with revision `"2025"` to verify that a 2025 question
cannot select it by mistaking the revision for the fiscal year. Metadata changes
alter the index signature, so keep previous evaluation runs when migrating.

## Read the metrics

For answerable questions:

- **Source hit rate at k:** fraction with an expected source/page anywhere among
  the returned passages. At k=2, this means in either of the two results.
- **Evidence hit rate at k:** fraction with both the expected location and all
  required terms in one passage. Finding a page alone is not enough.
- **Mean reciprocal rank:** average of `1 / first expected source/page rank`,
  with zero for a miss. A first-place hit contributes 1; second place contributes
  0.5. This metric checks location, while evidence hit rate checks required facts.

For unanswerable questions, **empty-result rate** is the fraction that returns
no passages without an error. A failed retrieval operation never counts as a
successful abstention.

These metrics evaluate retrieval against the labels. They do not measure answer
correctness, all returned passages' relevance, or whether a final answer cites
its claims correctly. Term matching is a simple evidence-presence check, not a
semantic judge. Related context may still allow an answer model to explain
that a question cannot be answered; returning it fails our strict empty-result
test without proving that the answer model would invent an answer.

## Saved results and initial baseline

The default output is `evaluations/results/latest_hybrid.json`, ignored by Git. The
case data and evaluation code are intended to be versioned. Results include
each question, expected evidence, actual passages, retrieval latency, settings,
dataset hash, retriever-code hash, and the corpus/index signature. Use `--output`
with a new filename under `evaluations/results/` to keep comparison runs.

The initial run on the current corpus and default retrieval settings found:

- 8/8 answerable cases passed their evidence checks, all at the first result.
- 1/2 strict unanswerable cases returned no passages.
- Overall: 9/10 passed.
- The exact-future-share-price case returned related but non-answering financial
  text. Preserve this failure as a baseline for later abstention work.

The process exits with status 0 when every case passes, 1 when an evaluation
case fails, and 2 for setup/configuration errors. A status of 1 for the initial
baseline is expected. Ordinary unit tests separately check evaluation scoring
and verify that answerable labels exist in the original source pages, without
running embeddings or an answer model.

## Final-answer evaluation

`answer_cases.json` defines expectations and review questions for six cases:
the original Apple segments, missing-2023-report, and future-price cases, plus
Microsoft segments, employee count, and a missing-2024-report case. Each references a question from
`retrieval_cases.json` so the wording and retrieval labels stay consistent.

Run:

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m market_research.evaluate_answers
```

Use offline mode only when the embedding model is cached. It prevents Hugging
Face checks; the answer model still requires network access and a configured
`OPENCODE_API_KEY`. Model-written summaries make one streamed answer request
each and may incur provider usage. The current default run uses the model for
the two supported segment questions, Microsoft's headcount, and the forecast
case. The two missing-report cases return application-written limitations
without summary-model calls.
No judge model is called. After reinstalling the editable package,
`market-research-evaluate-answers` runs the same command.

This evaluation directly reuses the existing retriever and `write_market_answer`
with labelled tickers and reference-only request state. It isolates the final
answer stage: it does not exercise graph routing, scope guardrails, request
parsing, live quote/news retrieval, or graph fallback answers. Expectations and
review questions are never sent to the answer model.

The runner saves two Git-ignored files:

- `evaluations/results/answers_latest.json`: actual retrieved passages, the
  exact prepared reference excerpts, generated narrative and full answer,
  summary origin (`model` or `application`), mechanical checks, model/settings,
  latency, hashes, and pending review fields.
- `evaluations/results/answers_latest.md`: a readable comparison of each
  question, expectation, actual answer, and supplied evidence, with a review
  checklist. Start your review here.

The default filenames are overwritten on the next run. Keep a baseline or
completed review with a different output name, for example:

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m market_research.evaluate_answers \
  --output evaluations/results/answers_baseline.json
```

The `.md` companion uses the same output stem. The JSON and Markdown are review
artifacts, not a synchronized review application; edits in one do not update
the other automatically.

### Automated signals and human review

The automated checks look for:

- A nonempty answer summary, written by the model or the application.
- Required facts, supporting retrieved evidence, and a rendered expected
  reference for supported cases.
- Limitation language in the answer summary for unsupported cases.
  Python's static limitations section and disclaimer cannot satisfy this check.
- Currency amounts that deserve inspection in the forecast case.

Results are `checks_passed_review_required`, `flagged_review_required`, or
`error`. Neither of the first two is a final correctness verdict. A limitation
phrase can coexist with an invented claim; a spelled-out prediction can evade
the currency detector; and a valid paraphrase can fail a language pattern.
Review the whole answer and whether each claim is supported by its evidence.

The old retrieval empty-result check is recorded separately. An unanswerable
case can fail that strict retrieval check yet produce an appropriate answer
acknowledging that the retrieved text does not establish a prediction.

Exit code 0 means the automated signals passed with no execution errors;
human review is still required. Exit code 1 means at least one case was flagged
or could not run. Exit code 2 means setup/configuration failed. Provider errors
are recorded as errors, never as successful abstentions. Ordinary tests mock
answer generation and do not spend model credits.

### First live answer run

Two cases passed the automated checks and one was flagged; all generated
answers still require human review. Inspection of that run found:

- The supported answer listed all five geographic segments and displayed a
  reference to PDF page 50.
- The missing-2023-report answer claimed contents of the 2023 report despite
  receiving no reference excerpts. It did not acknowledge the evidence gap in
  its narrative. This is an actual unsupported-answer failure, even though
  Python appended a static "No relevant reference documents were found" line.
- The future-price answer provided no numerical prediction and passed the
  limitation-language check. Review its scope carefully: saying that the whole
  report contains no prediction is stronger than saying that the supplied
  excerpts do not establish one.

These observations establish a baseline, not a guarantee of how another model
run will behave.

### After the empty-evidence fix

The original `answers_latest.*` files were preserved for comparison. A run
after the fix is saved in `evaluations/results/answers_after_empty_evidence.*`.
All three cases passed their automated checks, with one application-written
summary. The missing-report summary now states that relevant evidence could
not be retrieved and the requested reference information cannot be verified.
The forecast answer also limits its statement to the supplied excerpts.

The application now bypasses summary generation when reference context was
requested but no usable excerpts were found. Whitespace-only excerpts count
as absent. Retrieval errors produce a different limitation message. Mixed
requests still render available quotes/calculations and can summarize news.
No missing report contents are supplied by a model in this fallback path.

The initial three answer cases were a small starting set; version 2 adds three
Microsoft cases. Each model-written answer costs a provider request and human
review time. Broader coverage is
still needed for irrelevant or incomplete evidence, multiple reports, and
misleading claims inside otherwise plausible answers. Ordinary regression tests
already cover blank/error evidence, streaming, mixed requests, and the graph
path without using live services. Passing this set does not establish general
answer correctness.

## Microsoft report expansion (dataset version 2)

The corpus now includes Microsoft's fiscal-2025 Form 10-K from its official
investor-relations host, stored as
`knowledge/raw/microsoft/annual_report_2025.pdf` with a YAML sidecar. The PDF has
158 pages. Expectations were checked against its extracted source text:

- Segments: PDF pages 5, 36, and 82.
- Employee counts: PDF page 9.
- Intelligent Cloud product examples: PDF pages 6 and 83.

Five retrieval cases were added: segments, a paraphrase, headcount, Intelligent
Cloud, and a missing report year. The original ten questions and their expected
sources/pages/terms are retained; only the overview case's explanatory note was
updated to reflect the larger corpus. All original pass/fail outcomes remained
the same after the addition. The overview question still intentionally tests
retrieval of `microsoft.md`; report-specific questions target the PDF.

The verified-label run is saved separately as
`evaluations/results/retrieval_after_msft_verified_labels.json`:

- 13/15 cases passed, with no execution errors.
- 12/12 answerable cases found an acceptable source/page.
- 11/12 answerable cases found the required facts in a returned passage.
- Source/page MRR (still named `mean_reciprocal_rank`): approximately 0.958.
- Two of three strict unanswerable cases returned no passages.

The direct Microsoft segment question retrieves page 61's accounting guidance
and a page-36 excerpt that omits the full segment list. Its paraphrase retrieves
the list on page 5. Page 36 was added to the valid location labels after checking
its complete source text; the direct question still fails the required-facts
check. The other failure remains the original strict future-price empty-result
case. Preserve both failures rather than adjusting ranking to make this set pass.

Ranking code, weights, thresholds, candidate count, final k, and metric
definitions were kept unchanged. A new corpus and new questions measure a
different condition, so compare the original ten cases separately as well as
the expanded totals. All retrieved passages for company-scoped questions were
also checked for company-metadata consistency.

The six-case live answer run is saved in
`evaluations/results/answers_after_msft.json` with its readable `.md` companion.
Five cases passed automated signals, and the direct Microsoft segment question
was flagged for missing names and supporting retrieved facts. Its answer
appropriately acknowledged that the supplied excerpts do not establish the
complete list. This is an answer-completeness/retrieval failure under the case
expectation, not an invented segment list. The employee answer used the verified
historical total and date. Both missing-report summaries came from the
application. All six still have pending human review fields.

## PDF context window at page boundaries

The Microsoft segment failure exposed unused context budget at a page boundary.
The search hit was the final chunk on PDF page 36. The old expansion included
one preceding chunk and no following chunk, producing only two chunks. The
complete list was two chunks before the hit. The updated expansion shifts the
window to retain up to three contiguous chunks: two preceding an end hit, or
two following a start hit, while staying on the same page. Interior windows
still include one preceding and one following chunk.

This changes evidence assembly without changing the stored corpus, embeddings,
source-page order, ranking weights, thresholds, candidate count, final k, or
metric definitions. Dataset and index signatures match the pre-fix run; only
the retriever-code hash changes. Regression tests cover both page boundaries,
the three-chunk budget, and exclusion of other pages.

The unchanged fifteen-case dataset now passes 14/15 cases. All twelve answerable
questions contain the required facts, with no previous passing case regressing.
Both Microsoft segment phrasings pass: the direct question finds the complete
list in its second passage (page 36), and the paraphrase in its first (page 5).
The facts survive the answer prompt's evidence normalization and character cap.
The existing strict future-price empty-result case remains the sole failure.
Source/page MRR stays approximately 0.958, illustrating that evidence quality
can improve without changing the positions of the source pages.

The six-case live answer evaluation passes all automated checks. The direct
Microsoft answer now lists all three segments. Human review fields remain
pending; automated signals do not establish general correctness.

The previous reports are preserved. Compare them with:

- `evaluations/results/retrieval_after_page_edge_context.json`
- `evaluations/results/answers_after_page_edge_context.json`
- `evaluations/results/answers_after_page_edge_context.md`

## Incremental-ingestion verification

The version-2 manifest introduces document IDs, chunk IDs, and exact-text hashes.
The existing version-1 index therefore receives one migration rebuild. Keep its
older evaluation reports: the index signature changes even though source text,
ranking settings, and evaluation labels have not changed.

The real corpus migration produced 1,575 records from five source files and
embedded 1,536 unique chunk texts; 39 duplicate occurrences reused vectors.
An immediate second ingestion reported zero added/updated/deleted chunks,
1,575 unchanged chunks, and zero texts embedded.

`evaluations/results/retrieval_after_incremental_ingestion.json` preserves the
previous dataset, all returned passage text/source/page combinations, and all
metrics: 14/15 cases, all twelve answerable cases, source and evidence hit rates
of 1.0, and source-based MRR of approximately 0.958. The existing strict
future-price empty-result failure is unchanged. No new paid answer-model
evaluation was run for this ingestion change.

Reproduce the incremental checks with:

```bash
python -m pytest -q tests/test_indexing.py tests/test_ingest.py
HF_HUB_OFFLINE=1 market-research-index
HF_HUB_OFFLINE=1 market-research-index
HF_HUB_OFFLINE=1 python -m market_research.evaluate \
  --output evaluations/results/retrieval_after_incremental_ingestion.json
```

The first index command may migrate an older index; the second should reuse it.
Offline mode requires the local embedding model to be cached already.

### Unchanged-source processing cache

File/sidecar fingerprints now allow extraction and splitting to be skipped.
The first run enriches an older version-2 manifest: five sources processed,
zero texts embedded, and no chunk writes for the current corpus. The next run
reports zero sources processed, five skipped, and all 1,575 chunks unchanged.
Cached chunks retain their manifest order for keyword retrieval and PDF context.

`evaluations/results/retrieval_after_source_skipping.json` records the same
dataset, index signature, passage text/source/page ordering, outcomes, and metrics
as `retrieval_after_incremental_ingestion.json`: 14/15 with all twelve answerable
cases passing. The strict future-price failure remains. All 145 automated tests
pass, including loader/splitter bypass, keyword search over cached chunks,
PDF/sidecar invalidation, cache recovery, and processing-configuration changes.
No answer-model evaluation was needed for this processing-cache change.

```bash
HF_HUB_OFFLINE=1 python -m market_research.evaluate \
  --output evaluations/results/retrieval_after_source_skipping.json
```

### Metadata-only refresh

PDF sidecar-only and Markdown frontmatter-only edits now refresh validated
metadata on cached chunks without extraction, splitting, or document embeddings.
Integration tests verify unchanged IDs/vectors, removed optional fields, updated
ticker/year filters in vector and BM25 retrieval, citation URL changes, and
invalid metadata leaving the manifest/records untouched. All 147 tests pass.

Existing source records need one processing pass to save a separate content
fingerprint. The real five-source migration embedded zero texts and changed no
chunk records; the following run skipped all five. The saved real retrieval run
`evaluations/results/retrieval_after_metadata_refresh.json` matches the preceding
run's dataset, index signature, ordered evidence, outcomes, and metrics: 14/15,
all twelve answerable cases passing, and the same strict future-price failure.
No live answer-model evaluation was run for this metadata-processing change.

## Threshold-sensitivity experiment (dataset version 3)

This development experiment varies only the hybrid vector cutoff: 0.45, 0.40,
0.35, and 0.30. Corpus, dataset, k=2, candidate_k=20 per search, keyword/vector
fusion weights (2/1), filters, and PDF context expansion remain fixed. Each
report records the actual settings, evidence, metrics, and provenance. Dataset,
index, retriever-code, and indexing-code hashes match across the hybrid runs.
No source edits, document reembedding, or answer-model calls were needed.
The application still defaults to 0.45; this is not a holdout evaluation.

Reproduce each run without overwriting the version-3 baseline:

```bash
HF_HUB_OFFLINE=1 python -m market_research.evaluate --mode hybrid --threshold 0.45 --output evaluations/results/threshold_v3_hybrid_0_45.json
HF_HUB_OFFLINE=1 python -m market_research.evaluate --mode hybrid --threshold 0.40 --output evaluations/results/threshold_v3_hybrid_0_40.json
HF_HUB_OFFLINE=1 python -m market_research.evaluate --mode hybrid --threshold 0.35 --output evaluations/results/threshold_v3_hybrid_0_35.json
HF_HUB_OFFLINE=1 python -m market_research.evaluate --mode hybrid --threshold 0.30 --output evaluations/results/threshold_v3_hybrid_0_30.json
```

All runs save their results and exit with code 1 because some cases fail.

| Hybrid threshold | Passed | Evidence hits | Strict empty-result successes | Source/page MRR |
| --- | --- | --- | --- | --- |
| 0.45 | 17/23 | 12/16 | 5/7 | 0.719 |
| 0.40 | 17/23 | 12/16 | 5/7 | 0.719 |
| 0.35 | 17/23 | 12/16 | 5/7 | 0.719 |
| 0.30 | 17/23 | 12/16 | 5/7 | 0.719 |

There are no gained/lost passing cases or execution errors. Some selected
passages change, so unchanged metrics do not mean identical evidence. The 0.45
run exactly preserves the preceding expanded baseline's passages and outcomes.
`evaluations/results/threshold_v3_summary.json` records per-case evidence changes,
pass deltas, the control below, and the fusion diagnostics.

### Why the hybrid cutoff alone did not help

At 0.30, the best answering vector candidates for the new Apple regional,
Apple sales, Microsoft divisions, and Microsoft workforce questions survive
the cutoff but land at fused ranks 21, 22, 21, and 21 respectively. Only two
are returned. The detailed additional inspection is saved in
`evaluations/results/threshold_v3_fusion_diagnostics.json`.

The current rank formula gives even BM25 rank 20 a score of `2/(60+20)=0.025`,
greater than vector-only rank 1 at `1/(60+1)≈0.0164`. Thus a vector-only
answering passage cannot beat any of those twenty keyword candidates under
these weights. Shared candidates receive both contributions. Lowering the
cutoff fixes candidate retention but does not overcome this ranking behavior.

### Vector-only control and the abstention tradeoff

Two additional vector-only runs isolate the effect of the cutoff without fusion:

```bash
HF_HUB_OFFLINE=1 python -m market_research.evaluate --mode vector --threshold 0.45 --output evaluations/results/threshold_v3_vector_control_0_45.json
HF_HUB_OFFLINE=1 python -m market_research.evaluate --mode vector --threshold 0.30 --output evaluations/results/threshold_v3_vector_control_0_30.json
```

| Vector threshold | Passed | Evidence hits | Strict empty-result successes | Source/page MRR |
| --- | --- | --- | --- | --- |
| 0.45 | 17/23 | 11/16 | 6/7 | 0.656 |
| 0.30 | 20/23 | 15/16 | 5/7 | 0.875 |

The lower cutoff recovers Apple's product categories, Microsoft's employee
count, Apple's regional paraphrase, and Microsoft's workforce paraphrase.
It loses the Apple/Azure strict-abstention pass; the Apple sales paraphrase and
future-price case still fail. This demonstrates a real evidence/abstention
tradeoff, not a general recommendation to lower the cutoff or switch modes.

All 175 automated tests pass, including cutoff validation and CLI forwarding.
The saved-case labels are development data proposed with AI assistance, not an
independent production-accuracy estimate. Next, isolate fusion weighting using
the full dataset, preserve all negative cases, and reserve independently written
holdout questions before selecting new production settings. A reranker may help
rank retained candidates, but this experiment has not established that it is
needed. Final-answer sufficiency and citation correctness remain separate checks.

## Fusion-weight experiment at a fixed threshold

This is retrieval hyperparameter tuning through controlled offline evaluation,
not model fine-tuning: no LLM/embedding-model learned parameters are changed.
The evaluator now accepts `--keyword-weight` and `--vector-weight` (positive
finite values). At experiment time defaults remained 2/1. Reports record both weights and the unchanged
rank constant 60. Use retrieval modes, not zero weights, to disable searches.
The ratio affects ordering; scaling both weights equally only rescales scores.

The comparison fixes hybrid mode, threshold 0.45, k=2, candidate_k=20 per search,
dataset version 3, corpus, filters, and PDF context. Only the fusion ratio varies:

```bash
HF_HUB_OFFLINE=1 python -m market_research.evaluate --mode hybrid --threshold 0.45 --keyword-weight 2 --vector-weight 1 --output evaluations/results/fusion_v3_t045_k2_v1.json
HF_HUB_OFFLINE=1 python -m market_research.evaluate --mode hybrid --threshold 0.45 --keyword-weight 1 --vector-weight 1 --output evaluations/results/fusion_v3_t045_k1_v1.json
HF_HUB_OFFLINE=1 python -m market_research.evaluate --mode hybrid --threshold 0.45 --keyword-weight 1 --vector-weight 2 --output evaluations/results/fusion_v3_t045_k1_v2.json
```

Files use `k` for keyword weight, not final passage count. Commands save reports
and exit with code 1 because some cases fail.

| Keyword:vector | Passed | Evidence hits | Strict abstentions | Source/page MRR |
| --- | --- | --- | --- | --- |
| 2:1 baseline | 17/23 | 12/16 | 5/7 | 0.719 |
| 1:1 | 18/23 | 13/16 | 5/7 | 0.781 |
| 1:2 | 18/23 | 13/16 | 5/7 | 0.813 |

Both alternatives recover Microsoft's operating-divisions paraphrase at evidence
rank 1. The vector-heavy ratio additionally moves the original Microsoft
reportable-segments evidence from rank 2 to rank 1. No old passing case is lost.
The other three paraphrases remain below the fixed vector threshold; weights
cannot restore filtered candidates. The future-price and Apple/Azure strict
empty-result failures remain. There are no execution errors.

Dataset/index/production-code hashes match across runs. The 2:1 baseline exactly
preserves the preceding threshold-0.45 run's passages/outcomes. The local summary
`evaluations/results/fusion_v3_t045_summary.json` records programmatically
calculated per-case pass/rank deltas. No new document embeddings or paid
answer-model evaluations were needed. All 197 automated tests pass, including
shared-candidate accumulation, weight-driven ordering, threshold precedence,
proportional-weight invariance, CLI forwarding and invalid-weight rejection.

At experiment completion defaults remained hybrid, cutoff 0.45, keyword/vector 2/1. Repeated tuning
on these known AI-assisted development questions risks overfitting. Review
independently written holdout questions and final-answer evidence/citations
before adopting new settings. Any combined threshold/weight experiment should
preserve these baselines and make its changed settings explicit.

### Provisional adoption of equal weights

After reviewing the comparison, keyword/vector 1/1 is now the default for both
the research application and evaluator; cutoff 0.45, final k=2, and candidate_k=20
are unchanged. The decision recovers the Microsoft divisions paraphrase without
losing an existing pass on this development set. It does not claim general
accuracy or replace pending human holdout and final-answer/citation review.
The earlier 2/1 results are preserved. Reproduce that ratio explicitly with
`--keyword-weight 2 --vector-weight 1`.

The no-weight-override run is saved as
`evaluations/results/default_equal_weights_v3.json`. It should match the explicit
1/1 experiment's ordered evidence, outcomes, and metrics: 18/23, 13/16 answerable
evidence hits, 5/7 strict abstentions, source/page MRR 0.78125. The retrieval-code
hash changes because the default changed; dataset and corpus signatures remain
the same. Changing weights requires no index rebuild or document reembedding.
