# Market Research Assistant — Status and Roadmap

## Implemented

- Command-line application installed through the `market-research` command.
- LangGraph workflow with conditional routing.
- Structured LLM request parsing with deterministic validation.
- Multi-ticker latest-close retrieval through Yahoo Finance.
- Freshness, trading-date, retrieval-time, currency, and source metadata for quotes.
- Company news retrieval through Tavily's news topic with a day-to-week fallback.
- Adjacent resolved-name/prefix deduplication in company queries and expanded
  overview filtering for stock-price/news/analysis titles and Investing.com quotes.
- Streamed summary/news finish reasons shown after CLI answers when available;
  `length` warns of possible truncation, without automatic retries or persistence.
- Provider-backed company identity lookup from parsed ticker scope, with company
  names used in search and ranking queries. Lookup failures retain original terms;
  names are resolved once per unique ticker per search, with no cross-run cache.
  No company-specific alias catalog or article identity filter is introduced.
- News ranked before the five-item cap using lexical query coverage (80%) and
  seven-day recency (20%), stable ties, and streamed score breakdowns. No company
  alias catalog or publisher-quality score is used. Unknown/future dates get no
  recency boost; ranking does not verify issuer identity.
- Nine fixed synthetic ranking evaluation cases compare provider order and
  ranked selection, saving scores, labels, orders, selections, and code/dataset
  hashes. Development results: 2/9 versus 8/9; a known company-collision failure
  remains visible and independent holdout review is pending.
- Streamed per-window news search counts, page rejection reasons, within-window
  and cross-window duplicate counts, cap removals, and final totals. Failed
  requests are distinguished from empty results; diagnostics stay out of model
  evidence and require no additional API calls.
- Raw provider publication dates preserved alongside separate retrieval times,
  readable UTC date display, elapsed-age freshness checks, and uncertainty notes
  for missing/malformed/date-only/timezone-free or future dates. Labels reach
  tool results, graph state, model evidence, sources, and data limitations.
- Deterministic recent-news query enrichment preserving requested topics, explicit
  Tavily settings for both windows, and publication-date requests retaining undated
  sources. An empty weekly search preserves an available daily result.
- Conservative news page filtering for known quote/overview routes, common index
  pages, invalid links, and empty evidence. Fallback decisions count filtered
  candidates; a wider search with no suitable results retains daily candidates.
- News deduplication by normalized URL, substantial matching headlines, and
  high-overlap excerpts with related headlines. Unique-candidate counts drive
  the week fallback; combined daily/weekly results retain first-source metadata
  before ranking and the five-article cap. Text checks preserve differing
  known publication days, figures, and checked negations.
- Deterministic share-cost calculation.
- Guardrails and partial-answer fallbacks.
- Grounded answer format with explicit source links and limitations.
- Prompt-injection protections for retrieved news content.
- Two-step RAG retrieval over a local Markdown knowledge base.
- Persistent Chroma-backed RAG index with incremental chunk synchronization.
- Source/chunk identities, exact-text embedding reuse, metadata-only updates,
  stale-record removal, and per-run ingestion counters.
- File/sidecar fingerprints skip unchanged-source extraction and splitting;
  cached chunks are restored for hybrid retrieval in their original order.
- Sidecar-only PDF and frontmatter-only Markdown edits refresh validated chunk
  metadata without extraction/splitting or new embeddings, including removed fields.
- Standalone `market-research-index` command for explicit knowledge ingestion.
- Deterministic RAG retrieval evaluation cases for company, methodology, and ticker filtering.
- Real-embedding retrieval evaluation command with thirty-three labelled cases,
  covering Apple, Microsoft, JPMorgan Chase, Walmart, NVIDIA, Pfizer, Coca-Cola,
  Exxon Mobil, paraphrases, missing
  reports/issuers, company isolation, year isolation, and a company false
  premise, with saved evidence and baseline metrics.
- Vector-only, BM25-only, and hybrid evaluation modes with separate result files
  and retrieval/setup timing; normal research continues to use hybrid.
- Evaluator vector-threshold override with validation and a saved version-3
  sensitivity experiment; application threshold remains 0.45.
- Configurable rank-fusion weights and fixed-threshold evaluation; default
  keyword/vector ratio provisionally defaults to 1/1, with 2/1 preserved as a
  baseline. Holdout and final-answer validation remain outstanding.
- Final-answer evaluation runner with six evidence-sufficiency cases, mechanical review signals, and saved answer/evidence review reports.
- Application-written missing-evidence summaries that bypass the summary model while retaining available market data and streaming.
- Richer sectioned company and methodology documents with review/version metadata.
- Page-aware PDF ingestion with required YAML sidecar metadata.
- Explicit validated fiscal-year metadata for annual reports, separate from document revisions, used in both retrieval filters.
- Hybrid BM25/vector retrieval with company/report-year filtering, PDF margin cleanup, and bounded neighboring context that shifts at page boundaries.
- PDF page numbers in reference evidence and rendered references.
- Automated Apple annual-report download with generated and validated sidecar metadata.
- Verified Microsoft fiscal-2025 Form 10-K PDF downloader, validated sidecar, and page-labelled evaluation cases; retrieval ranking unchanged.
- Verified JPMorgan Chase 2025 and Walmart 2025/2024 official filing downloaders,
  validated sidecars, and cross-sector/company-year isolation evaluation cases.
- Verified NVIDIA, Pfizer, Coca-Cola, and Exxon Mobil 2025 official filing
  downloaders, validated sidecars, and an eight-company cross-sector corpus.
- Reference evidence passed to the answer model with source labels.
- Graph-step and token-level hybrid streaming in the CLI.
- Mocked tests for normal and failure scenarios.
- Standalone quote/news tool-calling lesson with inspect/direct/model modes,
  validated arguments, bounded news evidence, matched ToolMessages, partial
  failure/no-results handling, explicit dispatch registry, and call budgets.
- Main LangGraph quote/news tool selection and execution, scoped to parsed
  requests with bounded rounds/calls, partial-data preservation, and live CLI traces.
- Live main-CLI tool selection, calculation, and answer streaming verified with
  the configured model and real providers. RAG/calculations remain explicit nodes;
  document tool selection is deferred.
- Optional Langfuse request telemetry with one root trace per CLI question,
  LangGraph/LangChain callback tracing, custom Yahoo/Tavily/RAG spans, safe
  aggregate outcome metadata, TTFT measurement, finish reasons, and CLI-exit
  flushing. Tracing is disabled by default and fails open when unavailable.
- Real Langfuse SDK test verifies two streamed generations under one request,
  generation timestamps and parent relationships with a local exporter. Native
  TTFT is owned by the callback. Root `time_to_first_answer_text_ms` measures CLI
  question acceptance to first answer body, including parsing and retrieval,
  ignoring progress/headings and counting deterministic/fallback answers.

## Next improvements

1. Verify the first live Langfuse trace and add export-time masking so framework
   spans can omit raw prompts, tool payloads, and article content by default.
   Then capture reported token usage where each provider supplies it.
2. Expand official-filing discovery/download to other issuers and evaluate retrieval across more reports.
3. Add clearer multi-ticker comparison output, including optional calculated differences.
4. Improve news relevance, company identity caching, and source-quality ranking;
   add provider timeouts and retry policies guided by recorded failures.
5. Add optional Hugging Face authentication (`HF_TOKEN`) for higher rate limits
   and more reliable embedding-model downloads.
6. Add test coverage for CLI presentation and live-stream event ordering.
7. Add an optional FastAPI interface after the command-line workflow is stable,
   explicitly as a hands-on learning exercise. Reuse the existing research
   workflow and learn request/response models with Pydantic, endpoint routing,
   dependency injection, error handling, and SSE streaming for progress and
   answer events. This is planned work; FastAPI is not currently implemented.

## Deferred capabilities

- Portfolios and holdings
- Trade execution or order management
- Persistent database storage
- Dashboard/UI
- Long-term conversation memory
- Personalized investment advice or buy/sell recommendations

## Product boundaries

The application provides sourced informational market research. It does not execute trades or provide personalized investment advice. Quote and news data may be delayed, incomplete, or unavailable.
