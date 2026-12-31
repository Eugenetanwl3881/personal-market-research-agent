# Market Research Assistant

A command-line application for sourced, informational equity-market research. It retrieves the latest available closing prices, searches recent news, calculates estimated share costs, and presents the result with sources, timestamps, freshness information, and an investment-advice disclaimer.


## What it does

- Interprets one or more ticker symbols and an optional share quantity from a natural-language question.
- Retrieves the latest available closing price from Yahoo Finance through `yfinance`.
- Searches company news through Tavily's news topic, preferring the past day and falling back to the past week when results are sparse.
- Retrieves relevant stable reference context from the local RAG knowledge base when a question asks for company or industry background.
- Calculates share costs deterministically in Python.
- Labels price type, trading date, retrieval time, source, and freshness.
- Separates verified quote data from reported news and model-written summaries.
- Refuses trade execution, unrelated requests, and personalized investment-advice requests.
- Streams workflow progress and answer text in the terminal.

## Architecture

```text
CLI question
  ↓
LangGraph workflow
  ↓
scope check → structured parsing → model-selected quote/news tools → calculation/RAG → answer
  ↓
terminal progress updates + streamed answer text
```

The graph coordinates the work. The configured model selects quote/news tools
inside the parsed request scope; Python validates and executes those calls.
External retrieval, RAG retrieval, and arithmetic remain ordinary Python functions.
RAG and calculation steps are explicitly routed rather than model-selected tools.

Optional Langfuse tracing creates one request-level trace around each CLI
question. The Langfuse callback receives the LangGraph execution and nested
LangChain model/tool runs. Custom spans add detail for ordinary Python work:

```text
research request
├── LangGraph nodes, model calls, and tools (Langfuse callback)
├── company_identity_lookup (Yahoo Finance)
├── tavily_search [day/week]
└── knowledge_retrieval (local RAG)
```

Tracing is disabled unless `LANGFUSE_TRACING_ENABLED=true`. The CLI flushes
queued telemetry before it exits. Langfuse's callback records native TTFT on
each streamed generation using the model run ID. This may count an initial
empty/metadata chunk. Root metadata `time_to_first_answer_text_ms` measures from
CLI question acceptance to the first answer body text printed, including tracing
setup, parsing, retrieval, and generation. Progress output, whitespace and
heading-only sections do not count; deterministic/fallback answers do. The timer
excludes Python startup/imports and time spent typing the question. It is recorded
once, and absent if no answer body appears. Per-section custom TTFT fields have
been removed; provider finish reasons remain available. A real-SDK regression
test verifies two generations, their timestamps and parent relationships using
local model HTTP responses and an in-memory exporter; it needs no Cloud keys.

The current RAG path is a predictable two-step flow:

```text
Question → retrieve relevant reference chunks → grounded answer
```

The knowledge base is stored in `knowledge/` as Markdown with YAML frontmatter and PDFs with YAML sidecars. The retriever uses local embeddings and a persistent Chroma vector store. By default, the index is stored in `.rag_index/`; set `RAG_INDEX_DIR` to use another local directory. Ingestion compares individual chunks with stored records, reuses embeddings for identical text, updates metadata, and deletes obsolete records. A manifest records source/chunk identities, content hashes, and embedding compatibility.

Retrieval combines up to 20 vector candidates with up to 20 BM25 keyword candidates, using reciprocal rank fusion to return at most two passages. Keyword and vector rankings have equal default weight (1:1), adopted provisionally from development evaluation. The cosine threshold of 0.45 applies to vector candidates; keyword matches can recover passages missed by vector search. These scores rank evidence and are not probabilities that an answer is correct. Keyword scoring scans the loaded chunks locally, which suits the current small corpus.

Both searches filter by ticker, retaining generic untickered documents. An explicit annual-report/10-K reference adds a document-type filter; a single year in that request also filters the integer `fiscal_year` metadata field. `document_version` is a separate revision label, such as `"1"` or `"1.1"`, and is never used as the report year. Within that scope, the search focuses on the topic rather than repeating company and report identifiers. PDF loading strips repeated margin lines. Each selected PDF hit expands to at most three contiguous chunks on the same page, centered on the hit when possible. At a page boundary, the window shifts to use available chunks: two following chunks at the start or two preceding chunks at the end. References display the PDF page number, which can differ from the report's printed page number.

Company documents declare metadata explicitly:

```yaml
---
ticker: AAPL
company: Apple Inc.
document_type: company_overview
source_url: https://investor.apple.com/
source_name: Apple Investor Relations
last_reviewed: 2026-09-26
document_version: "1.1"
---
```

```mermaid
flowchart TD
    START([START]) --> S[scope_check]
    S -->|refused| END1([END])
    S -->|accepted| P[parse_request]
    P -->|parse failure| PA[write_partial_answer]
    P -->|quote or news needed| T[select_tools]
    P -->|context only| R[retrieve_context]
    P -->|no retrieval| A[write_answer]
    T -->|valid calls| X[execute_tools]
    T -->|model failure or budget limit| N{Next required step}
    X -->|tasks still pending| T
    X -->|all data requests attempted| N
    N -->|quotes and shares| C[calculate_cost]
    N -->|context needed| R
    N -->|available data or empty news results| A
    N -->|no usable data| PA
    C -->|context needed| R
    C -->|otherwise| A
    R --> A
    PA --> END2([END])
    A --> END3([END])
```

## Technology

- Python 3.11+
- LangGraph
- LangChain Core and `langchain-openai`
- `langchain-text-splitters`, `langchain-huggingface`, and `langchain-chroma`
- `pypdf` for page-level PDF text extraction
- `sentence-transformers` for local document embeddings
- `PyYAML` for knowledge-document frontmatter
- A configurable OpenAI-compatible chat endpoint: Groq or OpenCode Go
- Optional Langfuse Cloud or self-hosted tracing
- `yfinance`
- Tavily
- `python-dotenv`

## Setup

Create and activate a virtual environment, then install the project in editable mode:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Create a `.env` file in the project root. Never commit this file.

```dotenv
TAVILY_API_KEY=your_tavily_key
LLM_PROVIDER=groq
GROQ_API_KEY=your_groq_key
GROQ_MODEL=openai/gpt-oss-20b
GROQ_MAX_TOKENS=2048
```

Create a key in the [Groq console](https://console.groq.com/keys). The app uses
Groq's [OpenAI-compatible endpoint](https://console.groq.com/docs/openai) through
the existing `langchain-openai` dependency; no additional package is needed.
Edit your existing `.env` rather than replacing keys you already have. See
`.env.example` for the complete configuration template.

`LLM_PROVIDER` selects credentials for every model step: structured request
parsing, quote/news tool selection, and streamed answer generation. Groq uses
`https://api.groq.com/openai/v1` and does not receive OpenCode session headers.
The parser continues using JSON mode with typed validation; tool calling and
answer streaming happen in separate requests. Provider compatibility still
requires a live check with your chosen model.

To enable optional Langfuse tracing, create a Langfuse project and add its
project keys to `.env`. Generate the credentials in the project's settings and
use the base URL matching the region where you created the project. These are
separate credentials from your Groq/OpenCode API key. Never commit `.env`.

Install the updated dependencies with `python -m pip install -e .`. The installed
Langfuse 4.x callback also requires the `langchain` package, now declared in the
project dependencies.

```dotenv
LANGFUSE_TRACING_ENABLED=true
LANGFUSE_PUBLIC_KEY=your_langfuse_public_key
LANGFUSE_SECRET_KEY=your_langfuse_secret_key
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

The free Langfuse Cloud Hobby plan is sufficient for development. Langfuse
tracing is independent of the Groq/OpenCode model provider. If tracing is
enabled but the package or keys are unavailable, the application prints a
warning and continues without telemetry. Keep it disabled when you do not want
request data sent to an external tracing service.

Verify generation timestamps locally with:

```bash
python -m pytest -q tests/test_telemetry_sdk.py
```

`GROQ_MAX_TOKENS` limits output per request, including reasoning tokens for
models that use them. It does not limit input tokens or total workflow usage.
Increase it if responses are truncated, subject to your account's limits.
One research question makes several API calls; free-tier rate limits can cause
HTTP 429 errors. Check your [account limits](https://console.groq.com/settings/limits).
The application does not automatically switch providers after an error.

To use your existing OpenCode setup instead:

```dotenv
LLM_PROVIDER=opencode
OPENCODE_API_KEY=your_opencode_key
OPENCODE_BASE_URL=https://opencode.ai/zen/go/v1
OPENCODE_MODEL=deepseek-v4-flash
```

If `LLM_PROVIDER` is absent, the app defaults to OpenCode for backwards
compatibility. Both providers have configurable model names. OpenCode also
retains its existing base-URL and session-header settings.

After saving your Groq key, test the connection from the project root with your
virtual environment active (this makes one real API request):

```bash
python -c 'from market_research.answer import create_model; print(create_model().invoke("Reply with exactly: Groq connection works.").content)'
```

Then test parsing, quote-tool selection, calculation, and streamed output:

```bash
market-research "How much would 2 shares of AAPL cost?"
```

Finally try news as well (requires your existing Tavily key):

```bash
market-research "What is the latest available AAPL price and recent news?"
```

## Usage

After installation, run either form:

```bash
market-research "What was the latest available closing price of NVDA, how much would 8 shares cost, and what recent news was reported?"
```

```bash
python -m market_research.cli "Compare AAPL and MSFT prices."
```

Running `market-research` with no question starts an interactive prompt.

News queries are prepared by Python before reaching Tavily. In the main graph,
parsed tickers are supplied as runtime tool configuration. For each unique ticker,
`get_company_identity()` calls Yahoo Finance through `yfinance.Ticker.get_info()`
and returns the available company name, short name, website, exchange, source,
and retrieval time. A returned symbol must match the requested ticker when present;
missing names and provider errors are handled without guessing a company name.

Successful names replace ticker tokens in the news query. For example, with a
provider identity of `AAPL → Apple Inc.`, both `AAPL earnings` and
`Apple AAPL earnings` become `Apple earnings recent company news`. Generic trailing
legal suffixes are removed for search readability; no per-company alias catalog
is maintained. Adjacent repeated names or distinctive leading name fragments are
collapsed using the resolved name: `Palantir PLTR news` becomes
`Palantir Technologies news recent`, rather than repeating Palantir. Common-word
prefixes and intervening topic wording are not broadly deduplicated.
Company names and tickers are not joined with mandatory Boolean
conditions. Topic wording, unresolved tickers, and multiple requested companies
are preserved. Ranking uses the same name-based query so it can match an Apple
headline even when that headline omits AAPL. No article identity filter is added:
better query targeting and lexical ranking do not prove issuer relevance.

The CLI shows resolved names, lookup failures, and the final Tavily query.
Lookup failures retain original terms and allow news retrieval to proceed.
Each unique ticker is resolved once per search invocation, shared by the day and
week searches. There is no cross-run cache yet; this adds provider requests and
latency but no additional model calls. Direct Python callers must supply ticker
scope explicitly, e.g. `search_market_news("AAPL earnings", tickers=["AAPL"])`.
Without ticker scope, the original query-enrichment behavior is retained; arbitrary
uppercase words are never guessed to be tickers. The standalone tool demo has no
parsed scope and retains that behavior too.

Company identity and query rewriting have mocked provider and integration tests.
The original nine-case ranking evaluation remains unchanged: it tests frozen
bare queries without identity lookup, preserving the original 8/9 limitation.
An additional test demonstrates that the provider-name query ranks Apple above
the unrelated AAPL company in the frozen example; this is not universal entity
matching or an independent evaluation.

Both search windows use `topic="news"`, `search_depth="basic"`, and at most five
results. The first search uses `time_range="day"`; fewer than two unique suitable
results after page filtering and deduplication triggers a `week` search with the
same query and settings. Daily candidates are combined with the filtered weekly
candidates, deduplicated again, ranked, and then limited to five articles. Daily
copies retain priority during deduplication; unique weekly articles can outrank
daily ones. Equal ranking scores preserve input order. Automatic parameter selection, generated answers, and raw
article content are disabled. Publication dates are requested explicitly;
`filter_by_published_date=False` retains undated sources, whose dates remain
unknown. Tavily dates are estimates and can reflect updates rather than original
publication. See the [Tavily Search API reference](https://docs.tavily.com/documentation/api-reference/endpoint/search).

Each returned article preserves the provider's `published_timestamp`, adds a
separate UTC `retrieved_at`, and carries deterministic metadata from
`news_freshness.py`. Offset-aware ISO and RFC-style dates are normalized to UTC
in `published_at` and formatted for display. Python classifies elapsed age at
retrieval as `within_past_day` (up to 24 hours), `within_past_week` (up to seven
days), or `older_than_week`. Times later than retrieval are `future_date`.
Missing, malformed, date-only, and timezone-free publication values have
`freshness_status="unknown"` with a reason; no time or timezone is guessed.
Date-only values remain visible as dates. All these results remain eligible:
freshness checks label uncertainty rather than filtering articles. The ranker
uses parseable timestamps with known time zones as a recency preference, not proof
of date accuracy.
Sources show publication/update estimates, retrieval times, freshness labels,
and notes; uncertain, future-dated, and older items are flagged under Data
limitations. The news model receives the same metadata and must not infer that
newly retrieved content was newly published. Recency is assessed at retrieval,
not independently verified against the original publisher.

News search diagnostics stream to the CLI before answer generation. Each day or
week window reports raw results returned, pages filtered out with rejection-reason
counts, duplicates removed within that window, unique candidates, overlap with
earlier results, articles dropped by the five-item cap, and the overall count kept.
A final summary totals both windows and states whether the week fallback ran.
For example:

```text
- News search [day]: 5 returned, 3 filtered out, 1 duplicates removed, 1 unique in window; 0 overlaps with earlier results, 0 over limit, 1 kept overall
  - Filtered 3: company directory profile
```

An API failure is reported as a failed window, not zero results. The tool-result
line separately shows `ok` or `no_results` with the article count. Totals count
within-window and cross-window duplicates exactly once; raw returned counts may
include the same article in both requests. Diagnostics use an optional callback
on `search_market_news`, passed through runtime tool configuration and the graph's
existing custom stream. They do not enter model evidence, add API calls, or persist
raw search responses. Direct Python callers can collect reports using
`search_market_news("AAPL", on_diagnostic=reports.append)` with `reports = []`.

`news_ranking.py` orders the filtered, deduplicated pool before the five-article
cap. It uses a simple documented development baseline:

```text
query coverage = (2 × title term matches + excerpt term matches) / (3 × query terms)
recency = max(0, 1 − elapsed seconds / seven days)
score = 0.8 × query coverage + 0.2 × recency
```

Query terms are distinct normalized words from the tool's original news query;
generic terms such as `latest`, `news`, and `company` are excluded. Matching is
lexical, without company aliases, stemming, synonyms, or entity resolution.
Unknown, malformed, date-only, timezone-free, future, and older-than-week dates
receive no recency boost. Stable ties preserve provider order. Publisher quality
is not scored, and a high score is not evidence of factual correctness or correct
company identity. Ranking does not fetch more pages or add model calls. Each
search window still requests at most five results, and the existing sparse-day
fallback policy is unchanged; ranking cannot recover candidates never retrieved.

The CLI's ranking event shows candidate count, per-article score components, and
which candidates survive the cap. These diagnostics stay outside model evidence.
Run the fixed, synthetic ranking comparison with no APIs:

```bash
python -m market_research.evaluate_news_ranking
```

The initial nine development cases improve from 2/9 passing under provider order
to 8/9 under ranking. The retained failure is an AAPL company-name collision:
keyword overlap alone cannot resolve issuer identity. The evaluation deliberately
exits with status 1 while a labelled case fails. Results and baseline comparisons
are saved under `evaluations/results/`; use `--output` to preserve an experiment.
These AI-assisted cases were written alongside the rules and are not independent
production accuracy estimates. See `evaluations/README.md` for evaluation scope.

Before formatting evidence, deterministic checks exclude missing/invalid links,
pages with neither a title nor an excerpt, publisher home pages, common search/news
listing routes, and explicit stock overview routes on Yahoo Finance, MarketWatch,
Nasdaq, CNBC, and Investing.com (including localized `/equities/...` quote pages).
Generic `Stock Price, News & Analysis` titles are rejected even when the URL
resembles an article, because the supplied title identifies overview evidence.
Genuine article headlines on those same publishers remain eligible. Tavily `/knowledge/company/...` directory profiles are also
excluded, including profiles about the requested issuer: they are not news
articles. A narrow stock-quote overview title pattern also catches that
page type on unfamiliar routes. Publisher domains are not blocked: article paths
from those same sites remain eligible. Rules and rejection reasons live in
`news_filters.py`; they do not fetch pages or make additional model calls.
Undated article candidates remain eligible. These conservative checks do not
prove that every remaining page is a relevant, trustworthy, recent article;
unknown overview routes can still pass. Quality ranking remains future work.

`news_dedup.py` compares URLs without modifying source URLs: it ignores fragments,
known tracking parameters, `www`, default ports, and recognized Yahoo Finance
regional host variants. Functional query parameters and path case are preserved.
It also compares substantial normalized headlines (at least six words), and
near-copy excerpts of at least forty words using five-word sequence overlap
(Jaccard at least 0.9) plus headline overlap (at least 0.8). Different known
publication days, numeric figures, or checked negations prevent text-based
merges; a repeated URL still identifies the same page. The first occurrence keeps
its original URL, publisher, date, and content. No extra model calls or page
fetches are used. These lexical rules can miss paraphrased syndicated stories or
merge same-day reporting about the same event; they are not semantic proof.

The main command now uses native tool calling. After scope checking and structured
parsing, `select_tools` asks the configured model for quote/news calls, and
`execute_tools` writes real results into graph state. The CLI shows requested
tool names/arguments and success/error events, then streams the existing answer.
When tasks remain, the graph returns to `select_tools` with matched ToolMessages.
Once all requests have been attempted, Python proceeds to calculation, document
retrieval, and answer generation without asking the selector to compose an answer.

Only pending tool types are exposed. Quotes are limited to parsed tickers; unknown
tools, malformed arguments, and duplicate requests are rejected. One run allows
at most three selection-model turns and eight requested calls (including rejected
calls). Provider failures are terminal for that task in the current run; invalid
arguments may be corrected while budget remains. Missing tasks are explicitly
reported if selection fails or reaches a limit. This bounds application tool
requests, not HTTP retries, total tokens, or network latency. Large ticker lists
can exceed the budget and receive a partial answer.

Available news survives quote failure, and available quotes/calculations survive
news or selector failure. News-only empty results are distinguished from errors.
Quote data is checked for matching ticker and a positive finite price before
being accepted. Tool-news excerpts are mapped back to the existing answer state's
`content` field. RAG-only requests bypass tool selection. The opening summary
covers quotes, calculations, and reference evidence; news evidence and availability
are handled in the dedicated news section. The summary prompt receives no article
counts or news status, and instructs the model not to describe news or missing
excerpts. News-only summaries point readers to the news section.
Normal research usually adds one tool-selection model call, or more when the
model requests tools across turns. Provider billing and quotas apply separately.
The live main-CLI check exercised quote/news selection, share-cost calculation,
and answer streaming. A follow-up graph check used both tools in one selection
turn, with valid quote/news state, calculation, and no graph errors. Results are
saved locally in `evaluations/results/main_graph_tools_smoke.json`. All 261 tests
pass. These smoke checks establish integration, not universal tool-selection
or answer accuracy.

### Learning model-selected tool calling

The standalone quote/news tool demo is separate from the main LangGraph workflow.
First inspect both names, descriptions, and typed input schemas (no network/model):

```bash
python -m market_research.tool_demo --inspect
```

Invoke the tools yourself (Yahoo Finance or Tavily requests, no LLM):

```bash
python -m market_research.tool_demo --invoke AAPL
python -m market_research.tool_demo --news "Apple earnings"
```

Then let the configured OpenCode model request it:

```bash
python -m market_research.tool_demo "What is AAPL's latest available closing price?"
python -m market_research.tool_demo "What recent market news is there about Apple?"
python -m market_research.tool_demo "What is AAPL's latest closing price, and what recent news is there about Apple?"
```

`DEMO_TOOLS` maps the allowed names `stock_quote` and `market_news` to tools.
`bind_tools(list(DEMO_TOOLS.values()))` exposes both schemas. The model returns
`AIMessage.tool_calls`; Python selects a tool from the explicit registry,
validates its arguments, invokes it, and appends a `ToolMessage` whose
`tool_call_id` matches the request. Both tools may be requested in one model
response or over multiple turns; execution is sequential. A subsequent model
turn receives the requests and results and can finish. `run_tool_demo()` is the
runner; the earlier `run_quote_demo` name remains a compatibility alias.
The CLI prints `model_request`, `tool_call`, and `tool_result` events, followed
by an answer. These are execution traces, not hidden model reasoning. No forced
tool choice or structured-output response format is used in this example.

The default budget is three requested tool calls (including rejected/failed
ones), with at most four model turns. Use `--max-tool-calls 1` through `5` to
change it. The budget does not impose a network timeout. Unknown tools and bad
arguments return error messages to the model; malformed tool-call IDs/JSON and
budget exhaustion stop the demo. No-request and all-failed runs exit with an
error instead of presenting an answer without any successful data lookup. A
valid quote or news result survives failure of the other tool, with explicit
tool-error limitations appended. An empty news list is a successful search
labelled `news_status: no_results`, not an API error. If no evidence was found,
the application supplies a no-news explanation instead of the model's narrative.
The ticker schema
normalizes case/whitespace, permits stock symbols such as `BRK-B`, rejects
unexpected fields, and validates syntax; it does not establish that a ticker
exists. The news query is normalized, limited to 500 characters, and rejects
unexpected fields. Provider data errors remain possible.

The news tool returns at most five articles with title, publisher, publication
timestamp, HTTP(S) URL, and a plain-text excerpt capped at 1,200 characters.
When clipping is necessary, both the tool and answer preparation use the same
helper to end at the last complete sentence within the cap. If none fits, they
use a word boundary, falling back to a hard cut for a single oversized word.
Short excerpts remain intact after whitespace normalization; punctuation is
never added. Sentence detection uses lightweight punctuation rules with common
English abbreviation handling, rather than a full language-aware tokenizer.
Additional raw article fields are dropped. Formatting removes HTML tags but
does not detect or guarantee protection against prompt injection. The prompt
explicitly treats all article fields as untrusted data, requires source links
for news, and distinguishes reported facts, opinions and predictions. The
allowlist exposes no shell or URL-fetch tool. The shared underlying data functions
retain their existing behavior; the main graph now uses the same bounded news
tool and maps excerpts to answer state.

This is a learning example, with prompt instructions to use only tool evidence;
it is not the main CLI's guardrail/answer-format pipeline. The narrative is not
deterministically checked against every quote field. The main graph now has its
own scoped/bounded tool nodes around the existing answer pipeline. In the demo,
the prompt guides quote/news selection;
there is no separate parser enforcing that every requested data type was fetched.
Document retrieval and calculation tools are not exposed in this demo. It uses
existing OpenCode and Tavily configuration and may incur model/search
usage; `--inspect` and mocked tests require no API calls.

```bash
python -m pytest -q tests/test_tool_demo.py
```

Live smoke verification succeeded with the configured OpenCode model: it
requested `stock_quote` for AAPL, received a Yahoo Finance result, then returned
an answer identifying the source/trading date and latest-close limitation.
This confirms the current configured model/endpoint path, not all Go models.
The original single-tool milestone passed 221 tests. The current demo tests also
cover news-only and combined requests, sequential/batched messages, bounded
evidence, no results, partial failures and mixed-tool call budgets. Mocks test
execution/protocol behavior; actual model tool selection is checked separately
with live smoke requests, not inferred from mocked tool requests.
The latest run passed all 240 tests, including 43 demo tests. All three live
quote-only/news-only/combined selection checks passed with successful provider
results. The combined request produced both tool calls in one model response.
Local smoke results are saved in `evaluations/results/tool_selection_smoke.json`;
these three cases are not a general tool-selection benchmark.

### Prepare reference knowledge

Prepare the local RAG index explicitly with:

```bash
market-research-index
```

The equivalent module command is:

```bash
python -m market_research.ingest
```

Download the latest available Apple annual report automatically:

```bash
market-research-fetch --ticker AAPL
```

The current Apple source adapter tries recent official investor-relations
annual-report PDFs and writes both the PDF and a validated YAML sidecar under
`knowledge/raw/apple/`. To fetch a specific year, use `--year`, and use
`--force` to replace an existing local copy:

```bash
market-research-fetch --ticker AAPL --year 2025
market-research-fetch --ticker AAPL --year 2025 --force
```

After downloading a report, refresh the persistent index:

```bash
market-research-index
```

Microsoft fiscal-2025 Form 10-K is also available through the downloader:

```bash
market-research-fetch --ticker MSFT --year 2025
```

It writes `knowledge/raw/microsoft/annual_report_2025.pdf` and its YAML sidecar.
The PDF is from Microsoft's official investor-relations host:
[Microsoft fiscal-2025 Form 10-K](https://microsoft.gcs-web.com/static-files/9640e86d-a99f-4502-934d-1d3c883fa786).
Microsoft's adapter uses a registry of verified PDF URLs; it currently supports
only fiscal 2025. With no `--year`, it selects the newest configured PDF, not
necessarily the latest report Microsoft has published. Unsupported years fail
explicitly. The existing local PDF/sidecar is protected unless `--force` is used.
Apple's recent-year discovery behavior is unchanged. Both adapters use the
existing PDF loader; no format conversion is required.

JPMorgan Chase and Walmart also have configured official annual-report
downloaders:

```bash
market-research-fetch --ticker JPM --year 2025
market-research-fetch --ticker WMT --year 2025
market-research-fetch --ticker WMT --year 2024
```

The current corpus includes JPMorgan Chase (banking) and Walmart (retail) to
exercise cross-sector retrieval. Walmart's 2024 source uses the official SEC
Form 10-K PDF because its presentation-oriented annual-report PDF does not have
a reliable text layer for the current `pypdf` loader.

The corpus also includes four additional sectors:

```bash
market-research-fetch --ticker NVDA --year 2025
market-research-fetch --ticker PFE --year 2025
market-research-fetch --ticker KO --year 2025
market-research-fetch --ticker XOM --year 2025
```

These add NVIDIA (semiconductors), Pfizer (pharmaceuticals), The Coca-Cola
Company (consumer staples), and Exxon Mobil (energy). Their reports use
configured official investor-relations or SEC-hosted PDF sources and validated
YAML sidecars. Run `market-research-index` after downloading them.

Use `--force` or `--force-rebuild` to rebuild even when the existing index is current. You can override the source and output locations with `--knowledge-dir` and `--index-dir`. Research queries still check the index automatically, so explicit ingestion is optional but useful when preparing a deployment or verifying the knowledge base.

### Incremental ingestion and identity

| Identity | Based on | Purpose |
| --- | --- | --- |
| Document ID | Path relative to the knowledge directory | Keeps a source's identity across content/metadata edits. |
| Chunk ID | Document ID, PDF page, exact text hash, repeated-text occurrence | Keeps source/page references distinct without depending on mutable offsets. |
| Content hash | Exact extracted chunk text | Reuses a vector when the same text appears in another source or location. |

An unchanged run embeds no document text. Adding a report embeds only text not
already represented in the compatible index. Editing a report reuses unchanged
chunk text, inserts new chunks, updates offsets/metadata, and removes old chunks.
A metadata-only edit updates Chroma metadata without embedding. Deleting sources
removes their records, including when the knowledge directory becomes empty.
Missing directories and invalid source metadata fail before synchronization.

Exact duplicate extracted text shares embedding work, while each source/page
keeps a separate Chroma record for filtering and citations. A rename changes
document/chunk IDs, but reuses matching vectors before deleting the old records.
Duplicate counts describe exact extracted text, not near-duplicate meaning or
byte-identical PDF files. Reuse draws from currently indexed records; vectors
for text deleted in an earlier run are not kept in a separate permanent cache.

The command reports added, metadata-updated, deleted, and unchanged chunks,
unique texts embedded, reused embedding assignments, and duplicate counts.
`Sources processed` counts files sent through extraction/loading and splitting;
`Sources skipped` counts unchanged files whose chunks were restored from Chroma.
`Sources with metadata refreshed` counts content-preserving edits handled without
extraction or splitting. The chunk-level `Metadata updates` count reports actual
record changes; YAML comments or formatting edits can require none.
PDF pages are counted under `Documents`; `Source files` counts the source files.
The overall signature still records corpus/configuration changes for evaluations;
a changed signature alone no longer forces a full rebuild.

The old version-1 manifest needs one full migration rebuild. Changing the
embedding model, the index identity schema, or using `--force` also rebuilds.
Custom embedding implementations whose hidden configuration changes must use
`--force`; exposed `model_name` and `encode_kwargs` are included in compatibility.

Ingestion reads source bytes to calculate SHA-256 fingerprints before extraction.
PDF fingerprints include the selected YAML sidecar's name and bytes. When the
fingerprint and processing configuration match, it skips extraction and splitting,
restoring the source's chunks from Chroma in their original manifest order.
These restored chunks remain available for BM25 and PDF context expansion.
New/content-changed sources follow the existing validated loader and splitter.
Source deletions continue to remove obsolete records.

For PDFs, a separate hash of the PDF bytes proves the content file is unchanged
when only the sidecar changes. The sidecar is validated and its declared metadata
replaces the old declared fields on restored chunks, preserving text, IDs, page
numbers, offsets, and vectors. Markdown frontmatter edits follow the same path
when the parsed body text hash matches; this reads/parses Markdown but skips
splitting. Omitted optional fields are removed, and `ticker_scope` is recomputed.
Both vector filtering and BM25 receive the refreshed metadata. Invalid metadata
fails before synchronization. Chunking/loader changes and `--force` still take
the normal processing path even if only metadata was edited.

Older version-2 manifests need one processing pass to save separate content/file
fingerprints and page counts, without forcing new embeddings. Missing/damaged cached chunks fall back
to source processing. Chunking settings, loader version, PDF/splitter package
versions, and `--force` invalidate the skip path. Bump `loader_version` in
`_source_processing_config()` when extraction or normalization rules change.
File hashes still require reading every file; this avoids parsing and splitting,
not disk reads. Use one ingestion writer per collection.
The manifest is replaced atomically after database writes;
the overall operation is not a database transaction. Interrupted writes can be
reconciled by rerunning ingestion. Keep the same knowledge root for a collection:
its relative paths define document identity.

PDF files can be placed anywhere below the knowledge directory. Each PDF requires a same-named YAML sidecar because PDFs do not contain the project’s frontmatter format:

```text
knowledge/raw/apple/annual_report_2025.pdf
knowledge/raw/apple/annual_report_2025.yaml
```

Example sidecar:

```yaml
ticker: AAPL
company: Apple Inc.
document_type: annual_report
source_name: Apple Investor Relations
source_url: https://example.com/apple-report.pdf
published_date: 2025-10-31
last_reviewed: 2026-09-26
fiscal_year: 2025
document_version: "1"
```

Annual reports require an explicit integer `fiscal_year` between 1900 and 2099
(the year range currently recognized in requests). This is the year covered
by the report, which may differ from its publication year. General company
overviews and methodology documents may omit it. Existing annual-report
frontmatter or sidecars using `document_version: "2025"` must add
`fiscal_year: 2025`; revise the version label independently. The loader does
not infer a fiscal year from the revision label, filename, or publication date.
Metadata changes update stored chunk metadata automatically without reembedding
unchanged text. The original PDF does not need to be downloaded again.

The loader creates one document per non-empty PDF page and preserves `page_number`, `page_count`, `source`, and `source_format` metadata. Run `market-research-index` after adding or changing a PDF. Scanned image-only PDFs are not supported yet because they require OCR.

## Output design

After the answer, the CLI prints `Model completions` when the provider reports
a finish reason for streamed summary/news generation. LangChain exposes it in
`AIMessageChunk.response_metadata["finish_reason"]`, often on an empty terminal
chunk. The app reads metadata before skipping empty text and sends a separate
`model_completion` custom event; completion diagnostics are not part of the saved
answer text. `stop` indicates normal completion, while `length` prints an output-
limit warning because the answer may be incomplete. No automatic retry or budget
increase is performed. Providers/mocks without this metadata produce no completion
line. These records are currently displayed, not durably logged, so finish reasons
from earlier runs cannot be recovered retrospectively.

Python renders predictable, data-sensitive sections:

- Summary
- Quotes
- Estimated share cost, when shares are requested
- Recent news and source links
- Reference sources, when RAG context is used
- Data limitations
- Disclaimer

The language model writes only the narrative summary and news summaries. Quotes, sources, arithmetic, timestamps, and disclaimers are rendered by application code. News excerpts are treated as untrusted data and explicitly delimited in the model prompt; instructions inside articles are ignored.

If reference context is requested but no usable excerpts are retrieved, Python
writes a limitation summary directly and skips the summary-model call. It
distinguishes retrieval failure from no matching evidence. Available quotes,
calculations, and news still appear for mixed requests.

## Testing

Run the test suite with:

```bash
python -m pytest -q
```

External services are mocked in the normal tests, so they are fast, deterministic, and do not consume Yahoo, Tavily, or model API requests.

The RAG tests also include deterministic evaluation cases for Apple, Microsoft,
JPMorgan Chase, Walmart, methodology questions, keyword recovery when vector
search misses the answer, company/year filtering, PDF margin cleanup, adjacent
context, and PDF page references.

To measure retrieval with the real embedding model and current documents:

```bash
python -m market_research.evaluate
```

This evaluates thirty-three labelled questions without calling the answer model or market
data APIs. Results and retrieved evidence are saved to the Git-ignored
`evaluations/results/latest_hybrid.json`. Use `--mode vector`, `--mode bm25`, or
`--mode hybrid` to compare candidate selection; each mode has a separate
`latest_<mode>.json` output. Reports include per-query and mean/median retrieval
time, with setup measured separately. Hybrid remains the application's default.
Use `--threshold 0.40 --output evaluations/results/my_threshold_run.json` to
experiment with the vector cutoff without changing application defaults.
Use `--keyword-weight 1 --vector-weight 1` to compare fusion ratios. Defaults
are keyword/vector 1/1; reports record both weights. Use
`--keyword-weight 2 --vector-weight 1` to reproduce the previous ratio.
See [the evaluation guide](evaluations/README.md)
for metrics and known baseline failures. It checks retrieval directly; it does
not evaluate request parsing or final-answer quality.

To generate final answers for the six evidence-sufficiency cases and prepare
a human review, run:

```bash
python -m market_research.evaluate_answers
```

This calls your configured OpenCode model. It saves actual answers, evidence,
and automated review signals to `evaluations/results/answers_latest.json`, plus
a readable `answers_latest.md` review checklist. Automated signals are not
correctness grades; review the full answers against their evidence. See the
[evaluation guide](evaluations/README.md#final-answer-evaluation) for details.

## Current limitations

- Prices are latest available closes, not guaranteed live prices.
- Yahoo Finance and Tavily data can be delayed, incomplete, or unavailable.
- The RAG corpus is small and local. Download adapters cover Apple and Microsoft's configured fiscal-2025 PDF; broader discovery and scheduled refresh are future work.
- Hugging Face authentication is currently optional; configure `HF_TOKEN` later
  if higher rate limits or more reliable embedding-model downloads are needed.
- The first version has no portfolios, trade execution, database, dashboard, or conversation memory.
- The assistant does not provide personalized buy/sell recommendations. (YET)
