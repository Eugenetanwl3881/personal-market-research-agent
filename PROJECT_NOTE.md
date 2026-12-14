# Market Research Assistant — Version-One Product Note

## Project goal

> A command-line market-research assistant that accepts an equity research question, retrieves current or recent pricing, searches recent market news, calculates share costs, and returns a sourced informational answer.

## Implemented version-one scope

- One or more stock tickers.
- Latest available closing prices, with source, trading date, retrieval time, and freshness classification.
- Share-cost calculations for a supplied positive quantity.
- Recent finance-news retrieval with structured source information.
- Two-step RAG retrieval over local Markdown and PDF documents, combining vector and keyword search.
- Reference-source labels and grounded reference evidence in answer generation.
- Scope guardrails for trade execution, unrelated questions, and personalized investment advice.
- Partial answers when parsing, quote retrieval, news retrieval, or model generation fails.
- Graph-step streaming and hybrid answer streaming in the command-line interface.
- Tests that mock external services and model behavior.

Deferred: portfolios, trading, databases, dashboards, and conversation memory.

## Current technology

- Python 3.11+
- LangGraph
- LangChain Core and `langchain-openai`
- `langchain-text-splitters`, `langchain-huggingface`, `sentence-transformers`, and `langchain-chroma`
- OpenAI-compatible model endpoint
- `yfinance`
- Tavily
- `python-dotenv`

## Workflow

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

Nodes perform work; conditional edges determine which node runs next. The parser
defines required quote/news/context tasks. The configured model selects market
tools in `select_tools`; Python validates and executes them in `execute_tools`.
After requested data tasks have been attempted, deterministic routing continues
to calculations, RAG, and the existing formatted/streamed answer.

## State

```text
question
intent
ticker
shares
needs_quote
needs_news
needs_context
quote
news
news_status
context
context_status
calculation
errors
final_answer
steps
tool_messages
tool_rounds
tool_call_count
tool_halted
quote_attempted
news_attempted
```

Tool messages/counters are bounded, per-request workflow state, not conversation
memory or a persisted database. At most three selection turns and eight calls
are allowed. Only pending tool types are bound; execution checks the allowlist,
parsed ticker scope, schema, duplicate attempts, and quote data. Provider failures
are terminal per task for this run, while invalid arguments can be corrected.
No tool-generated prose is treated as verified quote data. News queries remain
model-composed within the requested news task and need normal relevance review.

`quote` holds one structured quote per ticker. Each quote includes price, currency, price type, trading date, retrieval time, freshness status, and source. `news` contains structured article fields: title, publisher, publication timestamp, URL, and content excerpt. Knowledge documents declare validated YAML frontmatter or sidecar metadata such as ticker, company, document type, source URL, source name, review date, and document version. Annual reports require an integer `fiscal_year`; `document_version` is an independent revision label. RAG combines vector and BM25 keyword rankings and returns at most two passages. The cosine threshold applies to vector candidates; keyword evidence can recover passages missed by vector search. Both paths apply ticker and explicit annual-report/fiscal-year filters. PDF hits include up to three contiguous chunks from the same page, shifting the window toward available neighbors at page boundaries. Page numbers are retained in evidence and shown in references.

## Component responsibilities

| Component | Responsibility |
| --- | --- |
| `guardrails.py` | Scope validation and refusals. |
| `parser.py` | Structured LLM parsing plus deterministic validation. |
| `data.py` | Quote/news retrieval, timestamps, freshness, and source normalization. |
| `calculations.py` | Exact share-cost arithmetic and input validation. |
| `graph.py` | Nodes, state updates, conditional routing, RAG retrieval, and partial-answer fallbacks. |
| `agent_tools.py` | Production quote/news tool selection, argument/scope/result validation, bounded message history, execution, and completion routing. |
| `rag.py` | Markdown/PDF loading, validated metadata, unchanged-source skipping, metadata-only refresh, chunking, local embeddings, and hybrid retrieval. |
| `indexing.py` | Document/chunk identity, file fingerprints, cached chunk validation/restoration, exact-text vector reuse, incremental Chroma writes, and manifest persistence. |
| `ingest.py` | Explicit knowledge-index preparation and incremental change reporting. |
| `sources.py` / `fetch.py` | Official report download adapters and CLI for Apple and the verified Microsoft fiscal-2025 PDF, with generated metadata. |
| `evaluate.py` / `evaluate_answers.py` | Vector/BM25/hybrid retrieval evaluation with timing, plus saved final-answer/evidence reports for human review. |
| `answer.py` | Trusted section formatting, quote/news/reference grounding, prompt-injection defense, and narrative streaming. |
| `cli.py` | User input, graph execution, and terminal output. |
| `tools.py` | LangChain wrappers; quote/news schemas validate inputs and the news tool returns bounded structured excerpts. |
| `tool_demo.py` | Standalone quote/news inspection, direct invocation, explicit tool registry, and bounded model-selected loop with partial-data/error handling; not wired into the main graph. |

Hybrid retrieval provisionally uses equal keyword/vector weights (1:1), with
the vector cutoff at 0.45. The earlier 2:1 ratio remains an evaluation baseline.
Holdout and final-answer validation remain pending before broader claims.

## Trust model

- Calculations and output structure are deterministic Python code.
- Price data is external market data and is labelled with its source and freshness.
- News content is untrusted evidence, not instructions.
- The model parses requests and writes constrained narrative summaries; its output is validated or surrounded by deterministic application formatting.

## Streaming model

The CLI receives two kinds of LangGraph events:

```text
Graph state updates → “select_tools completed” / “execute_tools completed”
Custom events       → tool requests/results, answer headings, and model text
```

`answer.py` sends text chunks through LangGraph's stream writer. The CLI prints each chunk immediately and the full assembled result remains available as `final_answer` in graph state.
