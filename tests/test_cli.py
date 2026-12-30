"""CLI diagnostics are Python events, independent of model-generated text."""

import sys

import pytest

from market_research import cli


@pytest.fixture(autouse=True)
def disable_cloud_tracing(monkeypatch):
    """CLI presentation tests must not use a developer's Cloud credentials."""
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "false")


def test_cli_displays_search_counts_reasons_and_summary(monkeypatch, capsys):
    events = [
        {"type": "model_completion", "section": "summary", "finish_reason": "stop"},
        {"type": "model_completion", "section": "news", "finish_reason": "length"},
        {"type": "news_search", "phase": "identity", "status": "success", "ticker": "AAPL", "company_name": "Apple Inc."},
        {"type": "news_search", "phase": "identity", "status": "unavailable", "ticker": "QZX", "error_type": "ValueError"},
        {"type": "news_search", "phase": "ranking", "status": "success", "candidate_count": 1,
         "query_weight": 0.8, "recency_weight": 0.2, "articles": [{"rank": 1, "selected": True,
         "score": 0.9, "query_coverage": 1.0, "recency": 0.5, "title": "Article title"}]},
        {"type": "news_search", "phase": "window", "status": "success", "window": "day",
         "query": "Apple recent company news",
         "returned": 5, "filtered_out": 3, "duplicates_removed": 1, "unique": 1,
         "cross_window_duplicates_removed": 0, "limit_removed": 0, "kept": 1,
         "filter_reasons": {"company directory profile": 3}},
        {"type": "news_search", "phase": "summary", "status": "success", "returned": 5,
         "filtered_out": 3, "duplicates_removed": 1, "limit_removed": 0, "kept": 1,
         "fallback_used": True},
        {"type": "tool_result", "name": "market_news", "status": "success", "news_status": "ok", "article_count": 1},
    ]

    class Graph:
        def stream(self, state, stream_mode):
            for event in events:
                yield "custom", event
            yield "updates", {"write_answer": {"steps": ["write_answer completed"], "final_answer": "Done"}}

    monkeypatch.setattr(cli, "build_graph", Graph)
    monkeypatch.setattr(sys, "argv", ["market-research", "Apple news"])
    cli.main()
    output = capsys.readouterr().out
    assert "News search [day]: 5 returned, 3 filtered out, 1 duplicates removed, 1 unique in window" in output
    assert "Filtered 3: company directory profile" in output
    assert "News search total: 5 returned, 3 filtered out, 1 duplicates removed, 0 over limit, 1 kept" in output
    assert "week fallback: yes" in output
    assert "market_news (success, ok, 1 articles)" in output
    assert "Final answer:\nDone" in output
    assert output.index("Model completions:") > output.index("Final answer:\nDone")
    assert "summary: stop" in output
    assert "news: length (output limit reached; answer may be incomplete)" in output
    assert 'News query: "Apple recent company news"' in output
    assert 'Company identity: AAPL → "Apple Inc."' in output
    assert "Company identity: QZX unavailable (ValueError); preserving original query terms" in output
    assert "News ranking: 1 candidates; 80% query coverage, 20% recency" in output
    assert 'Rank 1 (selected): score 0.900, query 1.000, recency 0.500' in output


@pytest.mark.parametrize("failed", [False, True])
def test_cli_distinguishes_failed_search_from_success_with_no_articles(monkeypatch, capsys, failed):
    class Graph:
        def stream(self, state, stream_mode):
            if failed:
                yield "custom", {"type": "news_search", "phase": "window", "status": "error",
                                 "window": "week", "error_type": "RuntimeError"}
                yield "custom", {"type": "tool_result", "name": "market_news", "status": "error"}
            else:
                yield "custom", {"type": "tool_result", "name": "market_news", "status": "success",
                                 "news_status": "no_results", "article_count": 0}
            yield "updates", {"write_answer": {"steps": ["write_answer completed"], "final_answer": "Done"}}

    monkeypatch.setattr(cli, "build_graph", Graph)
    monkeypatch.setattr(sys, "argv", ["market-research", "Apple news"])
    cli.main()
    output = capsys.readouterr().out
    if failed:
        assert "News search [week]: failed (RuntimeError)" in output
        assert "market_news (error)" in output
        assert "no_results" not in output
    else:
        assert "market_news (success, no_results, 0 articles)" in output
