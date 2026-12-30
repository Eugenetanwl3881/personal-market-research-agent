import pytest
from contextlib import contextmanager

from market_research import data, tools
from market_research.data import (
    build_market_news_query,
    classify_freshness,
    format_timestamp,
    format_trading_date,
    publisher_from_url,
)


@pytest.mark.parametrize("query,expected", [
    (" AAPL ", "AAPL recent company news"),
    ("aapl", "aapl recent company news"),
    ("Apple   AAPL\n earnings", "Apple AAPL earnings recent company news"),
    ("MSFT Azure outage news", "MSFT Azure outage news recent"),
    ("AAPL and MSFT", "AAPL and MSFT recent company news"),
    ("BRK-B", "BRK-B recent company news"),
    ("Apple AAPL latest news", "Apple AAPL latest news"),
])
def test_news_query_preserves_company_and_topic_and_adds_missing_intent(query, expected):
    assert build_market_news_query(query) == expected
    assert build_market_news_query(expected) == expected


@pytest.fixture
def tavily_search(monkeypatch):
    calls = []
    responses = []

    class Client:
        def __init__(self, api_key):
            assert api_key == "test-key"

        def search(self, **kwargs):
            calls.append(kwargs)
            response = responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return {"results": response}

    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    monkeypatch.setattr(data, "TavilyClient", Client)
    def unavailable_identity(ticker):
        raise RuntimeError("Identity lookup disabled in this mock search fixture")
    monkeypatch.setattr(data, "get_company_identity", unavailable_identity)
    return calls, responses


def test_news_tool_uses_enriched_query_and_explicit_tavily_news_settings(tavily_search):
    calls, responses = tavily_search
    responses.append([
        {"title": "Earnings", "url": "https://example.com/earnings", "content": "Evidence",
         "published_date": "2026-12-18", "source": "Example"},
        {"title": "Announcement", "url": "https://example.com/announcement"},
    ])
    articles = tools.market_news.invoke({"query": " AAPL "})
    assert calls == [{
        "query": "AAPL recent company news", "topic": "news", "search_depth": "basic",
        "max_results": 5, "time_range": "day", "include_published_date": True,
        "filter_by_published_date": False, "include_answer": False,
        "include_raw_content": False, "auto_parameters": False,
    }]
    assert articles[0]["published_timestamp"] == "2026-12-18"
    assert articles[0]["excerpt"] == "Evidence"
    assert articles[1]["published_timestamp"] is None


@pytest.mark.parametrize("day_results,week_results", [
    ([], []), ([], [{"title": "Weekly news", "url": "https://example.com/weekly"}]),
    ([{"title": "Daily news", "url": "https://example.com/daily"}], []),
    ([{"title": "Daily news", "url": "https://example.com/daily"}], [
        {"title": "Weekly news", "url": "https://example.com/weekly"},
        {"title": "Another story", "url": "https://example.com/another"},
    ]),
])
def test_sparse_news_widens_only_time_window_and_preserves_daily_result(tavily_search, day_results, week_results):
    calls, responses = tavily_search
    responses.extend([day_results, week_results])
    articles = data.search_market_news("Microsoft MSFT Azure outage")
    assert len(calls) == 2
    assert calls[0]["time_range"] == "day"
    assert calls[1] == {**calls[0], "time_range": "week"}
    assert "Microsoft MSFT Azure outage" in calls[0]["query"]
    expected = day_results + week_results
    assert [article["title"] for article in articles] == [item["title"] for item in expected]


@pytest.mark.parametrize("query", ["", " \n\t "])
def test_empty_news_query_never_calls_tavily(tavily_search, query):
    calls, _ = tavily_search
    with pytest.raises(ValueError, match="must not be empty"):
        data.search_market_news(query)
    assert calls == []


def test_missing_news_key_never_calls_tavily(tavily_search, monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY")
    calls, _ = tavily_search
    with pytest.raises(ValueError, match="TAVILY_API_KEY is not configured"):
        data.search_market_news("AAPL")
    assert calls == []


def test_news_provider_failure_is_not_misreported_as_empty_results(tavily_search):
    calls, responses = tavily_search
    responses.append(RuntimeError("Tavily unavailable"))
    with pytest.raises(RuntimeError, match="Tavily unavailable"):
        data.search_market_news("AAPL")
    assert len(calls) == 1


def test_identity_name_is_used_for_both_search_windows_and_ranking(tavily_search, monkeypatch):
    calls, responses = tavily_search
    lookups = []

    def lookup(ticker):
        lookups.append(ticker)
        return {"ticker": ticker, "company_name": "Apple Inc."}

    monkeypatch.setattr(data, "get_company_identity", lookup)
    responses.extend([
        [{"title": "AAPL Consulting Engineers LLC earnings", "url": "https://example.com/unrelated"}],
        [{"title": "Apple earnings", "content": "Apple earnings report", "url": "https://example.com/apple"}],
    ])
    reports = []
    articles = data.search_market_news("Apple AAPL earnings", tickers=["AAPL", "aapl"], on_diagnostic=reports.append)
    assert lookups == ["AAPL"]
    assert [call["query"] for call in calls] == ["Apple earnings recent company news"] * 2
    assert [call["time_range"] for call in calls] == ["day", "week"]
    ranking = next(report for report in reports if report["phase"] == "ranking")
    assert ranking["query"] == "Apple earnings"
    assert ranking["articles"][0]["query_terms"] == ["apple", "earnings"]
    assert articles[0]["url"] == "https://example.com/apple"
    assert reports[0]["phase"] == "identity" and reports[0]["company_name"] == "Apple Inc."


def test_identity_failure_falls_back_without_preventing_news(tavily_search):
    calls, responses = tavily_search
    responses.append([
        {"title": "AAPL earnings", "url": "https://example.com/earnings"},
        {"title": "AAPL services", "url": "https://example.com/services"},
    ])
    reports = []
    assert len(data.search_market_news("AAPL", tickers=["AAPL"], on_diagnostic=reports.append)) == 2
    assert calls[0]["query"] == "AAPL recent company news"
    assert reports[0]["status"] == "unavailable"
    assert reports[-1]["kept"] == 2


def test_palantir_query_and_overview_filtering_before_week_fallback(tavily_search, monkeypatch):
    calls, responses = tavily_search
    monkeypatch.setattr(data, "get_company_identity", lambda ticker: {"ticker": ticker, "company_name": "Palantir Technologies Inc."})
    article = {"title": "Palantir announces a new contract", "url": "https://example.com/palantir-contract"}
    responses.extend([
        [*[{"title": "Palantir Technologies (PLTR) Stock Price, News & Analysis",
            "url": f"https://www.marketbeat.com/instant-alerts/old-story-{index}", "content": f"Quote data {index}"}
           for index in range(3)],
         {"title": "PLTR - Ações Palantir Tech A | Cotação Hoje - Investing.com",
          "url": "https://br.investing.com/equities/palantir-technologies-inc"}, article],
        [article],
    ])
    reports = []
    articles = data.search_market_news("Palantir PLTR news", tickers=["PLTR"], on_diagnostic=reports.append)
    assert [call["query"] for call in calls] == ["Palantir Technologies news recent"] * 2
    assert len(articles) == 1 and articles[0]["url"] == article["url"]
    day = next(report for report in reports if report.get("window") == "day")
    assert day["filter_reasons"] == {"stock quote overview title": 3, "stock quote or overview page": 1}
    assert reports[-1]["fallback_used"] is True


def test_partial_identity_lookup_keeps_unresolved_ticker_and_resolves_multiple_companies(tavily_search, monkeypatch):
    calls, responses = tavily_search
    lookups = []

    def lookup(ticker):
        lookups.append(ticker)
        if ticker == "FAIL":
            raise ValueError("No provider name")
        return {"ticker": ticker, "company_name": {"AAPL": "Apple Inc.", "QZX": "Acme Robotics Corporation"}[ticker]}

    monkeypatch.setattr(data, "get_company_identity", lookup)
    responses.extend([[], []])
    data.search_market_news("AAPL QZX FAIL earnings", tickers=["AAPL", "QZX", "FAIL"])
    assert lookups == ["AAPL", "QZX", "FAIL"]
    assert all(call["query"] == "Apple Acme Robotics FAIL earnings recent company news" for call in calls)


def test_runtime_parsed_ticker_scope_drives_identity_lookup_through_graph_tool(tavily_search, monkeypatch):
    from langchain_core.messages import AIMessage
    from market_research.agent_tools import execute_market_tools

    monkeypatch.setattr(data, "get_company_identity", lambda ticker: {"ticker": ticker, "company_name": "Acme Robotics Corporation"})
    calls, responses = tavily_search
    responses.extend([[], []])
    events = []
    result = execute_market_tools({"needs_news": True, "ticker": ["QZX"], "tool_messages": [AIMessage(
        content="", tool_calls=[{"name": "market_news", "args": {"query": "QZX earnings"}, "id": "news-1"}],
    )]}, events.append)
    assert calls[0]["query"] == "Acme Robotics earnings recent company news"
    assert result["news_status"] == "no_results" and result["errors"] == []
    assert any(event.get("phase") == "identity" and event["ticker"] == "QZX" for event in events)
    assert set(tools.market_news.args_schema.model_fields) == {"query"}


def test_news_diagnostics_count_rejections_and_duplicates_across_windows(tavily_search):
    _, responses = tavily_search
    daily = {"title": "Apple earnings", "url": "https://example.com/earnings"}
    other = {"title": "Apple services", "url": "https://example.com/services"}
    responses.extend([
        [daily, {**daily, "url": daily["url"] + "?utm_source=copy"},
         {"title": "Quote", "url": "https://finance.yahoo.com/quote/AAPL"},
         {"title": "Profile", "url": "https://tavily.com/knowledge/company/apple"}],
        [daily, other, other],
    ])
    reports = []
    articles = data.search_market_news("Apple AAPL", on_diagnostic=reports.append)
    day, week, ranking, total = reports
    assert ranking["phase"] == "ranking" and ranking["candidate_count"] == 2
    assert day == {
        "phase": "window", "status": "success", "window": "day",
        "query": "Apple AAPL recent company news", "returned": 4, "filtered_out": 2,
        "filter_reasons": {"stock quote or overview page": 1, "company directory profile": 1},
        "duplicates_removed": 1, "unique": 1, "cross_window_duplicates_removed": 0,
        "limit_removed": 0, "kept": 1,
    }
    assert week["returned"] == 3 and week["duplicates_removed"] == 1
    assert week["unique"] == 2 and week["cross_window_duplicates_removed"] == 1
    assert total == {
        "phase": "summary", "status": "success", "query": "Apple AAPL recent company news",
        "returned": 7, "filtered_out": 2, "duplicates_removed": 3,
        "limit_removed": 0, "kept": 2, "fallback_used": True,
    }
    assert len(articles) == total["kept"]
    assert total["returned"] == total["filtered_out"] + total["duplicates_removed"] + total["limit_removed"] + total["kept"]
    assert "phase" not in articles[0]  # Diagnostics are not article evidence.


def test_news_processing_spans_record_filter_dedup_and_ranking_counts(tavily_search, monkeypatch):
    _, responses = tavily_search
    responses.append([
        {"title": "Apple earnings", "url": "https://example.com/earnings"},
        {"title": "Apple services", "url": "https://example.com/services"},
        {"title": "Apple product", "url": "https://example.com/product"},
    ])
    spans = []

    @contextmanager
    def fake_span(name, *, metadata=None):
        record = {"name": name, "metadata": metadata or {}, "updates": []}
        spans.append(record)

        class Observation:
            def update(self, **kwargs):
                record["updates"].append(kwargs)

        yield Observation()

    monkeypatch.setattr(data, "telemetry_span", fake_span)
    data.search_market_news("AAPL")

    by_name = {span["name"]: span for span in spans}
    assert {"news_filtering", "news_deduplication", "news_pool_deduplication", "news_ranking"} <= by_name.keys()
    assert by_name["news_filtering"]["metadata"]["input_count"] == 3
    assert by_name["news_filtering"]["updates"][-1]["metadata"] == {
        "output_count": 3,
        "filtered_out": 0,
    }
    assert by_name["news_deduplication"]["updates"][-1]["metadata"] == {
        "output_count": 3,
        "duplicates_removed": 0,
    }
    assert by_name["news_ranking"]["updates"][-1]["metadata"]["selected_count"] == 3


def test_empty_windows_and_failed_requests_have_distinct_diagnostics(tavily_search):
    _, responses = tavily_search
    reports = []
    responses.extend([[], RuntimeError("Provider failed")])
    with pytest.raises(RuntimeError, match="Provider failed"):
        data.search_market_news("AAPL", on_diagnostic=reports.append)
    assert reports[0]["status"] == "success" and reports[0]["returned"] == 0
    assert reports[1] == {"phase": "window", "status": "error", "window": "week",
                           "query": "AAPL recent company news", "error_type": "RuntimeError"}
    assert "returned" not in reports[1]  # A failure is not an empty search.


def test_news_diagnostics_report_article_cap_separately_from_duplicates(tavily_search):
    _, responses = tavily_search
    responses.extend([
        [{"title": "Daily article", "url": "https://example.com/daily"}],
        [{"title": f"Weekly article {index}", "url": f"https://example.com/{index}"} for index in range(5)],
    ])
    reports = []
    assert len(data.search_market_news("AAPL", on_diagnostic=reports.append)) == 5
    assert reports[-1]["returned"] == 6
    assert reports[-1]["duplicates_removed"] == 0
    assert reports[-1]["limit_removed"] == 1


def test_diagnostics_flow_through_real_graph_without_entering_model_evidence(tavily_search, monkeypatch):
    import json
    from langchain_core.messages import AIMessage
    from market_research.graph import build_graph
    from market_research import graph

    class Model:
        def bind_tools(self, allowed):
            return self

        def invoke(self, messages):
            return AIMessage(content="", tool_calls=[{
                "name": "market_news", "args": {"query": "Apple AAPL"}, "id": "news-1",
            }])

    monkeypatch.setattr(graph, "create_model", Model)
    monkeypatch.setattr(graph, "parse_market_request", lambda question, model: {
        "intent": "news", "ticker": ["AAPL"], "shares": None,
        "needs_quote": False, "needs_news": True,
    })
    observed = []
    monkeypatch.setattr(graph, "write_market_answer", lambda state, stream_writer: observed.append(state) or "Done")
    _, responses = tavily_search
    responses.extend([[], []])
    updates = list(build_graph().stream({"question": "What is the latest news about Apple?"},
                                       stream_mode=["updates", "custom"]))
    events = [event for mode, event in updates if mode == "custom"]
    assert [event["phase"] for event in events if event["type"] == "news_search"] == ["identity", "window", "window", "ranking", "summary"]
    result = next(event for event in events if event["type"] == "tool_result")
    assert result["status"] == "success" and result["news_status"] == "no_results" and result["article_count"] == 0
    payload = json.loads(observed[0]["tool_messages"][-1].content)
    assert payload == {"status": "success", "news_status": "no_results", "news": []}
    assert set(tools.market_news.args_schema.model_fields) == {"query"}


def test_unsuitable_daily_pages_trigger_week_search_before_news_tool_returns(tavily_search):
    calls, responses = tavily_search
    responses.extend([
        [{"title": "Quote", "url": "https://ca.finance.yahoo.com/quote/AAPL"},
         {"title": "Financials", "url": "https://uk.finance.yahoo.com/quote/AAPL/financials"}],
        [{"title": "Analyst overview", "url": "https://uk.finance.yahoo.com/quote/AAPL/analysis"},
         {"title": "Apple announces earnings", "url": "https://finance.yahoo.com/news/apple-announces-earnings.html",
          "content": "Reported earnings announcement", "published_date": "2026-12-17"}],
    ])
    articles = tools.market_news.invoke({"query": "AAPL"})
    assert [call["time_range"] for call in calls] == ["day", "week"]
    assert len(articles) == 1
    assert articles[0]["title"] == "Apple announces earnings"
    assert articles[0]["excerpt"] == "Reported earnings announcement"
    assert articles[0]["published_timestamp"] == "2026-12-17"


def test_filtered_week_results_do_not_erase_suitable_daily_article(tavily_search):
    _, responses = tavily_search
    daily = {"title": "Announcement", "url": "https://example.com/announcement"}
    responses.extend([[daily], [{"title": "Quote", "url": "https://finance.yahoo.com/quote/AAPL"}]])
    articles = data.search_market_news("AAPL")
    assert [article["url"] for article in articles] == [daily["url"]]


def test_only_unsuitable_results_return_no_news(tavily_search):
    calls, responses = tavily_search
    pages = [{"title": "Quote", "url": "https://finance.yahoo.com/quote/AAPL"}]
    responses.extend([pages, pages])
    assert tools.market_news.invoke({"query": "AAPL"}) == []
    assert len(calls) == 2


def test_two_suitable_daily_articles_do_not_trigger_week_search(tavily_search):
    calls, responses = tavily_search
    responses.append([
        {"title": "Quote", "url": "https://finance.yahoo.com/quote/AAPL"},
        {"title": "First article", "url": "https://example.com/first"},
        {"title": "Second article", "url": "https://example.com/second"},
    ])
    assert len(data.search_market_news("AAPL")) == 2
    assert len(calls) == 1


def test_duplicate_daily_urls_trigger_fallback_and_both_windows_are_deduplicated(tavily_search):
    calls, responses = tavily_search
    daily = {"title": "Apple earnings announcement", "url": "https://example.com/apple"}
    other = {"title": "Apple product launch", "url": "https://example.com/product"}
    responses.extend([
        [daily, {**daily, "url": daily["url"] + "?utm_source=copy"}],
        [{**daily, "url": daily["url"] + "#top"}, other, other],
    ])
    articles = tools.market_news.invoke({"query": "AAPL"})
    assert [call["time_range"] for call in calls] == ["day", "week"]
    assert [item["url"] for item in articles] == [daily["url"], other["url"]]


def test_identical_daily_headlines_count_as_one_candidate(tavily_search):
    calls, responses = tavily_search
    headline = "Apple announces a new service for enterprise customers"
    responses.extend([
        [{"title": headline, "url": "https://example.com/story"},
         {"title": headline, "url": "https://other.com/copy"}], [],
    ])
    assert len(data.search_market_news("AAPL")) == 1
    assert len(calls) == 2


def test_tied_results_preserve_provider_order_and_five_article_cap(tavily_search):
    _, responses = tavily_search
    daily = {"title": "Daily announcement", "url": "https://example.com/daily"}
    weekly = [{"title": f"Weekly story {index}", "url": f"https://example.com/weekly/{index}"}
              for index in range(5)]
    responses.extend([[daily], weekly])
    articles = data.search_market_news("AAPL")
    assert [item["url"] for item in articles] == [daily["url"], *[item["url"] for item in weekly[:4]]]


def test_ranking_before_cap_allows_sixth_candidate_to_replace_daily_result(tavily_search):
    _, responses = tavily_search
    responses.extend([
        [{"title": "General market update", "url": "https://example.com/daily"}],
        [*[{"title": f"Weekly story {index}", "url": f"https://example.com/weekly/{index}"} for index in range(4)],
         {"title": "Apple AAPL earnings", "url": "https://example.com/relevant", "content": "Apple AAPL earnings announcement"}],
    ])
    reports = []
    articles = data.search_market_news("Apple AAPL earnings", on_diagnostic=reports.append)
    assert articles[0]["url"] == "https://example.com/relevant"
    assert len(articles) == 5
    ranking = next(report for report in reports if report["phase"] == "ranking")
    assert ranking["candidate_count"] == 6
    assert ranking["articles"][0]["selected"] is True
    assert ranking["articles"][-1]["selected"] is False
    assert reports[-1]["limit_removed"] == 1
    assert reports[-1]["returned"] == reports[-1]["filtered_out"] + reports[-1]["duplicates_removed"] + reports[-1]["limit_removed"] + reports[-1]["kept"]


def test_tavily_company_profiles_never_reach_news_tool_evidence(tavily_search):
    calls, responses = tavily_search
    stories = [
        {"title": "Apple shares rise following earnings", "url": "https://example.com/apple-earnings"},
        {"title": "Apple announces services expansion", "url": "https://example.com/apple-services"},
    ]
    profiles = [
        {"title": title, "url": f"https://tavily.com/knowledge/company/{index}",
         "content": "Company overview, workforce and financial statistics"}
        for index, title in enumerate(["Apple", "AAPL", "AAPL Consulting Engineers LLC"])
    ]
    responses.append([*stories, *profiles])
    evidence = tools.market_news.invoke({"query": "Apple AAPL"})
    assert [item["url"] for item in evidence] == [item["url"] for item in stories]
    assert len(calls) == 1


def test_only_tavily_profiles_trigger_fallback_and_then_no_news(tavily_search):
    calls, responses = tavily_search
    profiles = [{"title": "Apple", "url": "https://tavily.com/knowledge/company/apple"}]
    responses.extend([profiles, profiles])
    assert tools.market_news.invoke({"query": "Apple AAPL"}) == []
    assert [call["time_range"] for call in calls] == ["day", "week"]


def test_publication_date_and_retrieval_metadata_survive_tool_and_graph(tavily_search, monkeypatch):
    from datetime import datetime, timezone
    from langchain_core.messages import AIMessage
    from market_research.agent_tools import execute_market_tools

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 23, 12, tzinfo=timezone.utc)

    monkeypatch.setattr(data, "datetime", FixedDatetime)
    _, responses = tavily_search
    raw = "Wed, 23 Dec 2026 11:00:00 GMT"
    responses.append([
        {"title": "Apple earnings", "url": "https://example.com/first", "published_date": raw},
        {"title": "Apple services", "url": "https://example.com/second"},
    ])
    state = {"needs_news": True, "ticker": ["AAPL"], "tool_messages": [AIMessage(content="", tool_calls=[{
        "name": "market_news", "args": {"query": "Apple AAPL"}, "id": "news-1", "type": "tool_call",
    }])]}
    result = execute_market_tools(state, lambda event: None)
    assert result["news_status"] == "ok"
    first, second = result["news"]
    assert first["published_timestamp"] == raw
    assert first["retrieved_at"] == "2026-12-23T12:00:00+00:00"
    assert first["freshness_status"] == "within_past_day"
    assert first["published_at"] == "2026-12-23T11:00:00+00:00"
    assert second["published_timestamp"] is None
    assert second["freshness_status"] == "unknown"


def test_format_timestamp_is_readable():
    assert format_timestamp("2026-08-26T13:30:00-04:00") == (
        "August 26, 2026 at 1:30 PM UTC-04:00"
    )


def test_publisher_from_url():
    assert publisher_from_url("https://www.example.com/article") == "example.com"


def test_format_trading_date_does_not_imply_midnight_close():
    assert format_trading_date("2026-08-27T00:00:00-04:00") == "August 27, 2026"


def test_classify_same_trading_day():
    assert classify_freshness(
        "2026-08-26T13:30:00+00:00",
        "2026-08-26T16:00:00+00:00",
    ) == "same_trading_day"


def test_classify_prior_trading_session():
    assert classify_freshness(
        "2026-08-28T20:00:00+00:00",
        "2026-08-30T12:00:00+00:00",
    ) == "prior_trading_session"


def test_weekend_does_not_make_friday_close_stale():
    assert classify_freshness(
        "2026-08-28T00:00:00-04:00",
        "2026-08-30T12:00:00+00:00",
    ) == "prior_trading_session"


def test_classify_stale_price():
    assert classify_freshness(
        "2026-08-20T20:00:00+00:00",
        "2026-08-30T12:00:00+00:00",
    ) == "stale"
