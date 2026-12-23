import pytest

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


def test_combined_results_preserve_daily_priority_and_five_article_cap(tavily_search):
    _, responses = tavily_search
    daily = {"title": "Daily announcement", "url": "https://example.com/daily"}
    weekly = [{"title": f"Weekly story {index}", "url": f"https://example.com/weekly/{index}"}
              for index in range(5)]
    responses.extend([[daily], weekly])
    articles = data.search_market_news("AAPL")
    assert [item["url"] for item in articles] == [daily["url"], *[item["url"] for item in weekly[:4]]]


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
