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
    ([], []), ([], [{"title": "Weekly news"}]),
    ([{"title": "Daily news"}], []),
    ([{"title": "Daily news"}], [{"title": "Weekly news"}, {"title": "Another story"}]),
])
def test_sparse_news_widens_only_time_window_and_preserves_daily_result(tavily_search, day_results, week_results):
    calls, responses = tavily_search
    responses.extend([day_results, week_results])
    articles = data.search_market_news("Microsoft MSFT Azure outage")
    assert len(calls) == 2
    assert calls[0]["time_range"] == "day"
    assert calls[1] == {**calls[0], "time_range": "week"}
    assert "Microsoft MSFT Azure outage" in calls[0]["query"]
    expected = week_results or day_results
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
