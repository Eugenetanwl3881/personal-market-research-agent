from types import SimpleNamespace

import pytest

from market_research import company_identity as identity
from market_research.news_ranking import rank_news_results


def profile(ticker="AAPL", name="Apple Inc."):
    return {"ticker": ticker, "company_name": name}


def test_lookup_reads_provider_fields_and_normalizes_input(monkeypatch):
    requested = []

    def ticker(symbol):
        requested.append(symbol)
        return SimpleNamespace(get_info=lambda: {
            "symbol": "AAPL", "longName": " Apple  Inc. ", "shortName": "Apple",
            "website": "https://www.apple.com", "exchange": "NMS", "unneeded": "drop",
        })

    monkeypatch.setattr(identity.yf, "Ticker", ticker)
    result = identity.get_company_identity(" aapl ")
    assert requested == ["AAPL"]
    assert result["company_name"] == "Apple Inc."
    assert result["short_name"] == "Apple"
    assert result["website"] == "https://www.apple.com"
    assert result["exchange"] == "NMS"
    assert result["source"] == "Yahoo Finance" and result["retrieved_at"]
    assert "unneeded" not in result


def test_missing_long_name_can_use_provider_short_name(monkeypatch):
    monkeypatch.setattr(identity.yf, "Ticker", lambda ticker: SimpleNamespace(get_info=lambda: {"shortName": "Acme Robotics"}))
    assert identity.get_company_identity("QZX")["company_name"] == "Acme Robotics"


@pytest.mark.parametrize("info", [{}, {"longName": "  "}, None, {"symbol": "MSFT", "longName": "Microsoft Corporation"}])
def test_missing_identity_or_wrong_symbol_does_not_create_a_guessed_name(monkeypatch, info):
    monkeypatch.setattr(identity.yf, "Ticker", lambda ticker: SimpleNamespace(get_info=lambda: info))
    with pytest.raises(ValueError):
        identity.get_company_identity("AAPL")


def test_provider_failure_has_a_clear_error(monkeypatch):
    def fail():
        raise TimeoutError("Provider unavailable")
    monkeypatch.setattr(identity.yf, "Ticker", lambda ticker: SimpleNamespace(get_info=fail))
    with pytest.raises(RuntimeError, match="Unable to retrieve company identity for AAPL"):
        identity.get_company_identity("AAPL")


@pytest.mark.parametrize("symbol", ["", " ", "AAPL/invalid", "AAPL?key=value"])
def test_invalid_tickers_never_reach_provider(monkeypatch, symbol):
    def forbidden(ticker):
        raise AssertionError("Invalid input reached Yahoo")
    monkeypatch.setattr(identity.yf, "Ticker", forbidden)
    with pytest.raises(ValueError, match="valid stock ticker"):
        identity.get_company_identity(symbol)


@pytest.mark.parametrize("website", ["javascript:bad", "https://[broken", "missing-scheme"])
def test_unusable_website_is_optional(monkeypatch, website):
    monkeypatch.setattr(identity.yf, "Ticker", lambda ticker: SimpleNamespace(get_info=lambda: {"longName": "Apple Inc.", "website": website}))
    assert identity.get_company_identity("AAPL")["website"] is None


@pytest.mark.parametrize("query,expected", [
    ("AAPL earnings", "Apple earnings"),
    ("Apple AAPL earnings", "Apple earnings"),
    ("Apple Inc. AAPL earnings", "Apple earnings"),
    ("Apple Inc AAPL earnings", "Apple earnings"),
    ("NASDAQ:AAPL earnings", "Apple earnings"),
    ("$AAPL revenue", "Apple revenue"),
    ("iPhone launch news", "Apple iPhone launch news"),
    ("AAPL AAPL earnings", "Apple earnings"),
])
def test_company_names_replace_symbols_without_losing_topics(query, expected):
    assert identity.company_name_query(query, [profile()]) == expected


def test_multiple_and_previously_unknown_issuers_need_no_catalog_entry():
    profiles = [profile(), profile("QZX", "Acme Robotics Corporation")]
    assert identity.company_name_query("AAPL and QZX earnings", profiles) == "Apple and Acme Robotics earnings"
    assert identity.company_name_query("QZX and MSFT earnings", [profiles[1]]) == "Acme Robotics and MSFT earnings"


def test_identity_name_equal_to_ticker_does_not_erase_query():
    assert identity.company_name_query("META earnings", [profile("META", "Meta")]) == "Meta earnings"


def test_no_identity_preserves_original_terms_and_no_substring_replacement():
    assert identity.company_name_query("  AAPL   earnings ", []) == "AAPL earnings"
    assert identity.company_name_query("AAPLX earnings", [profile()]) == "Apple AAPLX earnings"


@pytest.mark.parametrize("query", [
    "Palantir PLTR news", "PLTR Palantir news",
    "Palantir Technologies PLTR news", "Palantir Palantir Technologies news",
    "Palantir Palantir PLTR news",
])
def test_adjacent_resolved_name_prefixes_are_not_repeated(query):
    result = identity.company_name_query(query, [profile("PLTR", "Palantir Technologies Inc.")])
    assert result == "Palantir Technologies news"
    assert identity.company_name_query(result, [profile("PLTR", "Palantir Technologies Inc.")]) == result


def test_company_prefix_deduplication_is_generic_and_preserves_topic_words():
    profiles = [profile("QZX", "Acme Robotics Corporation"), profile("MSFT", "Microsoft Corporation")]
    result = identity.company_name_query("Acme QZX Microsoft MSFT earnings earnings", profiles)
    assert result == "Acme Robotics Microsoft earnings earnings"
    result = identity.company_name_query("United States UPS earnings", [profile("UPS", "United Parcel Service Inc.")])
    assert "United States" in result and "United Parcel Service" in result
    result = identity.company_name_query("UPS United States earnings", [profile("UPS", "United Parcel Service Inc.")])
    assert result == "United Parcel Service United States earnings"


def test_name_based_query_improves_frozen_aapl_collision_order_without_alias_catalog():
    rows = [
        {"title": "AAPL Consulting Engineers LLC reports earnings", "content": "AAPL business plans"},
        {"title": "Apple announces new services", "content": "Apple Inc. outlined the launch"},
    ]
    now = "2026-12-23T12:00:00Z"
    assert rank_news_results(rows, "AAPL", now)[0] is rows[0]
    query = identity.company_name_query("AAPL", [profile()])
    assert rank_news_results(rows, query, now)[0] is rows[1]
