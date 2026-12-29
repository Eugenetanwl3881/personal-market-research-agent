"""Page-type regression cases; no live search or model calls."""

import pytest

from market_research.news_filters import filter_news_results, news_result_rejection_reason


@pytest.mark.parametrize("url", [
    "https://ca.finance.yahoo.com/quote/AAPL",
    "https://uk.finance.yahoo.com/quote/AAPL/financials/",
    "https://uk.finance.yahoo.com/quote/AAPL/analysis?tracking=1",
    "https://finance.yahoo.com/quote/AAPL?chain_id=tracking",
    "https://finance.yahoo.com/quote/AAPL/news",
    "https://finance.yahoo.com/quote/BRK-B/history",
    "https://finance.yahoo.com/%71uote/AAPL/financials",
    "https://www.marketwatch.com/investing/stock/aapl",
    "https://www.marketwatch.com/investing/stock/aapl/financials",
    "https://www.nasdaq.com/market-activity/stocks/aapl/analyst-research",
    "https://www.cnbc.com/quotes/AAPL/",
    "https://example.com/", "https://example.com/search?q=AAPL",
    "https://example.com/news/", "https://example.com/markets",
])
def test_known_landing_pages_are_rejected(url):
    assert news_result_rejection_reason({"title": "Overview", "url": url}) is not None


@pytest.mark.parametrize("url", [
    "https://finance.yahoo.com/news/apple-announces-results-123.html",
    "https://ca.finance.yahoo.com/news/apple-stock-rises.html",
    "https://finance.yahoo.com/markets/stocks/articles/apple-results.html",
    "https://finance.yahoo.com/quote/AAPL/news/earnings-announcement.html",
    "https://www.marketwatch.com/story/apple-stock-price-rises",
    "https://www.nasdaq.com/articles/apple-income-statement-explained",
    "https://www.cnbc.com/2026/12/18/apple-earnings.html",
    "https://investor.apple.com/news/earnings-release",
    "https://example.com/analysis/apple-earnings-outlook",
    "https://notfinance.yahoo.com/news/apple-announcement",
])
def test_article_candidates_are_kept_even_without_dates(url):
    result = {"title": "Apple stock price rises after earnings", "url": url}
    assert news_result_rejection_reason(result) is None


@pytest.mark.parametrize("url", [None, "", "not-a-url", "javascript:alert(1)", "https://[broken"])
def test_missing_or_invalid_links_are_rejected(url):
    assert news_result_rejection_reason({"title": "Story", "url": url}) == "missing or invalid URL"


def test_quote_overview_title_can_identify_an_unrecognized_route():
    result = {"url": "https://example.com/company/aapl", "title":
              "Apple Inc. (AAPL) Stock Price, News, Quote & History - Example"}
    assert news_result_rejection_reason(result) == "stock quote overview title"


@pytest.mark.parametrize("url", [
    "https://www.marketbeat.com/instant-alerts/palantir-technologies-nasdaqpltr-raised-to-strong-buy-at-truist-financial-2026-01-08",
    "https://www.marketbeat.com/instant-alerts/palantir-technologies-nasdaqpltr-stock-rating-upgraded-by-deutsche-bank-aktiengesellschaft-2025-08-05",
    "https://www.marketbeat.com/instant-alerts/palantir-technologies-nasdaqpltr-stock-price-down-72-heres-why-2026-04-23",
])
def test_article_shaped_urls_with_generic_overview_titles_are_rejected(url):
    result = {"title": "Palantir Technologies (PLTR) Stock Price, News & Analysis", "url": url}
    assert news_result_rejection_reason(result) == "stock quote overview title"


@pytest.mark.parametrize("url", [
    "https://br.investing.com/equities/palantir-technologies-inc",
    "https://www.investing.com/equities/palantir-technologies-inc?utm_source=x",
    "https://br.investing.com/equities/palantir-technologies-inc/financial-summary",
])
def test_investing_localized_quote_pages_are_rejected_by_route(url):
    result = {"title": "PLTR - Ações Palantir Tech A | Cotação Hoje - Investing.com", "url": url}
    assert news_result_rejection_reason(result) == "stock quote or overview page"


@pytest.mark.parametrize("title,url", [
    ("Palantir upgraded to strong buy at Truist", "https://www.marketbeat.com/instant-alerts/palantir-upgraded-2026-12-29/"),
    ("Palantir stock price rises after earnings", "https://www.investing.com/news/stock-market-news/palantir-earnings-12345"),
    ("Palantir shares priced for sustained AI growth, contract slowdown poses risk — GazeWire", "https://gazewire.com/technology-innovation/ai-and-automation/palantir-shares-priced-for-growth"),
])
def test_actual_article_headlines_on_same_publishers_remain_eligible(title, url):
    assert news_result_rejection_reason({"title": title, "url": url}) is None


def test_page_without_title_or_excerpt_is_rejected():
    assert news_result_rejection_reason({"url": "https://example.com/article", "title": "  "}) == "no title or excerpt"


@pytest.mark.parametrize("profile", ["eL7xXx9SgNQa", "t1DUD9cPqk0u", "X6TVDCJuMZBn", "any-new-company"])
def test_tavily_company_profiles_are_not_news_articles(profile):
    result = {"title": "AAPL", "url": f"https://tavily.com/knowledge/company/{profile}",
              "content": "Company directory information"}
    assert news_result_rejection_reason(result) == "company directory profile"


def test_tavily_publisher_is_not_blocked_wholesale():
    result = {"title": "Tavily announces a product update", "url": "https://tavily.com/blog/product-update"}
    assert news_result_rejection_reason(result) is None


def test_filter_preserves_order_metadata_and_original_records():
    first = {"title": "Article one", "url": "https://example.com/first", "published_date": None}
    second = {"title": "Article two", "url": "https://example.com/second", "content": "Evidence"}
    rejected = {"title": "Overview", "url": "https://finance.yahoo.com/quote/AAPL"}
    results = [first, rejected, second]
    filtered = filter_news_results(results)
    assert filtered == [first, second]
    assert filtered[0] is first and filtered[1] is second
    assert results == [first, rejected, second]
