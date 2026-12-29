"""Conservative page-type checks for search results, without fetching URLs."""

import re
from urllib.parse import unquote, urlparse


# Only these explicit overview routes are excluded. Deeper article routes on the
# same publisher remain eligible; a publisher's domain alone is not a rejection.
_OVERVIEW_ROUTES = (
    ("finance.yahoo.com", ("quote",), {
        "financials", "balance-sheet", "cash-flow", "analysis", "profile",
        "history", "key-statistics", "holders", "options", "news", "chart",
        "community", "research", "sustainability",
    }),
    ("marketwatch.com", ("investing", "stock"), {
        "financials", "company-profile", "analystestimates", "charts", "options",
        "download-data", "news",
    }),
    ("nasdaq.com", ("market-activity", "stocks"), {
        "financials", "analyst-research", "earnings", "historical", "news-headlines",
        "dividend-history", "institutional-holdings", "real-time",
    }),
    ("cnbc.com", ("quotes",), set()),
    ("investing.com", ("equities",), {
        "historical-data", "financial-summary", "income-statement", "balance-sheet",
        "cash-flow", "company-profile", "ratios", "earnings", "news", "analysis",
        "technical", "advanced-chart",
    }),
)

_QUOTE_OVERVIEW_TITLE = re.compile(
    r".+\bstock price,?\s+news(?:,?\s+quote\s*(?:&|and)\s*history|\s*(?:&|and)\s*analysis)"
    r"(?:\s*[-|–—].*)?",
    flags=re.IGNORECASE,
)


def news_result_rejection_reason(result: dict) -> str | None:
    """Return a reason for a known unsuitable page, or None for a candidate.

    Passing these checks does not prove a page is an article, relevant, recent,
    or trustworthy. Missing publication dates alone are not grounds to reject.
    """
    url = result.get("url")
    if not isinstance(url, str):
        return "missing or invalid URL"
    try:
        parsed = urlparse(url.strip())
        host = (parsed.hostname or "").lower()
    except ValueError:
        return "missing or invalid URL"
    if parsed.scheme not in {"http", "https"} or not host:
        return "missing or invalid URL"

    title = result.get("title")
    content = result.get("content")
    if not any(isinstance(text, str) and text.strip() for text in (title, content)):
        return "no title or excerpt"

    parts = tuple(part.lower() for part in unquote(parsed.path).split("/") if part)
    if not parts:
        return "publisher home page"
    if parts in {("search",), ("search-results",), ("news",), ("markets",)}:
        return "search or news listing page"
    if (host == "tavily.com" or host.endswith(".tavily.com")) and parts[:2] == ("knowledge", "company"):
        return "company directory profile"

    for domain, prefix, sections in _OVERVIEW_ROUTES:
        if host != domain and not host.endswith("." + domain):
            continue
        # A route consists of the prefix, one stock symbol, and optionally one
        # known overview tab. Never reject arbitrary deeper paths by prefix.
        if parts[:len(prefix)] == prefix:
            tail = parts[len(prefix):]
            if len(tail) == 1 or (len(tail) == 2 and tail[1] in sections):
                return "stock quote or overview page"

    if isinstance(title, str) and _QUOTE_OVERVIEW_TITLE.fullmatch(" ".join(title.split())):
        return "stock quote overview title"
    return None


def filter_news_results(results: list[dict]) -> list[dict]:
    """Keep article candidates in provider order, without changing their data."""
    return [result for result in results if news_result_rejection_reason(result) is None]
