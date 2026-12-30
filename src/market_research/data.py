from datetime import date, datetime, timedelta, timezone
from collections import Counter
from collections.abc import Callable
import os
import re
from urllib.parse import urlparse

import yfinance as yf
from dotenv import load_dotenv
from tavily import TavilyClient

from .news_filters import news_result_rejection_reason
from .news_dedup import deduplicate_news_results
from .news_freshness import news_date_metadata
from .news_ranking import QUERY_WEIGHT, RECENCY_WEIGHT, news_ranking_details, rank_news_results
from .company_identity import company_name_query, company_search_name, get_company_identity
from .telemetry import telemetry_span
from .logging_config import get_logger

load_dotenv()


logger = get_logger("data")


def format_timestamp(timestamp: str) -> str:
    """Convert an ISO timestamp into a concise, human-readable UTC/local timestamp."""
    parsed = datetime.fromisoformat(timestamp)
    timezone_name = parsed.tzname() or "UTC"
    hour = parsed.hour % 12 or 12
    meridiem = "AM" if parsed.hour < 12 else "PM"

    return (
        f"{parsed.strftime('%B')} {parsed.day}, {parsed.year} at "
        f"{hour}:{parsed.minute:02d} {meridiem} {timezone_name}"
    )


def format_trading_date(timestamp: str) -> str:
    """Format a daily-bar timestamp as a trading date without implying a time."""
    parsed = datetime.fromisoformat(timestamp)
    return parsed.strftime("%B") + f" {parsed.day}, {parsed.year}"


def publisher_from_url(url: str) -> str:
    """Return a readable publisher fallback from a source URL."""
    hostname = urlparse(url).netloc.lower().removeprefix("www.")
    return hostname or "Unknown publisher"


def classify_freshness(price_timestamp: str, retrieved_at: str) -> str:
    """Classify a closing price using elapsed weekdays, excluding weekends."""
    price_time = datetime.fromisoformat(price_timestamp)
    retrieval_time = datetime.fromisoformat(retrieved_at)

    if price_time.tzinfo is None:
        price_time = price_time.replace(tzinfo=timezone.utc)
    if retrieval_time.tzinfo is None:
        retrieval_time = retrieval_time.replace(tzinfo=timezone.utc)

    price_time_local = price_time.astimezone(retrieval_time.tzinfo)
    price_date = price_time_local.date()
    retrieval_date = retrieval_time.date()

    if price_date == retrieval_date:
        return "same_trading_day"

    elapsed_weekdays = sum(
        (price_date + timedelta(days=offset)).weekday() < 5
        for offset in range(1, (retrieval_date - price_date).days + 1)
    )

    if elapsed_weekdays <= 1:
        return "prior_trading_session"
    return "stale"


def get_stock_quote(ticker: str) -> dict:
    """Retrieve the latest available quote for a stock ticker."""
    symbol = ticker.strip().upper()

    if not symbol:
        raise ValueError("Ticker must not be empty.")

    stock = yf.Ticker(symbol)
    try:
        history = stock.history(period="5d")
    except Exception as exc:
        logger.warning("quote lookup failed ticker=%s error_type=%s", symbol, type(exc).__name__)
        raise RuntimeError(f"Unable to retrieve quote data for {symbol}.") from exc

    if history.empty or "Close" not in history:
        logger.warning("quote lookup returned no data ticker=%s", symbol)
        raise ValueError(f"No quote data found for ticker: {symbol}")

    latest_close = history["Close"].dropna()

    if latest_close.empty:
        logger.warning("quote lookup returned no closing price ticker=%s", symbol)
        raise ValueError(f"No closing price found for ticker: {symbol}")

    try:
        currency = stock.fast_info.get("currency", "USD")
    except Exception:
        currency = "USD"

    retrieved_at = datetime.now(timezone.utc).isoformat()
    price_timestamp = latest_close.index[-1].isoformat()

    quote = {
        "ticker": symbol,
        "price": float(latest_close.iloc[-1]),
        "currency": currency,
        "price_type": "latest_available_close",
        "price_timestamp": price_timestamp,
        "market_timestamp": price_timestamp,
        "price_timestamp_display": format_trading_date(price_timestamp),
        "trading_date": format_trading_date(price_timestamp),
        "retrieved_at": retrieved_at,
        "retrieved_at_display": format_timestamp(retrieved_at),
        "freshness_status": classify_freshness(price_timestamp, retrieved_at),
        "source": "Yahoo Finance",
    }
    logger.info(
        "quote lookup completed ticker=%s price_timestamp=%s freshness=%s",
        symbol,
        quote["price_timestamp"],
        quote["freshness_status"],
    )
    return quote


def build_market_news_query(query: str) -> str:
    """Keep the requested company/topic and add missing news-search intent."""
    search_query = " ".join(query.split())
    if not search_query:
        raise ValueError("News search query must not be empty.")
    if not re.search(r"\b(?:recent|latest)\b", search_query, flags=re.IGNORECASE):
        search_query += " recent"
    if not re.search(r"\bnews\b", search_query, flags=re.IGNORECASE):
        search_query += " company news"
    return search_query


def search_market_news(query: str, *, on_diagnostic: Callable[[dict], None] | None = None,
                       tickers: list[str] | None = None) -> list[dict]:
    """Search news from the past day, widening to a week for sparse results.

    Date windows are provider filters, not a guarantee that every returned page
    is a dated news article. Undated results remain eligible for later review.
    """
    search_query = build_market_news_query(query)

    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        logger.error("news search cannot start: TAVILY_API_KEY is not configured")
        raise ValueError("TAVILY_API_KEY is not configured.")

    identities = []
    for ticker in dict.fromkeys(symbol.strip().upper() for symbol in (tickers or [])):
        try:
            identity = get_company_identity(ticker)
        except Exception as exc:
            if on_diagnostic:
                on_diagnostic({"phase": "identity", "status": "unavailable", "ticker": ticker,
                               "error_type": type(exc).__name__})
        else:
            identities.append(identity)
            if on_diagnostic:
                on_diagnostic({"phase": "identity", "status": "success", "ticker": ticker,
                               "company_name": identity["company_name"], "search_name": company_search_name(identity)})
    ranking_query = company_name_query(query, identities)
    search_query = build_market_news_query(ranking_query)
    client = TavilyClient(api_key=api_key)
    search_options = {
        "query": search_query,
        "topic": "news",
        "search_depth": "basic",
        "max_results": 5,
        "include_published_date": True,
        "filter_by_published_date": False,
        "include_answer": False,
        "include_raw_content": False,
        "auto_parameters": False,
    }
    results = []
    reports = []
    for window in ("day", "week"):
        with telemetry_span(
            "tavily_search",
            metadata={"provider": "Tavily", "window": window},
        ) as observation:
            try:
                response = client.search(**search_options, time_range=window)
            except Exception as exc:
                logger.warning(
                    "news search failed window=%s error_type=%s",
                    window,
                    type(exc).__name__,
                )
                if on_diagnostic:
                    on_diagnostic({"phase": "window", "status": "error", "window": window,
                                   "query": search_query, "error_type": type(exc).__name__})
                raise
            raw = response.get("results", [])
            logger.info("news search returned window=%s result_count=%d", window, len(raw))
            observation.update(metadata={"status": "success", "returned": len(raw)})
        with telemetry_span(
            "news_filtering",
            metadata={"window": window, "input_count": len(raw)},
        ) as observation:
            candidates = []
            reasons = Counter()
            for result in raw:
                reason = news_result_rejection_reason(result)
                if reason is None:
                    candidates.append(result)
                else:
                    reasons[reason] += 1
            observation.update(metadata={
                "output_count": len(candidates),
                "filtered_out": sum(reasons.values()),
            })

        with telemetry_span(
            "news_deduplication",
            metadata={"window": window, "input_count": len(candidates)},
        ) as observation:
            unique = deduplicate_news_results(candidates)
            observation.update(metadata={
                "output_count": len(unique),
                "duplicates_removed": len(candidates) - len(unique),
            })

        # Deduplicate the whole pool before ranking and final selection.
        with telemetry_span(
            "news_pool_deduplication",
            metadata={
                "window": window,
                "existing_count": len(results),
                "new_count": len(unique),
            },
        ) as observation:
            combined = deduplicate_news_results([*results, *unique])
            observation.update(metadata={
                "output_count": len(combined),
                "duplicates_removed": len(results) + len(unique) - len(combined),
            })
        report = {
            "phase": "window", "status": "success", "window": window,
            "query": search_query, "returned": len(raw),
            "filtered_out": sum(reasons.values()), "filter_reasons": dict(reasons),
            "duplicates_removed": len(candidates) - len(unique), "unique": len(unique),
            "cross_window_duplicates_removed": len(results) + len(unique) - len(combined),
            "limit_removed": max(0, len(combined) - 5), "kept": min(5, len(combined)),
        }
        results = combined
        reports.append(report)
        if on_diagnostic:
            on_diagnostic(report)
        logger.info(
            "news search processed window=%s returned=%d filtered=%d duplicates=%d kept=%d",
            window,
            report["returned"],
            report["filtered_out"],
            report["duplicates_removed"],
            report["kept"],
        )
        if len(results) >= 2:
            break
    retrieved_at = datetime.now(timezone.utc).isoformat()
    with telemetry_span(
        "news_ranking",
        metadata={
            "candidate_count": len(results),
            "query_weight": QUERY_WEIGHT,
            "recency_weight": RECENCY_WEIGHT,
        },
    ) as observation:
        ranked = rank_news_results(results, ranking_query, retrieved_at)
        observation.update(metadata={
            "candidate_count": len(ranked),
            "selected_count": min(5, len(ranked)),
        })
    if on_diagnostic:
        on_diagnostic({
            "phase": "ranking", "status": "success", "query": ranking_query,
            "retrieved_at": retrieved_at, "candidate_count": len(ranked),
            "selection_limit": 5, "query_weight": QUERY_WEIGHT, "recency_weight": RECENCY_WEIGHT,
            "articles": [{"rank": index + 1, "title": article.get("title", ""),
                          "url": article.get("url", ""), "selected": index < 5,
                          **news_ranking_details(article, ranking_query, retrieved_at)}
                         for index, article in enumerate(ranked)],
        })
    results = ranked[:5]
    if on_diagnostic:
        on_diagnostic({
            "phase": "summary", "status": "success", "query": search_query,
            "returned": sum(report["returned"] for report in reports),
            "filtered_out": sum(report["filtered_out"] for report in reports),
            "duplicates_removed": sum(report["duplicates_removed"] + report["cross_window_duplicates_removed"]
                                      for report in reports),
            "limit_removed": sum(report["limit_removed"] for report in reports),
            "kept": len(results), "fallback_used": len(reports) > 1,
        })

    news = []
    for result in results:
        url = result.get("url", "")
        published_timestamp = result.get("published_date")
        news.append(
            {
                "title": result.get("title", ""),
                "publisher": result.get("source") or publisher_from_url(url),
                "published_timestamp": published_timestamp,
                **news_date_metadata(published_timestamp, retrieved_at),
                "url": url,
                "content": result.get("content", ""),
            }
        )

    return news
