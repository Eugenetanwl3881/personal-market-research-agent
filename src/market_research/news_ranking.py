"""Deterministic news ordering; scores are preferences, not confidence values."""

from datetime import datetime
import html
import re
import unicodedata

from .news_freshness import news_date_metadata


QUERY_WEIGHT = 0.8
RECENCY_WEIGHT = 0.2
_QUERY_NOISE = frozenset({
    "a", "an", "the", "and", "or", "of", "for", "to", "in", "on", "at", "with",
    "what", "is", "are", "was", "were", "about", "give", "me", "show", "please",
    "latest", "recent", "news", "company", "companies", "stock", "stocks", "market",
})


def _terms(text: str) -> set[str]:
    text = re.sub(r"<[^>]*>", " ", html.unescape(text))
    text = unicodedata.normalize("NFKC", text).casefold()
    # Preserve stock symbols such as BRK-B, punctuation within them, and numbers.
    return set(re.findall(r"\w+(?:[.-]\w+)*", text))


def news_ranking_details(article: dict, query: str, retrieved_at: str) -> dict:
    """Compute query coverage and seven-day elapsed recency, both in [0, 1].

    Query coverage weights title coverage twice as much as excerpt coverage.
    Use exact normalized words; no company catalog, stemming, or synonym model.
    """
    terms = _terms(query) - _QUERY_NOISE
    title_matches = terms & _terms(article.get("title") or "")
    excerpt_matches = terms & _terms(article.get("content") or "")
    relevance = ((2 * len(title_matches) + len(excerpt_matches)) / (3 * len(terms))) if terms else 0.0
    dates = news_date_metadata(article.get("published_date"), retrieved_at)
    recency = 0.0
    if dates["freshness_status"] in {"within_past_day", "within_past_week"}:
        published = datetime.fromisoformat(dates["published_at"])
        retrieved = datetime.fromisoformat(retrieved_at.replace("Z", "+00:00"))
        age_seconds = (retrieved - published).total_seconds()
        recency = max(0.0, 1 - age_seconds / (7 * 24 * 60 * 60))
    return {
        "score": QUERY_WEIGHT * relevance + RECENCY_WEIGHT * recency,
        "query_coverage": relevance, "recency": recency,
        "query_terms": sorted(terms), "title_matches": sorted(title_matches),
        "excerpt_matches": sorted(excerpt_matches), "freshness_status": dates["freshness_status"],
    }


def rank_news_results(articles: list[dict], query: str, retrieved_at: str) -> list[dict]:
    """Keep original records and break equal-score ties by provider order."""
    return sorted(articles, key=lambda article: news_ranking_details(article, query, retrieved_at)["score"], reverse=True)
