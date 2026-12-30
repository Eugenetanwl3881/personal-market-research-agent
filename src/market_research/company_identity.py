"""Provider-backed company identity and pure news-query preparation."""

from datetime import datetime, timezone
import re
from urllib.parse import urlsplit

import yfinance as yf

from .telemetry import telemetry_span


def _optional_text(value) -> str | None:
    return " ".join(value.split()) if isinstance(value, str) and value.strip() else None


def get_company_identity(ticker: str) -> dict:
    """Resolve a ticker through Yahoo Finance; do not infer missing names."""
    symbol = ticker.strip().upper()
    if not re.fullmatch(r"[A-Z][A-Z0-9.-]{0,14}", symbol):
        raise ValueError("A valid stock ticker is required for company identity lookup.")
    with telemetry_span(
        "company_identity_lookup",
        metadata={"provider": "Yahoo Finance", "ticker": symbol},
    ) as observation:
        try:
            info = yf.Ticker(symbol).get_info()
        except Exception as exc:
            raise RuntimeError(f"Unable to retrieve company identity for {symbol}.") from exc
        observation.update(metadata={"status": "success"})
    if not isinstance(info, dict):
        raise ValueError(f"No company identity found for {symbol}.")
    returned_symbol = _optional_text(info.get("symbol"))
    if returned_symbol and returned_symbol.upper() != symbol:
        raise ValueError(f"Company identity ticker does not match {symbol}.")
    name = _optional_text(info.get("longName")) or _optional_text(info.get("shortName"))
    if not name:
        raise ValueError(f"No company name found for {symbol}.")
    website = _optional_text(info.get("website"))
    try:
        parsed = urlsplit(website or "")
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            website = None
    except ValueError:
        website = None
    return {
        "ticker": symbol, "company_name": name,
        "short_name": _optional_text(info.get("shortName")), "website": website,
        "exchange": _optional_text(info.get("exchange")), "source": "Yahoo Finance",
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
    }


def company_search_name(identity: dict) -> str:
    """Remove trailing legal suffixes, preserving meaningful company words."""
    name = identity["company_name"]
    shortened = re.sub(
        r"(?:[\s,]+(?:incorporated|corporation|limited|inc|corp|ltd|plc|llc)\.?)+$",
        "", name, flags=re.I,
    ).strip()
    return shortened if len(shortened) >= 2 else name


def _collapse_adjacent_company_names(query: str, name: str) -> str:
    """Remove adjacent repetition of a resolved name or its leading words.

    For example, Palantir Palantir Technologies becomes Palantir Technologies.
    Do not deduplicate arbitrary words or change intervening topic wording.
    """
    words = name.split()
    for length in range(len(words), 0, -1):
        prefix = " ".join(words[:length])
        # A one-letter company initial is too ambiguous to treat as a prefix.
        if len(prefix) < 2:
            continue
        if length == 1 and prefix.casefold() in {"the", "united", "general", "international", "first", "new"}:
            continue
        repeated_before = r"(?<!\w)(?:" + re.escape(prefix) + r"\s+)+" + re.escape(name) + r"(?!\w)"
        repeated_after = r"(?<!\w)" + re.escape(name) + r"(?:\s+" + re.escape(prefix) + r")+(?!\w)"
        query = re.sub(repeated_before, lambda match: name, query, flags=re.I)
        query = re.sub(repeated_after, lambda match: name, query, flags=re.I)
    return query


def company_name_query(query: str, identities: list[dict]) -> str:
    """Replace resolved symbols with names, without dropping requested topics.

    No aliases or Boolean requirements are introduced. An unresolved symbol is
    left as supplied. Callers retain ticker identity separately from search text.
    """
    result = " ".join(query.split())
    for identity in identities:
        name = company_search_name(identity)
        # Replacing a provider-supplied full name avoids duplicate legal suffixes.
        full = re.compile(r"(?<!\w)" + re.escape(identity["company_name"].rstrip(".")) + r"\.?(?!\w)", re.I)
        result = full.sub(lambda match: name, result)
        already_named = re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", result, re.I) is not None
        if name.casefold() == identity["ticker"].casefold():
            if not already_named:
                result = f"{name} {result}"
            result = _collapse_adjacent_company_names(result, name)
            continue
        symbol = re.compile(
            r"(?:\b(?:NASDAQ|NYSE|AMEX)\s*:\s*|\$)?(?<![\w.-])"
            + re.escape(identity["ticker"]) + r"(?![\w.-])", re.I,
        )
        found = symbol.search(result) is not None

        def replace(match):
            nonlocal already_named
            if already_named:
                return ""
            already_named = True
            return name

        result = symbol.sub(replace, result)
        if not found and not already_named:
            result = f"{name} {result}"
        result = " ".join(result.split())
        result = _collapse_adjacent_company_names(result, name)
    return result
