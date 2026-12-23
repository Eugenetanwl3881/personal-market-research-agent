"""Conservative news duplicate detection; no model or network requests."""

from datetime import datetime
from email.utils import parsedate_to_datetime
import html
import re
import unicodedata
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit


_TRACKING_FIELDS = {"fbclid", "gclid", "dclid", "msclkid", "mc_cid", "mc_eid",
                    "igshid", "yclid", "chain_id", "global_content"}
_YAHOO_REGIONS = {"ca", "uk", "sg", "au", "hk", "in", "nz", "tw", "fr", "de", "es", "it"}


def news_url_key(url: str) -> str:
    """Normalize only for comparison; preserve functional query parameters."""
    parsed = urlsplit(url.strip())
    host = (parsed.hostname or "").lower().removeprefix("www.")
    if host in {f"{region}.finance.yahoo.com" for region in _YAHOO_REGIONS}:
        host = "finance.yahoo.com"
    port = parsed.port
    if port is not None and (parsed.scheme.lower(), port) not in {("http", 80), ("https", 443)}:
        host += f":{port}"
    query = [(key, value) for key, value in parse_qsl(parsed.query, keep_blank_values=True)
             if not key.lower().startswith("utm_") and key.lower() not in _TRACKING_FIELDS]
    # Schemes and path case are preserved. No redirects are followed.
    return urlunsplit((parsed.scheme.lower(), host, parsed.path.rstrip("/") or "/",
                       urlencode(sorted(query)), ""))


def _words(text: str) -> tuple[str, ...]:
    text = re.sub(r"<[^>]*>", " ", html.unescape(text))
    text = unicodedata.normalize("NFKC", text).casefold()
    return tuple(re.findall(r"\w+", text))


def _publication_day(result: dict) -> str | None:
    value = result.get("published_date")
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return datetime.fromisoformat(value.strip().replace("Z", "+00:00")).date().isoformat()
    except ValueError:
        try:
            return parsedate_to_datetime(value).date().isoformat()
        except (TypeError, ValueError, OverflowError):
            # Unknown formats stay distinct rather than silently losing a date.
            return value.strip()


def _jaccard(left: set, right: set) -> float:
    return len(left & right) / len(left | right) if left and right else 0.0


def _same_story(left: dict, right: dict) -> bool:
    left_day, right_day = _publication_day(left), _publication_day(right)
    if left_day and right_day and left_day != right_day:
        return False
    left_title = _words(left.get("title") or "")
    right_title = _words(right.get("title") or "")
    left_text = _words(left.get("content") or "")
    right_text = _words(right.get("content") or "")
    # Do not collapse follow-up reports with changed figures or negations.
    for field in ("title", "content"):
        numbers = [set(re.findall(r"\d+(?:[.,]\d+)*%?", result.get(field) or ""))
                   for result in (left, right)]
        if numbers[0] != numbers[1]:
            return False
    for words in ((left_title, right_title), (left_text, right_text)):
        negations = [set(tokens) & {"not", "no", "never", "without"} for tokens in words]
        if negations[0] != negations[1]:
            return False
    # Avoid treating short generic headings such as "Apple news" as identity.
    if len(left_title) >= 6 and left_title == right_title:
        return True
    # Near-copy excerpts need substantial text AND strongly related headlines.
    if min(len(left_text), len(right_text)) < 40:
        return False
    if _jaccard(set(left_title), set(right_title)) < 0.8:
        return False
    shingles = [{tokens[index:index + 5] for index in range(len(tokens) - 4)}
                for tokens in (left_text, right_text)]
    return _jaccard(*shingles) >= 0.9


def deduplicate_news_results(results: list[dict]) -> list[dict]:
    """Keep the first candidate for a URL or likely story; retain original data.

    Run after page filtering. Heuristics can miss syndicated paraphrases or merge
    same-day coverage of the same event; they are not semantic equivalence proofs.
    """
    unique = []
    urls = set()
    for result in results:
        try:
            key = news_url_key(result["url"])
        except (KeyError, TypeError, ValueError):
            # Filtering normally removes malformed URLs; an invalid identity is
            # never a shared key that collapses unrelated records.
            key = None
        if key is not None and key in urls:
            continue
        if key is not None:
            urls.add(key)
        if not any(_same_story(result, previous) for previous in unique):
            unique.append(result)
    return unique
