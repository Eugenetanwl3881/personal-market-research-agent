"""Deterministic news date formatting and freshness checks, without clock reads."""

from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import re


def _parse_timestamp(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        try:
            return parsedate_to_datetime(value)
        except (TypeError, ValueError, OverflowError):
            return None


def _display_date(value: date) -> str:
    return f"{value.strftime('%B')} {value.day}, {value.year}"


def _display_timestamp(value: datetime) -> str:
    zone = "UTC" if value.tzinfo is not None else "time zone unknown"
    return (f"{_display_date(value)} at {value.hour % 12 or 12}:"
            f"{value.minute:02d} {'AM' if value.hour < 12 else 'PM'} {zone}")


def news_date_metadata(published_timestamp: str | None, retrieved_at: str | None) -> dict:
    """Preserve uncertainty instead of guessing a time or time zone.

    Recent means within 24 hours or seven elapsed days of retrieval, inclusive.
    Provider dates may describe an update, not the original publication.
    """
    retrieval = _parse_timestamp(retrieved_at) if isinstance(retrieved_at, str) and retrieved_at.strip() else None
    if retrieval is not None and retrieval.tzinfo is not None:
        retrieval = retrieval.astimezone(timezone.utc)
    else:
        retrieval = None
    metadata = {
        "published_at": None,
        "published_timestamp_display": "Publication date unavailable",
        "retrieved_at": retrieved_at,
        "retrieved_at_display": _display_timestamp(retrieval) if retrieval else "Unavailable",
        "freshness_status": "unknown",
        "freshness_note": "Publication date unavailable; news freshness cannot be assessed.",
    }
    if not isinstance(published_timestamp, str) or not published_timestamp.strip():
        return metadata
    raw = published_timestamp.strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
        try:
            day = date.fromisoformat(raw)
        except ValueError:
            day = None
        if day is not None:
            return {**metadata, "published_timestamp_display": f"{_display_date(day)} (date only)",
                    "freshness_note": "Only a date was supplied; time and time zone are unknown, so freshness is uncertain."}
    published = _parse_timestamp(raw)
    if published is None:
        return {**metadata, "published_timestamp_display": "Publication date could not be parsed",
                "freshness_note": "The supplied publication date could not be parsed; freshness is uncertain."}
    if published.tzinfo is None:
        return {**metadata, "published_timestamp_display": _display_timestamp(published),
                "freshness_note": "Publication time zone is unknown; freshness cannot be assessed."}
    published = published.astimezone(timezone.utc)
    metadata.update(published_at=published.isoformat(), published_timestamp_display=_display_timestamp(published))
    if retrieval is None:
        return {**metadata, "freshness_note": "Retrieval time unavailable; freshness cannot be assessed."}
    age = retrieval - published
    if age < timedelta(0):
        status, note = "future_date", "The supplied publication time is later than retrieval; freshness is uncertain."
    elif age <= timedelta(days=1):
        status, note = "within_past_day", "Provider-estimated publication/update time is within the past 24 hours."
    elif age <= timedelta(days=7):
        status, note = "within_past_week", "Provider-estimated publication/update time is within the past seven days."
    else:
        status, note = "older_than_week", "The supplied publication/update time is older than the seven-day search horizon."
    return {**metadata, "freshness_status": status, "freshness_note": note}
