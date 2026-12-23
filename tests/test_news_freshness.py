"""News dates use a fixed retrieval instant; no clock or external services."""

from types import SimpleNamespace

import pytest

from market_research.news_freshness import news_date_metadata
from market_research.answer import prepare_news_evidence, write_market_answer


RETRIEVED = "2026-12-23T12:00:00+00:00"


@pytest.mark.parametrize("published,status", [
    ("2026-12-23T11:00:00Z", "within_past_day"),
    ("Wed, 23 Dec 2026 11:00:00 GMT", "within_past_day"),
    ("2026-12-23T19:00:00+08:00", "within_past_day"),
    ("2026-12-22T12:00:00Z", "within_past_day"),
    ("2026-12-22T11:59:59Z", "within_past_week"),
    ("2026-12-16T12:00:00Z", "within_past_week"),
    ("2026-12-16T11:59:59Z", "older_than_week"),
    ("2026-12-23T12:00:01Z", "future_date"),
    (None, "unknown"), ("", "unknown"), ("not a date", "unknown"),
    ("2026-02-30", "unknown"), ("2026-12-23", "unknown"),
    ("2026-12-23T11:00:00", "unknown"),
])
def test_freshness_classification(published, status):
    metadata = news_date_metadata(published, RETRIEVED)
    assert metadata["freshness_status"] == status
    assert metadata["retrieved_at"] == RETRIEVED
    assert metadata["freshness_note"]


def test_rfc_date_and_offset_date_normalize_to_readable_utc():
    rfc = news_date_metadata("Wed, 23 Dec 2026 11:00:00 GMT", RETRIEVED)
    offset = news_date_metadata("2026-12-23T19:00:00+08:00", RETRIEVED)
    assert rfc == offset
    assert rfc["published_at"] == "2026-12-23T11:00:00+00:00"
    assert rfc["published_timestamp_display"] == "December 23, 2026 at 11:00 AM UTC"
    assert rfc["retrieved_at_display"] == "December 23, 2026 at 12:00 PM UTC"


@pytest.mark.parametrize("published,note", [
    (None, "Publication date unavailable"),
    ("bad date", "could not be parsed"),
    ("2026-12-23", "Only a date was supplied"),
    ("2026-12-23T11:00:00", "time zone is unknown"),
])
def test_uncertain_dates_do_not_acquire_invented_utc_times(published, note):
    metadata = news_date_metadata(published, RETRIEVED)
    assert metadata["published_at"] is None
    assert note in metadata["freshness_note"]
    assert "UTC" not in metadata["published_timestamp_display"]


@pytest.mark.parametrize("retrieved", [None, "bad time", "2026-12-23T12:00:00"])
def test_missing_or_timezone_free_retrieval_time_does_not_invent_freshness(retrieved):
    metadata = news_date_metadata("2026-12-23T11:00:00Z", retrieved)
    assert metadata["freshness_status"] == "unknown"
    assert "Retrieval time unavailable" in metadata["freshness_note"]


def test_news_evidence_preserves_raw_date_and_computed_freshness():
    raw = "Wed, 23 Dec 2026 11:00:00 GMT"
    evidence = prepare_news_evidence([{
        "published_timestamp": raw, "retrieved_at": RETRIEVED, "content": "Article excerpt.",
        "freshness_status": "UNTRUSTED_PROVIDER_LABEL",
    }])[0]
    assert evidence["published_timestamp"] == raw
    assert evidence["retrieved_at"] == RETRIEVED
    assert evidence["freshness_status"] == "within_past_day"


def test_answer_and_stream_show_unknown_old_future_and_provider_date_limitations(monkeypatch):
    prompts = []

    class Model:
        def stream(self, prompt):
            prompts.append(prompt)
            yield SimpleNamespace(content="News summaries." if "<news_evidence>" in prompt else "See news below.")

    monkeypatch.setattr("market_research.answer.create_model", lambda: Model())
    dates = [None, "2026-12-23", "bad date", "2026-12-23T13:00:00Z", "2026-12-01T12:00:00Z"]
    articles = [{"title": f"Article {index}", "url": f"https://example.com/{index}",
                 "content": "Reported evidence.", "published_timestamp": published,
                 "retrieved_at": RETRIEVED} for index, published in enumerate(dates)]
    events = []
    answer = write_market_answer({"question": "Latest AAPL news?", "needs_news": True,
                                  "news_status": "ok", "news": articles}, stream_writer=events.append)
    assert "Publication date unavailable" in answer
    assert "December 23, 2026 (date only)" in answer
    assert "Publication date could not be parsed" in answer
    assert "Freshness: future date" in answer
    assert "Freshness: older than week" in answer
    assert "Retrieved: December 23, 2026 at 12:00 PM UTC" in answer
    assert "News dates are Tavily estimates" in answer
    assert "News item 1: Publication date unavailable" in answer
    assert "\"freshness_status\": \"unknown\"" in prompts[-1]
    assert "do not infer freshness" in prompts[-1]
    assert "".join(event["text"] for event in events).strip() == answer
