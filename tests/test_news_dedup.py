"""Duplicate detection with fixed records, without external services."""

import pytest

from market_research.news_dedup import deduplicate_news_results, news_url_key


def article(url="https://example.com/news/story", **changes):
    return {"url": url, "title": "Apple announces expanded services for business customers today",
            "content": "Apple announced expanded services.", "published_date": None, **changes}


@pytest.mark.parametrize("other", [
    "https://EXAMPLE.com/news/story?utm_source=email#summary",
    "https://www.example.com/news/story/?fbclid=123",
    "https://example.com:443/news/story?gclid=123&mc_eid=456",
])
def test_tracking_fragment_default_port_and_www_variants_share_identity(other):
    assert news_url_key(other) == news_url_key("https://example.com/news/story")


def test_functional_query_values_ports_and_path_case_are_preserved():
    base = "https://example.com/news/story"
    assert news_url_key(base + "?id=1&page=2") != news_url_key(base + "?id=2&page=2")
    assert news_url_key(base + "?page=2&id=1") == news_url_key(base + "?id=1&page=2")
    assert news_url_key(base + "?page=1") != news_url_key(base + "?page=2")
    assert news_url_key(base) != news_url_key("https://example.com:8443/news/story")
    assert news_url_key(base) != news_url_key("https://example.com/news/Story")


def test_regional_yahoo_article_copies_share_identity_without_rewriting_sources():
    first = article("https://ca.finance.yahoo.com/news/apple-results.html?utm_source=x")
    second = article("https://uk.finance.yahoo.com/news/apple-results.html#top")
    kept = deduplicate_news_results([first, second])
    assert kept == [first]
    assert kept[0] is first
    assert first["url"].startswith("https://ca.finance.yahoo.com/")


def test_unrelated_hosts_are_not_merged_by_url():
    assert news_url_key("https://example.com/story") != news_url_key("https://other.com/story")
    assert news_url_key("https://notfinance.yahoo.com/story") != news_url_key("https://finance.yahoo.com/story")


def test_normalized_substantial_headlines_match_across_publishers():
    first = article()
    second = article("https://other.com/story", title="APPLE announces expanded services for business customers today!")
    assert deduplicate_news_results([first, second]) == [first]


def test_short_generic_headlines_do_not_define_a_story():
    first = article(title="Apple news")
    second = article("https://other.com/story", title="Apple news")
    assert deduplicate_news_results([first, second]) == [first, second]


@pytest.mark.parametrize("field,left,right", [
    ("published_date", "2026-12-18", "2026-12-19"),
    ("published_date", "Fri, 18 Dec 2026 10:00:00 GMT", "Sat, 19 Dec 2026 10:00:00 GMT"),
    ("content", "Sales rose 12.50 percent", "Sales rose 50.12 percent"),
    ("content", "Apple will launch services", "Apple will not launch services"),
    ("title", "Apple earnings rose by 10 percent this quarter", "Apple earnings rose by 20 percent this quarter"),
])
def test_distinct_dates_numbers_and_negations_preserve_updates(field, left, right):
    first = article(**{field: left})
    second = article("https://other.com/story", **{field: right})
    assert deduplicate_news_results([first, second]) == [first, second]


def test_iso_and_rfc_dates_for_same_day_are_comparable():
    first = article(published_date="2026-12-18T10:00:00Z")
    second = article("https://other.com/story", published_date="Fri, 18 Dec 2026 10:00:00 GMT")
    assert deduplicate_news_results([first, second]) == [first]


def test_near_copy_with_related_but_different_headline_is_removed():
    content = (
        "Apple announced expanded services for business customers during a company event. "
        "The offering includes support for developers and enterprise teams across several regions. "
        "Company representatives described the rollout schedule and explained the available features. "
        "Customers can review the announcement for details about eligibility and availability."
    )
    first = article(content=content)
    second = article("https://other.com/story", content=content + " More details follow.",
                     title="Apple announces expanded services for business customers today update")
    assert deduplicate_news_results([first, second]) == [first]


def test_common_boilerplate_without_related_headlines_is_not_a_duplicate():
    content = "This website provides market news and information for investors. " * 10
    first = article(content=content, title="Apple expands services into new international markets")
    second = article("https://other.com/story", content=content, title="Microsoft appoints new head of cloud infrastructure")
    assert deduplicate_news_results([first, second]) == [first, second]


def test_similar_headlines_with_different_evidence_are_not_near_copies():
    first = article(content="Details about expanding customer services. " * 15)
    second = article("https://other.com/story", content="Independent reporting about layoffs and restructuring. " * 15,
                     title="Apple announces expanded services for business customers today update")
    assert deduplicate_news_results([first, second]) == [first, second]


def test_first_article_metadata_and_provider_order_are_preserved():
    first = article(source="Original", score=0.8)
    duplicate = article(first["url"] + "?utm_source=copy", source="Copy", score=0.9)
    distinct = article("https://other.com/story", title="Microsoft reports cloud earnings", content="Separate event")
    inputs = [first, duplicate, distinct]
    kept = deduplicate_news_results(inputs)
    assert kept == [first, distinct]
    assert kept[0] is first and kept[1] is distinct
    assert inputs == [first, duplicate, distinct]


def test_deduplication_is_repeatable_and_handles_empty_input():
    assert deduplicate_news_results([]) == []
    rows = [article(), article()]
    kept = deduplicate_news_results(rows)
    assert deduplicate_news_results(kept) == kept
