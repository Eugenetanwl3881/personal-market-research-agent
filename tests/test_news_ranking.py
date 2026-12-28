import pytest

from market_research.news_ranking import news_ranking_details, rank_news_results


NOW = "2026-12-23T12:00:00Z"


def article(title, content="", published=None):
    return {"title": title, "content": content, "published_date": published}


def test_topical_old_article_can_outrank_fresh_unrelated_article():
    topical = article("Apple earnings", "Apple earnings report", "2026-12-17T12:00:00Z")
    unrelated = article("Microsoft service launch", "Cloud availability", "2026-12-23T11:00:00Z")
    assert rank_news_results([unrelated, topical], "Apple earnings", NOW) == [topical, unrelated]


def test_title_coverage_has_more_weight_than_excerpt_coverage():
    title = article("Apple earnings", "Company report")
    excerpt = article("Company report", "Apple earnings")
    assert rank_news_results([excerpt, title], "Apple earnings", NOW) == [title, excerpt]
    assert news_ranking_details(title, "Apple earnings", NOW)["query_coverage"] == pytest.approx(2 / 3)


def test_freshness_orders_equally_topical_articles():
    newest = article("Apple earnings", "Apple earnings", "2026-12-23T11:00:00Z")
    older = article("Apple earnings", "Apple earnings", "2026-12-20T11:00:00Z")
    unknown = article("Apple earnings", "Apple earnings")
    assert rank_news_results([unknown, older, newest], "Apple earnings", NOW) == [newest, older, unknown]


@pytest.mark.parametrize("date", [None, "bad date", "2026-12-23", "2026-12-23T11:00:00", "2026-12-24T12:00:00Z", "2026-12-01T12:00:00Z"])
def test_uncertain_future_and_old_dates_receive_no_recency_boost(date):
    assert news_ranking_details(article("Apple", published=date), "Apple", NOW)["recency"] == 0


def test_stable_ties_preserve_record_identity_and_input_order():
    first, second = article("First article"), article("Second article")
    inputs = [first, second]
    ranked = rank_news_results(inputs, "Apple", NOW)
    assert ranked == inputs
    assert ranked[0] is first and inputs == [first, second]


def test_noise_terms_and_repeated_words_do_not_inflate_coverage():
    result = article("<b>Apple</b> earnings earnings", "Apple earnings")
    plain = news_ranking_details(result, "Apple earnings", NOW)
    expanded = news_ranking_details(result, "Latest company news about Apple earnings earnings", NOW)
    assert plain == expanded
    assert plain["query_coverage"] == 1
    assert plain["query_terms"] == ["apple", "earnings"]


def test_no_meaningful_terms_and_empty_pool_are_supported():
    assert news_ranking_details(article("Example"), "latest news", NOW)["query_coverage"] == 0
    assert rank_news_results([], "Apple", NOW) == []
