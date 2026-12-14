from market_research.graph import (
    route_after_calculation,
    route_after_parse,
    write_partial_answer,
)
from market_research.agent_tools import route_after_tools


def test_parse_routes_missing_ticker_to_partial_answer():
    assert route_after_parse({"intent": "error", "ticker": []}) == "partial_answer"


def test_parse_routes_tickerless_context_request_to_retrieval():
    assert route_after_parse({
        "intent": "context",
        "ticker": [],
        "needs_context": True,
    }) == "retrieve_context"


def test_quote_failure_routes_to_partial_answer():
    assert route_after_tools({"quote": {}, "needs_news": True, "news_attempted": True}) == "partial_answer"


def test_successful_quote_can_continue_to_news():
    assert route_after_tools({
        "quote": {"AAPL": {"price": 100}},
        "needs_news": True,
        "shares": None,
    }) == "select_tools"


def test_quote_can_continue_to_reference_context():
    assert route_after_tools({
        "quote": {"AAPL": {"price": 100}},
        "needs_context": True,
        "needs_news": False,
        "shares": None,
    }) == "retrieve_context"


def test_news_without_results_can_still_answer():
    assert route_after_tools({"shares": None, "news_status": "no_results"}) == "write_answer"


def test_calculation_can_continue_to_reference_context():
    assert route_after_calculation({"needs_context": True}) == "retrieve_context"


def test_partial_answer_includes_available_quote_and_errors():
    answer = write_partial_answer({
        "quote": {"AAPL": {"price": 100, "currency": "USD"}},
        "errors": ["News service unavailable."],
    })

    assert "AAPL" in answer
    assert "News service unavailable." in answer
