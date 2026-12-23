"""Exercise the production graph's tool boundaries without external requests."""

import json

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from market_research import agent_tools, tools


def state(**changes):
    return {"question": "AAPL price and news?", "ticker": ["AAPL"],
            "needs_quote": True, "needs_news": True, "quote": {}, "news": [],
            "quote_attempted": [], "news_attempted": False, "errors": [], **changes}


def call(name="stock_quote", args=None, key="quote-1"):
    return {"name": name, "args": {"ticker": "AAPL"} if args is None else args,
            "id": key, "type": "tool_call"}


class Model:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.allowed = []
        self.messages = []

    def bind_tools(self, tool_list):
        self.allowed.append([tool.name for tool in tool_list])
        return self

    def invoke(self, messages):
        self.messages.append(list(messages))
        return next(self.responses)


@pytest.fixture
def providers(monkeypatch):
    calls = []

    def quote(ticker):
        calls.append(("quote", ticker))
        return {"ticker": ticker, "price": 100.0, "currency": "USD"}

    def news(query, **kwargs):
        calls.append(("news", query))
        return [{"title": "Headline", "url": "https://example.com/news", "content": "Evidence"}]

    monkeypatch.setattr(tools, "get_stock_quote", quote)
    monkeypatch.setattr(tools, "search_market_news", news)
    return calls


def select(current, model):
    return {**current, **agent_tools.select_market_tools(current, lambda: model)}


def execute(current, events=None):
    return {**current, **agent_tools.execute_market_tools(current, (events if events is not None else []).append)}


def test_two_turn_selection_only_exposes_pending_tools_and_preserves_messages(providers):
    model = Model([AIMessage(content="", tool_calls=[call()]),
                   AIMessage(content="", tool_calls=[call("market_news", {"query": "Apple"}, "news-1")])])
    current = execute(select(state(), model))
    assert agent_tools.route_after_tools(current) == "select_tools"
    current = execute(select(current, model))
    assert model.allowed == [["stock_quote", "market_news"], ["market_news"]]
    assert any(isinstance(m, ToolMessage) and m.tool_call_id == "quote-1" for m in model.messages[1])
    assert current["quote"]["AAPL"]["price"] == 100
    assert current["news"][0]["content"] == "Evidence"
    assert "excerpt" not in current["news"][0]  # Existing answer pipeline uses content.
    assert current["news_status"] == "ok"
    assert current["tool_call_count"] == 2
    assert agent_tools.route_after_tools(current) == "write_answer"


@pytest.mark.parametrize("tool_request", [call("share_cost", {"price": 1, "shares": 2}),
                                     call(args={"ticker": "MSFT"}), call(args={"ticker": ""})])
def test_unknown_unrequested_or_invalid_calls_never_access_providers(providers, tool_request):
    model = Model([AIMessage(content="", tool_calls=[tool_request])])
    current = execute(select(state(), model))
    assert providers == []
    assert current["tool_messages"][-1].status == "error"
    assert current["quote_attempted"] == []


def test_duplicate_calls_are_rejected_and_count_against_budget(providers):
    model = Model([AIMessage(content="", tool_calls=[call(), call(key="quote-2")])])
    current = execute(select(state(needs_news=False), model))
    assert providers == [("quote", "AAPL")]
    assert current["tool_call_count"] == 2
    assert "already attempted" in current["errors"][0]


@pytest.mark.parametrize("price", [None, 0, -1, True, float("nan"), float("inf")])
def test_invalid_quote_data_never_reaches_calculation(monkeypatch, price):
    monkeypatch.setattr(tools, "get_stock_quote", lambda ticker: {"ticker": ticker, "price": price})
    model = Model([AIMessage(content="", tool_calls=[call()])])
    current = execute(select(state(needs_news=False, shares=2), model))
    assert current["quote"] == {}
    assert current["quote_attempted"] == ["AAPL"]
    assert agent_tools.route_after_tools(current) == "partial_answer"


def test_empty_news_completes_without_retry_and_does_not_require_quote(monkeypatch):
    monkeypatch.setattr(tools, "search_market_news", lambda query, **kwargs: [])
    model = Model([AIMessage(content="", tool_calls=[call("market_news", {"query": "Apple"}, "news-1")])])
    current = execute(select(state(needs_quote=False), model))
    assert model.allowed == [["market_news"]]
    assert current["news_status"] == "no_results"
    assert agent_tools.route_after_tools(current) == "write_answer"


def test_failed_selection_keeps_quote_and_continues_calculation_and_context():
    def unavailable():
        raise RuntimeError("Model unavailable")

    current = state(quote={"AAPL": {"price": 100}}, quote_attempted=["AAPL"],
                    shares=2, needs_context=True)
    current.update(agent_tools.select_market_tools(current, unavailable))
    assert current["tool_halted"]
    assert current["news_status"] == "error"
    assert agent_tools.route_after_tools(current) == "calculate_cost"
    assert "Model unavailable" in current["errors"][0]


def test_model_prose_is_not_accepted_as_quote_data(providers):
    current = select(state(), Model([AIMessage(content="AAPL costs $999.")]))
    assert current["tool_halted"]
    assert not current["quote"] and providers == []
    assert agent_tools.route_after_tools(current) == "partial_answer"


def test_round_limit_stops_invalid_tool_loop(providers):
    model = Model([AIMessage(content="", tool_calls=[call("unknown", {}, f"id-{i}")]) for i in range(3)])
    current = state()
    for _ in range(3):
        current = execute(select(current, model))
    current = select(current, model)
    assert current["tool_halted"] and len(model.messages) == 3
    assert current["tool_call_count"] == 3 and providers == []
    assert "budget" in current["errors"][-3]


def test_oversized_batch_and_reused_ids_halt_before_any_execution(providers):
    model = Model([AIMessage(content="", tool_calls=[call(key=f"id-{i}") for i in range(9)])])
    current = select(state(), model)
    assert current["tool_halted"] and providers == []
    reused = state(tool_messages=[ToolMessage(content=json.dumps({}), tool_call_id="quote-1")])
    current = select(reused, Model([AIMessage(content="", tool_calls=[call()])]))
    assert current["tool_halted"] and providers == []


def test_malformed_provider_arguments_halt_cleanly(providers):
    message = AIMessage(content="", invalid_tool_calls=[{
        "name": "stock_quote", "id": "bad", "args": "{broken", "error": "Invalid JSON",
    }])
    current = select(state(), Model([message]))
    assert current["tool_halted"] and providers == []
