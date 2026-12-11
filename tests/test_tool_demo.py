"""Exercise tool schemas and the message loop without external services."""

import json
import sys

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import ValidationError

from market_research import tool_demo, tools


def request(args=None, *, name="stock_quote", call_id="quote-1"):
    return AIMessage(content="", tool_calls=[{
        "name": name, "args": {"ticker": "AAPL"} if args is None else args,
        "id": call_id, "type": "tool_call",
    }])


class FakeModel:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.turns = []
        self.bound_tools = []

    def bind_tools(self, tool_list):
        self.bound_tools = tool_list
        return self

    def invoke(self, messages):
        self.turns.append(list(messages))
        return next(self.responses)


@pytest.fixture
def quote_provider(monkeypatch):
    calls = []

    def get_quote(ticker):
        calls.append(ticker)
        return {"ticker": ticker, "price": 123.45, "currency": "USD",
                "price_type": "latest_available_close", "trading_date": "2026-01-02",
                "source": "Test provider"}

    monkeypatch.setattr(tools, "get_stock_quote", get_quote)
    return calls


def test_tool_invocation_validates_and_normalizes_arguments(quote_provider):
    assert tools.stock_quote.invoke({"ticker": " aapl "})["ticker"] == "AAPL"
    assert tools.stock_quote.invoke({"ticker": "brk-b"})["ticker"] == "BRK-B"
    assert quote_provider == ["AAPL", "BRK-B"]
    schema = tools.stock_quote.args_schema.model_json_schema()
    assert schema["required"] == ["ticker"]
    assert schema["additionalProperties"] is False


@pytest.mark.parametrize("args", [{}, {"ticker": ""}, {"ticker": "AAPL; ls"},
                                   {"ticker": 123}, {"ticker": "AAPL", "url": "https://example.com"}])
def test_bad_tool_arguments_do_not_reach_provider(quote_provider, args):
    with pytest.raises(ValidationError):
        tools.stock_quote.invoke(args)
    assert quote_provider == []


def test_model_requests_tool_then_receives_matching_tool_message(quote_provider):
    model = FakeModel([request(), AIMessage(content="AAPL closed at 123.45 USD from Test provider.")])
    events = []
    result = tool_demo.run_quote_demo("What is AAPL's latest closing price?", model=model,
                                      on_event=events.append)
    assert model.bound_tools == [tools.stock_quote]
    assert quote_provider == ["AAPL"]
    assert result.tool_calls == 1
    assert result.answer == "AAPL closed at 123.45 USD from Test provider."
    assert isinstance(model.turns[0][0], SystemMessage)
    assert isinstance(model.turns[0][1], HumanMessage)
    assert [m.type for m in model.turns[1]] == ["system", "human", "ai", "tool"]
    message = model.turns[1][-1]
    assert isinstance(message, ToolMessage)
    assert message.tool_call_id == "quote-1"
    assert message.name == "stock_quote" and message.status == "success"
    assert json.loads(message.content)["quote"]["price"] == 123.45
    assert [e["type"] for e in events] == ["model_request", "tool_call", "tool_result", "model_request"]


@pytest.mark.parametrize("first", [request(name="execute_shell"), request({"ticker": ""})])
def test_rejected_calls_return_error_and_allow_model_to_correct(quote_provider, first):
    model = FakeModel([first, request(call_id="corrected"), AIMessage(content="Verified quote.")])
    result = tool_demo.run_quote_demo("AAPL price?", model=model)
    assert quote_provider == ["AAPL"]
    assert result.tool_calls == 2
    error = model.turns[1][-1]
    assert error.status == "error"
    assert json.loads(error.content)["status"] == "error"
    assert model.turns[2][-1].tool_call_id == "corrected"


def test_provider_failure_does_not_present_unverified_model_price(monkeypatch):
    def unavailable(ticker):
        raise RuntimeError("Quote provider unavailable")

    monkeypatch.setattr(tools, "get_stock_quote", unavailable)
    model = FakeModel([request(), AIMessage(content="AAPL is 999 USD.")])
    with pytest.raises(tool_demo.ToolDemoError, match="No quote was retrieved"):
        tool_demo.run_quote_demo("AAPL price?", model=model)
    assert json.loads(model.turns[1][-1].content)["error"] == "Quote provider unavailable"


def test_loop_stops_at_budget_before_executing_additional_calls(quote_provider):
    model = FakeModel([request(), request(call_id="quote-2")])
    with pytest.raises(tool_demo.ToolDemoError, match="budget of 1"):
        tool_demo.run_quote_demo("AAPL price?", model=model, max_tool_calls=1)
    assert quote_provider == ["AAPL"]
    assert len(model.turns) == 2


def test_oversized_batch_is_not_partially_executed(quote_provider):
    batch = request()
    batch.tool_calls.append({"name": "stock_quote", "args": {"ticker": "MSFT"},
                             "id": "quote-2", "type": "tool_call"})
    with pytest.raises(tool_demo.ToolDemoError, match="budget"):
        tool_demo.run_quote_demo("Compare quotes", model=FakeModel([batch]), max_tool_calls=1)
    assert quote_provider == []


@pytest.mark.parametrize("call_id", ["", "quote-1"])
def test_invalid_or_repeated_call_ids_stop_before_execution(quote_provider, call_id):
    responses = [request(call_id="")] if not call_id else [request(), request()]
    with pytest.raises(tool_demo.ToolDemoError, match="distinct nonempty IDs"):
        tool_demo.run_quote_demo("AAPL price?", model=FakeModel(responses))
    assert len(quote_provider) == (0 if not call_id else 1)


def test_malformed_provider_tool_arguments_stop_without_execution(quote_provider):
    response = AIMessage(content="", invalid_tool_calls=[{
        "name": "stock_quote", "args": "{broken", "id": "quote-1", "error": "Invalid JSON",
    }])
    with pytest.raises(tool_demo.ToolDemoError, match="malformed"):
        tool_demo.run_quote_demo("AAPL price?", model=FakeModel([response]))
    assert quote_provider == []


def test_missing_tool_request_is_not_treated_as_verified_success(quote_provider):
    with pytest.raises(tool_demo.ToolDemoError, match="no tool request"):
        tool_demo.run_quote_demo("AAPL price?", model=FakeModel([AIMessage(content="123 USD")]))
    assert quote_provider == []


@pytest.mark.parametrize("budget", [0, 6, True, 1.5])
def test_invalid_budget_is_rejected_before_model_creation(monkeypatch, budget):
    def forbidden():
        pytest.fail("Invalid arguments initialized model")

    monkeypatch.setattr(tool_demo, "create_model", forbidden)
    with pytest.raises(ValueError, match="max_tool_calls"):
        tool_demo.run_quote_demo("AAPL price?", max_tool_calls=budget)


def test_cli_inspection_needs_no_model_or_data(monkeypatch, capsys):
    def forbidden(*args):
        pytest.fail("Inspection called an external service")

    monkeypatch.setattr(tool_demo, "create_model", forbidden)
    monkeypatch.setattr(tools, "get_stock_quote", forbidden)
    monkeypatch.setattr(sys, "argv", ["tool_demo", "--inspect"])
    assert tool_demo.main() == 0
    assert json.loads(capsys.readouterr().out)["name"] == "stock_quote"


def test_cli_direct_invocation_skips_model(monkeypatch, capsys, quote_provider):
    monkeypatch.setattr(sys, "argv", ["tool_demo", "--invoke", "aapl"])
    assert tool_demo.main() == 0
    assert json.loads(capsys.readouterr().out)["ticker"] == "AAPL"
    assert quote_provider == ["AAPL"]


def test_cli_model_loop_prints_trace_and_answer(monkeypatch, capsys, quote_provider):
    model = FakeModel([request(), AIMessage(content="AAPL verified close: 123.45 USD.")])
    monkeypatch.setattr(tool_demo, "create_model", lambda: model)
    monkeypatch.setattr(sys, "argv", ["tool_demo", "AAPL price?"])
    assert tool_demo.main() == 0
    output = capsys.readouterr().out
    assert '"type": "tool_call"' in output
    assert '"type": "tool_result"' in output
    assert "Answer:\nAAPL verified close: 123.45 USD." in output


def test_cli_reports_provider_incompatibility_without_traceback(monkeypatch, capsys):
    class UnsupportedModel:
        def bind_tools(self, tools):
            raise NotImplementedError("Tool calling unavailable")

    monkeypatch.setattr(tool_demo, "create_model", lambda: UnsupportedModel())
    monkeypatch.setattr(sys, "argv", ["tool_demo", "AAPL price?"])
    with pytest.raises(SystemExit) as exc:
        tool_demo.main()
    assert exc.value.code == 1
    output = capsys.readouterr().err
    assert "Tool calling unavailable" in output
    assert "Traceback" not in output
