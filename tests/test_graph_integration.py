import market_research.graph as graph_module
import market_research.tools as tools_module
from langchain_core.messages import AIMessage
from langchain_core.documents import Document


def configure_graph_dependencies(monkeypatch, parsed_request, answer="Mock final answer"):
    """Replace external dependencies while preserving the real graph and routing."""
    class ToolModel:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            calls = []
            if parsed_request.get("needs_quote"):
                for ticker in parsed_request["ticker"]:
                    calls.append({"name": "stock_quote", "args": {"ticker": ticker},
                                  "id": f"quote-{ticker}", "type": "tool_call"})
            if parsed_request.get("needs_news"):
                calls.append({"name": "market_news",
                              "args": {"query": " ".join(parsed_request["ticker"]) + " latest market news"},
                              "id": "news-1", "type": "tool_call"})
            return AIMessage(content="", tool_calls=calls)

    monkeypatch.setattr(graph_module, "create_model", lambda: ToolModel())
    monkeypatch.setattr(
        graph_module,
        "parse_market_request",
        lambda question, model: parsed_request,
    )
    monkeypatch.setattr(
        graph_module,
        "write_market_answer",
        lambda state, stream_writer=None: answer,
    )


def quote(ticker):
    return {
        "ticker": ticker,
        "price": 100.0,
        "currency": "USD",
        "price_type": "latest_available_close",
        "trading_date": "August 28, 2026",
        "retrieved_at_display": "August 30, 2026 at 11:00 AM UTC",
        "freshness_status": "prior_trading_session",
        "source": "Yahoo Finance",
    }


def test_valid_quote_news_and_calculation(monkeypatch):
    configure_graph_dependencies(monkeypatch, {
        "intent": "quote_and_cost",
        "ticker": ["AAPL"],
        "shares": 15,
        "needs_quote": True,
        "needs_news": True,
    })
    monkeypatch.setattr(tools_module, "get_stock_quote", quote)
    monkeypatch.setattr(tools_module, "search_market_news", lambda query, **kwargs: [{"title": "News"}])

    result = graph_module.build_graph().invoke({"question": "AAPL with 15 shares and news"})

    assert result["quote"]["AAPL"]["price"] == 100.0
    assert result["news_status"] == "ok"
    assert result["calculation"] == "AAPL: 15 shares × $100.00 = $1500.00"
    assert result["final_answer"] == "Mock final answer"


def test_valid_quote_with_no_news_still_returns_calculation(monkeypatch):
    configure_graph_dependencies(monkeypatch, {
        "intent": "quote_and_cost",
        "ticker": ["AAPL"],
        "shares": 15,
        "needs_quote": True,
        "needs_news": True,
    })
    monkeypatch.setattr(tools_module, "get_stock_quote", quote)
    monkeypatch.setattr(tools_module, "search_market_news", lambda query, **kwargs: [])

    result = graph_module.build_graph().invoke({"question": "AAPL with 15 shares and news"})

    assert result["news"] == []
    assert result["news_status"] == "no_results"
    assert "AAPL: 15 shares" in result["calculation"]
    assert result["final_answer"] == "Mock final answer"


def test_invalid_ticker_returns_partial_answer(monkeypatch):
    configure_graph_dependencies(monkeypatch, {
        "intent": "quote",
        "ticker": ["INVALID"],
        "shares": None,
        "needs_quote": True,
        "needs_news": False,
    })
    monkeypatch.setattr(
        tools_module,
        "get_stock_quote",
        lambda ticker: (_ for _ in ()).throw(ValueError("No quote data found.")),
    )

    result = graph_module.build_graph().invoke({"question": "What is the price of INVALID?"})

    assert result["quote"] == {}
    assert "Could not retrieve quote for INVALID" in result["errors"][0]
    assert "could not complete" in result["final_answer"].lower()
    assert result["steps"][-1] == "write_partial_answer completed"


def test_quote_api_failure_returns_partial_answer(monkeypatch):
    configure_graph_dependencies(monkeypatch, {
        "intent": "quote",
        "ticker": ["AAPL"],
        "shares": None,
        "needs_quote": True,
        "needs_news": False,
    })
    monkeypatch.setattr(
        tools_module,
        "get_stock_quote",
        lambda ticker: (_ for _ in ()).throw(RuntimeError("Quote service unavailable.")),
    )

    result = graph_module.build_graph().invoke({"question": "What is the price of AAPL?"})

    assert "Quote service unavailable." in result["errors"][0]
    assert result["steps"][-1] == "write_partial_answer completed"


def test_news_api_failure_preserves_quote_and_calculation(monkeypatch):
    configure_graph_dependencies(monkeypatch, {
        "intent": "quote_and_cost",
        "ticker": ["AAPL"],
        "shares": 15,
        "needs_quote": True,
        "needs_news": True,
    })
    monkeypatch.setattr(tools_module, "get_stock_quote", quote)
    monkeypatch.setattr(
        tools_module,
        "search_market_news",
        lambda query, **kwargs: (_ for _ in ()).throw(RuntimeError("Tavily unavailable.")),
    )

    result = graph_module.build_graph().invoke({"question": "AAPL with 15 shares and news"})

    assert result["news_status"] == "error"
    assert result["quote"]["AAPL"]["price"] == 100.0
    assert "AAPL: 15 shares" in result["calculation"]
    assert result["final_answer"] == "Mock final answer"


def test_missing_share_quantity_skips_calculation(monkeypatch):
    configure_graph_dependencies(monkeypatch, {
        "intent": "quote",
        "ticker": ["AAPL"],
        "shares": None,
        "needs_quote": True,
        "needs_news": False,
    })
    monkeypatch.setattr(tools_module, "get_stock_quote", quote)

    result = graph_module.build_graph().invoke({"question": "What is AAPL?"})

    assert "calculate_cost completed" not in result["steps"]
    assert "calculation" not in result


def test_multiple_tickers_return_multiple_quotes(monkeypatch):
    configure_graph_dependencies(monkeypatch, {
        "intent": "comparison",
        "ticker": ["AAPL", "MSFT"],
        "shares": None,
        "needs_quote": True,
        "needs_news": False,
    })
    monkeypatch.setattr(tools_module, "get_stock_quote", quote)

    result = graph_module.build_graph().invoke({"question": "Compare AAPL and MSFT prices."})

    assert set(result["quote"]) == {"AAPL", "MSFT"}


def test_reference_context_is_retrieved_before_answer(monkeypatch):
    configure_graph_dependencies(monkeypatch, {
        "intent": "quote",
        "ticker": ["AAPL"],
        "shares": None,
        "needs_quote": True,
        "needs_news": False,
        "needs_context": True,
    })
    monkeypatch.setattr(tools_module, "get_stock_quote", quote)
    retrieval_options = {}

    def fake_search_knowledge(question, **options):
        retrieval_options.update(options)
        return [Document(
            page_content="Apple operates across hardware, software, and services.",
            metadata={"source": "apple.md", "document_type": "markdown"},
        )]

    monkeypatch.setattr(graph_module, "search_knowledge", fake_search_knowledge)

    result = graph_module.build_graph().invoke({
        "question": "What are Apple's major business areas and its price?"
    })

    assert result["context_status"] == "ok"
    assert result["context"][0]["source"] == "apple.md"
    assert "retrieve_context completed" in result["steps"]
    assert retrieval_options["tickers"] == ["AAPL"]


def test_tickerless_context_request_retrieves_reference_documents(monkeypatch):
    configure_graph_dependencies(monkeypatch, {
        "intent": "context",
        "ticker": [],
        "shares": None,
        "needs_quote": False,
        "needs_news": False,
        "needs_context": True,
    })
    retrieval_options = {}

    def fake_search_knowledge(question, **options):
        retrieval_options.update(options)
        return [Document(
            page_content="A closing price is not necessarily a live price.",
            metadata={"source": "methodology.md", "document_type": "markdown"},
        )]

    monkeypatch.setattr(graph_module, "search_knowledge", fake_search_knowledge)

    result = graph_module.build_graph().invoke({
        "question": "What is the quote freshness methodology?"
    })

    assert result["context_status"] == "ok"
    assert result["context"][0]["source"] == "methodology.md"
    assert retrieval_options["tickers"] == []


def test_reference_context_failure_preserves_quote(monkeypatch):
    configure_graph_dependencies(monkeypatch, {
        "intent": "quote",
        "ticker": ["AAPL"],
        "shares": None,
        "needs_quote": True,
        "needs_news": False,
        "needs_context": True,
    })
    monkeypatch.setattr(tools_module, "get_stock_quote", quote)
    monkeypatch.setattr(
        graph_module,
        "search_knowledge",
        lambda question, **kwargs: (_ for _ in ()).throw(RuntimeError("Retriever unavailable.")),
    )

    result = graph_module.build_graph().invoke({
        "question": "What are Apple's major business areas and its price?"
    })

    assert result["context_status"] == "error"
    assert result["quote"]["AAPL"]["price"] == 100.0
    assert "Retriever unavailable." in result["errors"][-1]


def test_graph_returns_missing_evidence_limit_without_answer_model(monkeypatch):
    from market_research import answer as answer_module

    configure_graph_dependencies(monkeypatch, {
        "intent": "context", "ticker": ["AAPL"], "shares": None,
        "needs_quote": False, "needs_news": False, "needs_context": True,
    })
    monkeypatch.setattr(graph_module, "search_knowledge", lambda question, **options: [])
    monkeypatch.setattr(graph_module, "write_market_answer", answer_module.write_market_answer)

    def forbidden_model():
        raise AssertionError("The final answer must not invent missing report contents")

    monkeypatch.setattr(answer_module, "create_model", forbidden_model)
    result = graph_module.build_graph().invoke({
        "question": "According to Apple's 2023 Form 10-K, what are its reportable segments?",
    })
    assert result["context_status"] == "no_results"
    assert "cannot verify" in result["final_answer"]
    assert "Americas" not in result["final_answer"]
    assert result["steps"][-1] == "write_answer completed"


def test_refused_advice_request_does_not_call_external_dependencies(monkeypatch):
    monkeypatch.setattr(
        graph_module,
        "parse_market_request",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("Should not parse")),
    )

    result = graph_module.build_graph().invoke({"question": "Should I buy Tesla?"})

    assert result["intent"] == "refused"
    assert result["steps"] == ["scope_check completed"]


def test_final_model_failure_uses_deterministic_fallback(monkeypatch):
    configure_graph_dependencies(monkeypatch, {
        "intent": "quote",
        "ticker": ["AAPL"],
        "shares": None,
        "needs_quote": True,
        "needs_news": False,
    })
    monkeypatch.setattr(tools_module, "get_stock_quote", quote)
    monkeypatch.setattr(
        graph_module,
        "write_market_answer",
        lambda state, stream_writer=None: (_ for _ in ()).throw(RuntimeError("Model unavailable.")),
    )

    result = graph_module.build_graph().invoke({"question": "What is the price of AAPL?"})

    assert "Model unavailable." in result["errors"][-1]
    assert "Latest available close for AAPL" in result["final_answer"]


def test_main_graph_selects_tools_over_multiple_turns_and_streams_events(monkeypatch):
    configure_graph_dependencies(monkeypatch, {
        "intent": "quote_and_cost", "ticker": ["AAPL"], "shares": 2,
        "needs_quote": True, "needs_news": True,
    })
    responses = iter([
        AIMessage(content="", tool_calls=[{"name": "stock_quote", "args": {"ticker": "AAPL"}, "id": "q1"}]),
        AIMessage(content="", tool_calls=[{"name": "market_news", "args": {"query": "Apple"}, "id": "n1"}]),
    ])
    turns = []

    class Model:
        def bind_tools(self, tools):
            turns.append([tool.name for tool in tools])
            return self

        def invoke(self, messages):
            return next(responses)

    monkeypatch.setattr(graph_module, "create_model", Model)
    monkeypatch.setattr(tools_module, "get_stock_quote", quote)
    monkeypatch.setattr(tools_module, "search_market_news", lambda query, **kwargs: [{"title": "News", "content": "Evidence"}])
    updates = list(graph_module.build_graph().stream(
        {"question": "What do 2 shares of AAPL cost and what is its recent news?"},
        stream_mode=["updates", "custom"],
    ))
    events = [payload for mode, payload in updates if mode == "custom"]
    assert [(e["type"], e["name"]) for e in events] == [
        ("tool_call", "stock_quote"), ("tool_result", "stock_quote"),
        ("tool_call", "market_news"), ("tool_result", "market_news"),
    ]
    state = {}
    for mode, payload in updates:
        if mode == "updates":
            for update in payload.values():
                state.update(update)
    assert turns == [["stock_quote", "market_news"], ["market_news"]]
    assert state["steps"].count("select_tools completed") == 2
    assert "$200.00" in state["calculation"]
    assert state["final_answer"] == "Mock final answer"


def test_failed_quote_does_not_prevent_requested_news(monkeypatch):
    configure_graph_dependencies(monkeypatch, {
        "intent": "quote_and_cost", "ticker": ["AAPL"], "shares": 2,
        "needs_quote": True, "needs_news": True,
    })
    monkeypatch.setattr(tools_module, "get_stock_quote", lambda ticker: (_ for _ in ()).throw(RuntimeError("Quote down")))
    monkeypatch.setattr(tools_module, "search_market_news", lambda query, **kwargs: [{"title": "News", "content": "Evidence"}])
    result = graph_module.build_graph().invoke({"question": "AAPL price and recent news?"})
    assert result["quote"] == {} and result["news_status"] == "ok"
    assert "Quote down" in result["errors"][0]
    assert "calculate_cost completed" not in result["steps"]
    assert result["final_answer"] == "Mock final answer"


def test_tool_selection_failure_returns_partial_answer_without_external_data(monkeypatch):
    configure_graph_dependencies(monkeypatch, {
        "intent": "quote", "ticker": ["AAPL"], "shares": None,
        "needs_quote": True, "needs_news": False,
    })
    monkeypatch.setattr(graph_module, "create_model", lambda: object())
    monkeypatch.setattr(tools_module, "get_stock_quote", lambda ticker: (_ for _ in ()).throw(AssertionError("Must not fetch")))
    result = graph_module.build_graph().invoke({"question": "What is the price of AAPL?"})
    assert result["tool_halted"]
    assert result["steps"][-1] == "write_partial_answer completed"
    assert "Could not select market tools" in result["final_answer"]
