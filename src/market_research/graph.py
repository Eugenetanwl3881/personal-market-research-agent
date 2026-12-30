from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langchain_core.runnables import RunnableConfig

from .answer import create_model, write_market_answer
from .calculations import calculate_share_cost
from .agent_tools import execute_market_tools, route_after_tools, select_market_tools
from .guardrails import check_scope
from .parser import parse_market_request
from .rag import search_knowledge
from .state import MarketResearchState
from .logging_config import get_logger
from .telemetry import telemetry_span


logger = get_logger("graph")


def _complete(state: MarketResearchState, step: str) -> dict:
    """Record a completed node for CLI progress output."""
    return {"steps": [*state.get("steps", []), f"{step} completed"]}


def scope_check(state: MarketResearchState) -> dict:
    accepted, message = check_scope(state["question"])
    step_update = _complete(state, "scope_check")

    if accepted:
        return {
            **step_update,
            "intent": "market_research",
        }

    return {
        **step_update,
        "intent": "refused",
        "errors": [message],
        "final_answer": message,
    }


def route_after_scope_check(state: MarketResearchState) -> str:
    """Choose whether the graph continues or ends after scope validation."""
    if state.get("intent") == "refused":
        return "refused"

    return "continue"


def parse_request(state: MarketResearchState) -> dict:
    try:
        parsed = parse_market_request(state["question"], model=create_model())
    except Exception as exc:
        logger.warning("request parsing failed error_type=%s", type(exc).__name__)
        return {
            **_complete(state, "parse_request"),
            "intent": "error",
            "ticker": [],
            "shares": None,
            "errors": [f"Could not parse the request: {exc}"],
        }

    return {
        **_complete(state, "parse_request"),
        "intent": parsed["intent"],
        "ticker": parsed["ticker"],
        "shares": parsed["shares"],
        "needs_quote": parsed["needs_quote"],
        "needs_news": parsed["needs_news"],
        "needs_context": parsed.get("needs_context", False),
        "quote": {}, "news": [], "errors": [],
        "news_status": "error" if parsed["needs_news"] else "not_requested",
        "tool_messages": [], "tool_rounds": 0, "tool_call_count": 0,
        "tool_halted": False, "quote_attempted": [], "news_attempted": False,
    }


def route_after_parse(state: MarketResearchState) -> str:
    """Choose the first data step required by the parsed request."""
    if state.get("intent") == "error":
        return "partial_answer"

    if not state.get("ticker") and not state.get("needs_context"):
        return "partial_answer"

    if state.get("needs_quote") or state.get("needs_news"):
        return "select_tools"

    if state.get("needs_context"):
        return "retrieve_context"

    return "write_answer"


def select_tools(state: MarketResearchState) -> dict:
    """Let the configured model request tools inside the parsed scope."""
    return {**_complete(state, "select_tools"), **select_market_tools(state, create_model)}


def execute_tools(state: MarketResearchState, config: RunnableConfig) -> dict:
    """Execute validated calls and return structured quote/news state."""
    return {**_complete(state, "execute_tools"),
            **execute_market_tools(state, get_stream_writer(), config=config)}


def route_after_tool_selection(state: MarketResearchState) -> str:
    if state.get("tool_halted"):
        return route_after_tools(state)
    return "execute_tools"


def retrieve_context(state: MarketResearchState) -> dict:
    """Retrieve relevant reference-document chunks for the user's question."""
    try:
        with telemetry_span(
            "knowledge_retrieval",
            metadata={
                "question_length": len(state["question"]),
                "ticker_count": len(state.get("ticker", [])),
            },
        ) as observation:
            documents = search_knowledge(
                state["question"],
                tickers=state.get("ticker"),
            )
            observation.update(metadata={"status": "success", "documents": len(documents)})
    except Exception as exc:
        logger.warning("knowledge retrieval failed error_type=%s", type(exc).__name__)
        errors = [
            *state.get("errors", []),
            f"Could not retrieve reference context: {exc}",
        ]
        return {
            **_complete(state, "retrieve_context"),
            "context": [],
            "context_status": "error",
            "errors": errors,
        }

    context = [
        {
            "content": document.page_content,
            "source": document.metadata.get("source", "Unknown source"),
            "metadata": document.metadata,
        }
        for document in documents
    ]
    return {
        **_complete(state, "retrieve_context"),
        "context": context,
        "context_status": "ok" if context else "no_results",
    }


def route_after_calculation(state: MarketResearchState) -> str:
    """Choose whether cost calculation should be followed by context retrieval."""
    if state.get("needs_context"):
        return "retrieve_context"

    return "write_answer"


def calculate_cost(state: MarketResearchState) -> dict:
    shares = state.get("shares")
    quotes = state.get("quote", {})

    if shares is None:
        return {
            **_complete(state, "calculate_cost"),
            "calculation": "No share quantity was provided.",
        }

    calculations = []
    errors = list(state.get("errors", []))

    for ticker, quote in quotes.items():
        try:
            total = calculate_share_cost(quote["price"], shares)
            calculations.append(
                f"{ticker}: {shares} shares × ${quote['price']:.2f} = ${total:.2f}"
            )
        except (KeyError, ValueError) as exc:
            errors.append(f"Could not calculate cost for {ticker}: {exc}")

    update = {
        **_complete(state, "calculate_cost"),
        "calculation": "\n".join(calculations) or "No calculations available.",
    }

    if errors:
        update["errors"] = errors

    return update


def write_answer(state: MarketResearchState) -> dict:
    try:
        final_answer = write_market_answer(
            state,
            stream_writer=get_stream_writer(),
        )
    except Exception as exc:
        logger.warning("answer generation failed error_type=%s", type(exc).__name__)
        errors = [
            *state.get("errors", []),
            f"Could not generate the model answer: {exc}",
        ]
        return {
            **_complete(state, "write_answer"),
            "final_answer": write_partial_answer({**state, "errors": errors}),
            "errors": errors,
        }

    return {
        **_complete(state, "write_answer"),
        "final_answer": final_answer,
    }


def write_partial_answer(state: MarketResearchState) -> str:
    """Return a deterministic answer when parsing or model generation fails."""
    lines = [
        "I could not complete the full market-research request.",
    ]

    quotes = state.get("quote", {})
    for ticker, quote in quotes.items():
        currency = quote.get("currency", "")
        lines.append(
            f"Latest available close for {ticker}: "
            f"{quote.get('price', 'unavailable')} {currency}."
        )

    calculation = state.get("calculation")
    if calculation and calculation != "No calculations available.":
        lines.append(calculation)

    errors = state.get("errors", [])
    if errors:
        lines.append("Details: " + " ".join(errors))

    lines.append("This is informational market research, not investment advice.")
    return "\n".join(lines)


def build_graph():
    workflow = StateGraph(MarketResearchState)

    workflow.add_node("scope_check", scope_check)
    workflow.add_node("parse_request", parse_request)
    workflow.add_node("select_tools", select_tools)
    workflow.add_node("execute_tools", execute_tools)
    workflow.add_node("retrieve_context", retrieve_context)
    workflow.add_node("calculate_cost", calculate_cost)
    workflow.add_node("write_answer", write_answer)
    workflow.add_node("write_partial_answer", lambda state: {
        **_complete(state, "write_partial_answer"),
        "final_answer": write_partial_answer(state),
    })

    workflow.add_edge(START, "scope_check")
    workflow.add_conditional_edges(
        "scope_check",
        route_after_scope_check,
        {
            "continue": "parse_request",
            "refused": END,
        },
    )
    workflow.add_conditional_edges(
        "parse_request",
        route_after_parse,
        {
            "select_tools": "select_tools",
            "retrieve_context": "retrieve_context",
            "write_answer": "write_answer",
            "partial_answer": "write_partial_answer",
        },
    )
    after_market_data = {
        "select_tools": "select_tools",
        "calculate_cost": "calculate_cost",
        "retrieve_context": "retrieve_context",
        "write_answer": "write_answer",
        "partial_answer": "write_partial_answer",
    }
    workflow.add_conditional_edges(
        "select_tools", route_after_tool_selection,
        {**after_market_data, "execute_tools": "execute_tools"},
    )
    workflow.add_conditional_edges("execute_tools", route_after_tools, after_market_data)
    workflow.add_conditional_edges(
        "calculate_cost",
        route_after_calculation,
        {
            "retrieve_context": "retrieve_context",
            "write_answer": "write_answer",
        },
    )
    workflow.add_edge("retrieve_context", "write_answer")
    workflow.add_edge("write_answer", END)
    workflow.add_edge("write_partial_answer", END)

    return workflow.compile()


if __name__ == "__main__":
    graph = build_graph()
    result = graph.invoke({"question": "What is the price of AAPL?"})
    print(result["steps"])
    print(result["final_answer"])
