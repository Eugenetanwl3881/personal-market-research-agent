from typing import Any, TypedDict
from langchain_core.messages import BaseMessage


class MarketResearchState(TypedDict, total=False):
    question: str
    intent: str
    ticker: list[str]
    shares: int | None
    needs_quote: bool
    needs_news: bool
    needs_context: bool
    quote: dict[str, Any]
    news: list[dict[str, Any]]
    news_status: str
    context: list[dict[str, Any]]
    context_status: str
    calculation: str
    errors: list[str]
    final_answer: str
    steps: list[str]
    tool_messages: list[BaseMessage]
    tool_rounds: int
    tool_call_count: int
    tool_halted: bool
    quote_attempted: list[str]
    news_attempted: bool
