from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .calculations import calculate_share_cost
from .data import get_stock_quote, search_market_news


class StockQuoteInput(BaseModel):
    """Validate quote-tool arguments before calling the data provider."""

    model_config = ConfigDict(extra="forbid")

    ticker: str = Field(min_length=1, max_length=15, pattern=r"^[A-Z][A-Z0-9.-]*$",
                        description="Stock ticker such as AAPL, MSFT, or BRK-B.")

    @field_validator("ticker", mode="before")
    @classmethod
    def normalize_ticker(cls, value):
        return value.strip().upper() if isinstance(value, str) else value


@tool(args_schema=StockQuoteInput)
def stock_quote(ticker: str) -> dict:
    """Get the latest available closing price for a publicly traded stock ticker."""
    return get_stock_quote(ticker)


@tool
def market_news(query: str) -> list[dict]:
    """Search for recent market news about a company, stock, or financial topic."""
    return search_market_news(query)


@tool
def share_cost(price: float, shares: int) -> str:
    """Calculate the estimated cost of buying a positive number of shares at a given price."""
    return str(calculate_share_cost(price, shares))


MARKET_RESEARCH_TOOLS = [stock_quote, market_news, share_cost]
