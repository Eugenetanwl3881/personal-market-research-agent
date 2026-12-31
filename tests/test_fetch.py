import sys
from types import SimpleNamespace

import pytest

from market_research import fetch


@pytest.mark.parametrize("ticker", ["AAPL", "JPM", "MSFT", "WMT", "NVDA", "PFE", "KO", "XOM"])
def test_fetch_cli_dispatches_to_requested_company(monkeypatch, capsys, tmp_path, ticker):
    calls = []

    def requested_fetcher(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(ticker=ticker, report_year=2025,
                               pdf_path=tmp_path / "report.pdf",
                               metadata_path=tmp_path / "report.yaml",
                               source_url="https://example.com/report.pdf")

    def wrong_fetcher(**kwargs):
        raise AssertionError("Wrong company adapter selected")

    adapters = {
        "AAPL": "fetch_apple_annual_report",
        "KO": "fetch_coca_cola_annual_report",
        "XOM": "fetch_exxonmobil_annual_report",
        "JPM": "fetch_jpmorgan_annual_report",
        "MSFT": "fetch_microsoft_annual_report",
        "NVDA": "fetch_nvidia_annual_report",
        "PFE": "fetch_pfizer_annual_report",
        "WMT": "fetch_walmart_annual_report",
    }
    for symbol, adapter in adapters.items():
        monkeypatch.setattr(fetch, adapter, requested_fetcher if ticker == symbol else wrong_fetcher)
    monkeypatch.setattr(sys, "argv", ["fetch", "--ticker", ticker, "--year", "2025", "--knowledge-dir", str(tmp_path)])
    fetch.main()
    assert calls == [{"report_year": 2025, "knowledge_dir": tmp_path, "force": False, "timeout": 30.0}]
    assert f"Ticker: {ticker}" in capsys.readouterr().out
