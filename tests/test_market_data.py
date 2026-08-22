import pandas as pd
import pytest

from stock_agent.tools import market_data
from stock_agent.tools.market_data import MarketDataError, fetch_ohlcv


def _frame(valid: bool = True) -> pd.DataFrame:
    value = 1.0 if valid else float("nan")
    return pd.DataFrame(
        {name: [value] for name in ["Open", "High", "Low", "Close", "Volume"]},
        index=pd.to_datetime(["2026-08-21"]),
    )


def test_empty_normalized_tw_data_falls_back_to_otc(monkeypatch):
    calls = []

    def download(ticker, **kwargs):
        calls.append(ticker)
        return _frame(valid=ticker.endswith(".TWO"))

    monkeypatch.setattr(market_data.yf, "download", download)
    result = fetch_ohlcv("1234")
    assert calls == ["1234.TW", "1234.TWO"]
    assert not result.empty


def test_download_failures_are_wrapped(monkeypatch):
    def download(ticker, **kwargs):
        raise RuntimeError("transport failed")

    monkeypatch.setattr(market_data.yf, "download", download)
    with pytest.raises(MarketDataError, match="No OHLCV data"):
        fetch_ohlcv("1234")
