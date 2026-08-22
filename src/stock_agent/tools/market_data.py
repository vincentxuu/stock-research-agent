"""OHLCV retrieval for Taiwan tickers via yfinance.

TWSE tickers resolve as ``<code>.TW``; if that returns nothing we fall back to
``<code>.TWO`` (OTC). Ported from swing-screener's data layer, trimmed to what
the agents need.
"""

from __future__ import annotations

import pandas as pd
import yfinance as yf


class MarketDataError(RuntimeError):
    pass


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)
    return df[["open", "high", "low", "close", "volume"]].dropna()


def fetch_ohlcv(
    symbol: str,
    period: str = "1y",
    *,
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """Return daily OHLCV for a Taiwan stock code (e.g. ``2330``) or a full ticker.

    ``start``/``end`` support reproducible historical eval windows. When they
    are supplied they take precedence over yfinance's relative ``period``.
    """
    candidates = (
        [symbol]
        if "." in symbol
        else [f"{symbol}.TW", f"{symbol}.TWO"]
    )
    failures = []
    for ticker in candidates:
        window = {"start": start, "end": end} if start or end else {"period": period}
        try:
            df = yf.download(
                ticker,
                interval="1d",
                progress=False,
                auto_adjust=True,
                **window,
            )
            normalized = _normalize(df) if df is not None and not df.empty else pd.DataFrame()
        except Exception as exc:  # noqa: BLE001 - yfinance exposes unstable exception types.
            failures.append(f"{ticker}: {type(exc).__name__}")
            continue
        if not normalized.empty:
            return normalized
        failures.append(f"{ticker}: empty")
    detail = "; ".join(failures)
    raise MarketDataError(
        f"No OHLCV data for {symbol} (tried {', '.join(candidates)}; {detail})"
    )
