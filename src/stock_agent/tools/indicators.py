"""Technical factor scoring, ported from swing-screener's multi-factor table.

Every factor is computed as a causal (point-in-time) series: the value at row t
uses only data up to t, so the same frame drives both the analyst's report
(last row) and the backtest (full history) without look-ahead bias.
"""

from __future__ import annotations

import pandas as pd

from stock_agent.graph.state import TechnicalReport, TechnicalSignal

RSI_OVERSOLD = 35
RSI_DEEP_OVERSOLD = 25
VOL_RATIO_HOT = 1.5
VOL_RATIO_SPIKE = 2.0


def rsi(close: pd.Series, length: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / length, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / length, adjust=False).mean()
    rs = gain / loss
    return 100 - 100 / (1 + rs)


def factor_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Per-day factor values and total score. All columns are causal series."""
    out = pd.DataFrame(index=df.index)
    close = df["close"]
    out["rsi"] = rsi(close)
    out["ema20"] = close.ewm(span=20, adjust=False).mean()
    out["ema60"] = close.ewm(span=60, adjust=False).mean()
    out["vol_ratio"] = df["volume"] / df["volume"].rolling(20).mean()

    rsi_score = (out["rsi"] < RSI_OVERSOLD) * 20 + (out["rsi"] < RSI_DEEP_OVERSOLD) * 5
    ema_score = (out["ema20"] > out["ema60"]) * 15
    vol_score = (out["vol_ratio"] > VOL_RATIO_HOT) * 10 + (out["vol_ratio"] > VOL_RATIO_SPIKE) * 5
    out["score"] = (rsi_score + ema_score + vol_score).fillna(0).astype(int)
    return out


MAX_SCORE = 25 + 15 + 15


def score_technicals(symbol: str, df: pd.DataFrame) -> TechnicalReport:
    ff = factor_frame(df)
    last = ff.iloc[-1]
    signals = [
        TechnicalSignal(
            name="RSI(14) 超賣回升",
            triggered=bool(last["rsi"] < RSI_OVERSOLD),
            score=(25 if last["rsi"] < RSI_DEEP_OVERSOLD else 20)
            if last["rsi"] < RSI_OVERSOLD
            else 0,
            detail=f"RSI={last['rsi']:.1f}",
        ),
        TechnicalSignal(
            name="EMA 多頭排列",
            triggered=bool(last["ema20"] > last["ema60"]),
            score=15 if last["ema20"] > last["ema60"] else 0,
            detail=f"EMA20={last['ema20']:.2f}, EMA60={last['ema60']:.2f}",
        ),
        TechnicalSignal(
            name="成交量放大",
            triggered=bool(last["vol_ratio"] > VOL_RATIO_HOT),
            score=(15 if last["vol_ratio"] > VOL_RATIO_SPIKE else 10)
            if last["vol_ratio"] > VOL_RATIO_HOT
            else 0,
            detail=f"量比={last['vol_ratio']:.2f}x",
        ),
    ]
    total = int(last["score"])
    stance = "bullish" if total >= MAX_SCORE * 0.5 else "bearish" if total == 0 else "neutral"
    return TechnicalReport(
        symbol=symbol,
        close=float(df["close"].iloc[-1]),
        total_score=total,
        max_score=MAX_SCORE,
        signals=signals,
        stance=stance,
    )
