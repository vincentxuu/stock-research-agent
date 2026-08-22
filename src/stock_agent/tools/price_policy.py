"""Point-in-time target/stop policy.

The LLM never supplies these numbers.  The policy freezes ATR from the signal
session, enters on the next session open, and expresses a 2R target around the
signal close.  The same formula can therefore be replayed historically.
"""

from __future__ import annotations

from typing import Literal

import pandas as pd

from stock_agent.graph.state import PricePlan

ATR_LENGTH = 14
STOP_ATR_MULTIPLE = 2.0
RISK_REWARD_RATIO = 2.0
REQUIRED_COLUMNS = {"high", "low", "close"}


def _signal_date(index_value: object) -> str:
    try:
        return pd.Timestamp(index_value).date().isoformat()
    except (TypeError, ValueError):
        return str(index_value)


def _atr(df: pd.DataFrame) -> float | None:
    previous_close = df["close"].shift(1)
    true_range = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - previous_close).abs(),
            (df["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    value = true_range.rolling(ATR_LENGTH, min_periods=ATR_LENGTH).mean().iloc[-1]
    return None if pd.isna(value) or float(value) <= 0 else float(value)


def build_price_plan(
    df: pd.DataFrame,
    direction: Literal["buy_candidate", "watch", "avoid"],
) -> PricePlan:
    """Build deterministic levels from data available at the signal session only."""
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if df.empty or missing:
        missing_text = ", ".join(sorted(missing)) or "rows"
        raise ValueError(f"price policy requires OHLC data; missing {missing_text}")

    reference = float(df["close"].iloc[-1])
    if reference <= 0:
        raise ValueError("price policy requires a positive close")
    signal_date = _signal_date(df.index[-1])
    atr = _atr(df)

    if direction != "buy_candidate":
        return PricePlan(
            status="not_actionable",
            signal_date=signal_date,
            reference_price=round(reference, 2),
            atr_14=round(atr, 4) if atr is not None else None,
            note="Only buy_candidate decisions receive executable long-side levels.",
        )
    if atr is None:
        return PricePlan(
            status="insufficient_data",
            signal_date=signal_date,
            reference_price=round(reference, 2),
            note=f"At least {ATR_LENGTH} valid sessions are required for ATR-based levels.",
        )

    risk = STOP_ATR_MULTIPLE * atr
    stop = reference - risk
    if stop <= 0:
        return PricePlan(
            status="insufficient_data",
            signal_date=signal_date,
            reference_price=round(reference, 2),
            atr_14=round(atr, 4),
            note="ATR risk distance is not valid for this price level.",
        )
    target = reference + risk * RISK_REWARD_RATIO
    return PricePlan(
        status="actionable",
        signal_date=signal_date,
        reference_price=round(reference, 2),
        atr_14=round(atr, 4),
        stop_loss=round(stop, 2),
        target_price=round(target, 2),
        risk_reward_ratio=RISK_REWARD_RATIO,
        note=(
            "Levels are frozen from signal-close ATR(14); execution is next-session open. "
            "They are deterministic research levels, not fill guarantees."
        ),
    )
