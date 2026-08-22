"""Evaluate matured decision logs against realized returns and the 0050 benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from stock_agent.graph.state import Decision, DecisionReflection, ReflectionReport
from stock_agent.tools.backtest import CostModel, net_return


def load_decision_log(symbol: str, log_dir: Path) -> tuple[list[Decision], list[str]]:
    """Load one latest valid decision per as-of date; malformed files degrade to notes."""
    latest: dict[str, tuple[tuple[int, str], Decision]] = {}
    invalid = 0
    duplicates = 0
    for path in log_dir.glob(f"{symbol}-*.json") if log_dir.exists() else []:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            decision = Decision.model_validate(payload["decision"])
            if decision.symbol != symbol:
                raise ValueError("symbol mismatch")
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError, ValidationError):
            invalid += 1
            continue
        rank = (path.stat().st_mtime_ns, path.name)
        if decision.as_of in latest:
            duplicates += 1
        if decision.as_of not in latest or rank > latest[decision.as_of][0]:
            latest[decision.as_of] = (rank, decision)
    notes = [f"忽略 {invalid} 份無效決策日誌"] if invalid else []
    if duplicates:
        notes.append(f"{duplicates} 份同日重跑日誌僅採最新決策")
    decisions = [item[1] for item in sorted(latest.values(), key=lambda item: item[1].as_of)]
    return decisions, notes


def _normalized(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    index = pd.DatetimeIndex(pd.to_datetime(data.index))
    if index.tz is not None:
        index = index.tz_localize(None)
    data.index = index.normalize()
    data = data.sort_index()
    if data.index.has_duplicates:
        raise ValueError("OHLCV index must not contain duplicate sessions")
    return data


def _realized_return(
    df: pd.DataFrame,
    as_of: str,
    horizon_sessions: int,
    costs: CostModel,
) -> tuple[str, str, float] | None:
    """Enter next session open and exit at the 20th future session close.

    The entry session counts as session one, matching the golden eval horizon.
    """
    decision_date = pd.Timestamp(as_of)
    if decision_date < df.index[0] and (df.index[0] - decision_date).days > 7:
        return None
    positions = df.index.searchsorted(decision_date, side="right")
    entry_i = int(positions)
    exit_i = entry_i + horizon_sessions - 1
    if entry_i >= len(df) or exit_i >= len(df):
        return None
    realized = net_return(
        float(df["open"].iloc[entry_i]),
        float(df["close"].iloc[exit_i]),
        costs,
    )
    return str(df.index[entry_i].date()), str(df.index[exit_i].date()), realized


def _return_for_dates(
    df: pd.DataFrame, entry_date: str, exit_date: str, costs: CostModel
) -> float | None:
    entry = pd.Timestamp(entry_date)
    exit_ = pd.Timestamp(exit_date)
    if entry not in df.index or exit_ not in df.index:
        return None
    return net_return(
        float(df.loc[entry, "open"]),
        float(df.loc[exit_, "close"]),
        costs,
    )


def _outcome(value: float, flat_band: float) -> str:
    if value > flat_band:
        return "up"
    if value < -flat_band:
        return "down"
    return "flat"


def build_reflection_report(
    symbol: str,
    decisions: list[Decision],
    asset_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    *,
    benchmark_symbol: str = "0050",
    horizon_sessions: int = 20,
    flat_band: float = 0.02,
    notes: list[str] | None = None,
    max_reflections: int = 5,
) -> ReflectionReport:
    asset = _normalized(asset_df)
    benchmark = _normalized(benchmark_df)
    costs = CostModel()
    reflections = []
    immature = 0
    expected = {"buy_candidate": "up", "watch": "flat", "avoid": "down"}
    for decision in decisions:
        asset_result = _realized_return(asset, decision.as_of, horizon_sessions, costs)
        if asset_result is None:
            immature += 1
            continue
        entry_date, exit_date, realized = asset_result
        benchmark_return = _return_for_dates(benchmark, entry_date, exit_date, costs)
        if benchmark_return is None:
            immature += 1
            continue
        alpha = realized - benchmark_return
        realized_outcome = _outcome(realized, flat_band)
        alpha_outcome = _outcome(alpha, flat_band)
        target = expected[decision.direction]
        reflections.append(
            DecisionReflection(
                decision_as_of=decision.as_of,
                direction=decision.direction,
                horizon_sessions=horizon_sessions,
                entry_date=entry_date,
                exit_date=exit_date,
                realized_net_return=realized,
                benchmark_net_return=benchmark_return,
                alpha=alpha,
                realized_outcome=realized_outcome,
                alpha_outcome=alpha_outcome,
                absolute_correct=realized_outcome == target,
                alpha_correct=alpha_outcome == target,
            )
        )
    report_notes = list(notes or [])
    if immature:
        report_notes.append(f"{immature} 筆決策尚未滿 {horizon_sessions} 個未來交易日")
    return ReflectionReport(
        symbol=symbol,
        benchmark_symbol=benchmark_symbol,
        horizon_sessions=horizon_sessions,
        matured_decisions=len(reflections),
        reflections=reflections[-max_reflections:],
        notes=report_notes,
    )
