"""Rolling walk-forward threshold selection and auditable run cards."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from pydantic import BaseModel, Field

from stock_agent.graph.state import BacktestReport
from stock_agent.tools.backtest import (
    MIN_TRADES,
    CostModel,
    backtest_score_strategy,
    simulate_score_strategy,
    summarize_returns,
)


class WalkForwardConfig(BaseModel):
    train_sessions: int = Field(default=252, ge=80)
    test_sessions: int = Field(default=63, ge=21)
    step_sessions: int = Field(default=63, ge=21)
    thresholds: list[int] = Field(default_factory=lambda: [15, 20, 25, 30, 35])
    hold_days: int = Field(default=20, ge=1)
    fee_rate: float = Field(default=0.001425, ge=0)
    tax_rate: float = Field(default=0.003, ge=0)
    parameter_selection: str = "maximize_train_avg_net_return"


class WalkForwardTrade(BaseModel):
    signal_date: str
    entry_date: str
    exit_date: str
    net_return: float


class WalkForwardFold(BaseModel):
    fold: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    selected_threshold: int
    train: BacktestReport
    test: BacktestReport
    test_trades: list[WalkForwardTrade]


class RunCard(BaseModel):
    schema_version: int = 1
    symbol: str
    created_at: str
    data_start: str
    data_end: str
    data_rows: int
    data_source: str
    data_sha256: str
    config: WalkForwardConfig
    folds: list[WalkForwardFold]
    out_of_sample_n_trades: int
    out_of_sample_win_rate: float
    out_of_sample_avg_net_return: float
    out_of_sample_total_return: float
    out_of_sample_max_drawdown: float
    warnings: list[str]
    metric_note: str = "max_drawdown is calculated on closed-trade equity"


def _date(df: pd.DataFrame, position: int) -> str:
    value = df.index[position]
    return str(value.date() if hasattr(value, "date") else value)


def _validate_config(config: WalkForwardConfig) -> None:
    if not config.thresholds:
        raise ValueError("thresholds must not be empty")
    if any(threshold < 0 for threshold in config.thresholds):
        raise ValueError("thresholds must be non-negative")
    if config.step_sessions < config.test_sessions:
        raise ValueError("step_sessions must be >= test_sessions to avoid overlapping OOS folds")
    if config.test_sessions < config.hold_days + 1:
        raise ValueError("test_sessions must fit a signal, next-open entry, and full hold horizon")
    if config.train_sessions < 60 + config.hold_days + 1:
        raise ValueError("train_sessions must fit indicator warm-up and full hold horizon")


def walk_forward_run(
    symbol: str,
    df: pd.DataFrame,
    config: WalkForwardConfig | None = None,
    *,
    created_at: str | None = None,
    data_source: str = "caller-supplied",
) -> RunCard:
    config = config or WalkForwardConfig()
    _validate_config(config)
    if df.empty:
        raise ValueError("OHLCV data must not be empty")
    df = df.sort_index()
    if df.index.has_duplicates:
        raise ValueError("OHLCV index must not contain duplicate sessions")
    costs = CostModel(fee_rate=config.fee_rate, tax_rate=config.tax_rate)
    folds = []
    all_oos_returns: list[float] = []
    n = len(df)
    train_start = 0
    fold_number = 1
    while train_start + config.train_sessions + config.test_sessions <= n:
        train_end = train_start + config.train_sessions
        test_start = train_end
        test_end = test_start + config.test_sessions

        candidates = []
        for threshold in sorted(set(config.thresholds)):
            report = backtest_score_strategy(
                symbol,
                df.iloc[:train_end],
                score_threshold=threshold,
                hold_days=config.hold_days,
                costs=costs,
                signal_start=train_start,
                signal_end=train_end - config.hold_days - 1,
                require_full_horizon=True,
            )
            candidates.append((threshold, report))
        selected_threshold, train_report = max(
            candidates,
            key=lambda item: (
                item[1].avg_net_return if item[1].n_trades else float("-inf"),
                item[1].n_trades,
                -item[0],
            ),
        )

        test_signal_end = test_end - config.hold_days - 1
        test_frame = df.iloc[:test_end]
        test_report = backtest_score_strategy(
            symbol,
            test_frame,
            score_threshold=selected_threshold,
            hold_days=config.hold_days,
            costs=costs,
            signal_start=test_start,
            signal_end=test_signal_end,
            require_full_horizon=True,
        )
        test_trades = simulate_score_strategy(
            test_frame,
            score_threshold=selected_threshold,
            hold_days=config.hold_days,
            costs=costs,
            signal_start=test_start,
            signal_end=test_signal_end,
            require_full_horizon=True,
        )
        all_oos_returns.extend(trade.net_return for trade in test_trades)
        folds.append(
            WalkForwardFold(
                fold=fold_number,
                train_start=_date(df, train_start),
                train_end=_date(df, train_end - 1),
                test_start=_date(df, test_start),
                test_end=_date(df, test_end - 1),
                selected_threshold=selected_threshold,
                train=train_report,
                test=test_report,
                test_trades=[
                    WalkForwardTrade(
                        signal_date=_date(df, trade.signal_i),
                        entry_date=_date(df, trade.entry_i),
                        exit_date=_date(df, trade.exit_i),
                        net_return=trade.net_return,
                    )
                    for trade in test_trades
                ],
            )
        )
        fold_number += 1
        train_start += config.step_sessions

    win_rate, avg_return, total_return, max_drawdown = summarize_returns(all_oos_returns)
    warnings = []
    if not folds:
        warnings.append(
            f"資料 {n} 個交易日，不足 train {config.train_sessions} + test {config.test_sessions}"
        )
    elif len(folds) < 3:
        warnings.append(f"僅 {len(folds)} 個 walk-forward folds，穩定性不足")
    if len(all_oos_returns) < MIN_TRADES:
        warnings.append(
            f"OOS 僅 {len(all_oos_returns)} 筆交易（<{MIN_TRADES}），統計不具代表性"
        )
    if data_source.startswith("yfinance"):
        warnings.append(
            "Yahoo adjusted data is re-fetched, not a point-in-time vintage snapshot"
        )

    data_hash = hashlib.sha256(
        pd.util.hash_pandas_object(df, index=True).values.tobytes()
    ).hexdigest()

    return RunCard(
        symbol=symbol,
        created_at=created_at
        or datetime.now(tz=ZoneInfo("Asia/Taipei")).isoformat(timespec="microseconds"),
        data_start=_date(df, 0),
        data_end=_date(df, n - 1),
        data_rows=n,
        data_source=data_source,
        data_sha256=data_hash,
        config=config,
        folds=folds,
        out_of_sample_n_trades=len(all_oos_returns),
        out_of_sample_win_rate=win_rate,
        out_of_sample_avg_net_return=avg_return,
        out_of_sample_total_return=total_return,
        out_of_sample_max_drawdown=max_drawdown,
        warnings=warnings,
    )


def write_run_card(card: RunCard, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = "".join(character for character in card.created_at if character.isdigit())
    path = output_dir / (
        f"{card.symbol}-{card.data_end}-{timestamp}-{card.data_sha256[:8]}.json"
    )
    path.write_text(
        json.dumps(card.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path
