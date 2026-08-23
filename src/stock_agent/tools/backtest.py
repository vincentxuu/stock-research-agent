"""Point-in-time backtest of the analyst's own factor score.

Why backtests lie, and what this module does about it:

- Look-ahead bias — the score at day t is computed from data up to t only
  (see ``factor_frame``), and entry happens at the NEXT day's open, because a
  close-based signal cannot be traded at that same close.
- Ignored costs — Taiwan round-trip costs are modeled explicitly: brokerage
  fee 1.425‰ on both sides plus 3‰ securities transaction tax on the sell.
- For index futures the seam is ``contract_spec``: costs become flat per-lot
  fees plus 期交稅 on BOTH sides, and per-trade returns are margin-based
  (leveraged) instead of notional-based.  With ``contract_spec=None`` the
  equity path below is unchanged, bit for bit.
- Overlapping trades inflating stats — positions are non-overlapping; a new
  signal during a holding period is ignored.
- Tiny samples — fewer than MIN_TRADES trades appends an explicit warning
  instead of reporting a confident-looking win rate.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from stock_agent.graph.state import BacktestReport
from stock_agent.tools.futures import FuturesContractSpec, position_pnl_with_margin
from stock_agent.tools.indicators import factor_frame

MIN_TRADES = 10
WARMUP_DAYS = 60


@dataclass(frozen=True)
class CostModel:
    fee_rate: float = 0.001425  # brokerage, each side
    tax_rate: float = 0.003  # securities transaction tax, sell side


@dataclass(frozen=True)
class StrategyTrade:
    signal_i: int
    entry_i: int
    exit_i: int
    net_return: float


def net_return(entry_px: float, exit_px: float, costs: CostModel) -> float:
    """Round-trip net return: buy at entry_px + fee, sell at exit_px - fee - tax."""
    cost_in = entry_px * (1 + costs.fee_rate)
    cash_out = exit_px * (1 - costs.fee_rate - costs.tax_rate)
    return cash_out / cost_in - 1


def futures_or_equity_return(
    entry_px: float,
    exit_px: float,
    costs: CostModel,
    contract_spec: FuturesContractSpec | None,
) -> float:
    """Equity: notional ratio return. Futures: margin-based (leveraged) return."""
    if contract_spec is not None:
        return position_pnl_with_margin(contract_spec, entry_px, exit_px).return_on_margin
    return net_return(entry_px, exit_px, costs)


def simulate_score_strategy(
    df: pd.DataFrame,
    score_threshold: int = 25,
    hold_days: int = 20,
    costs: CostModel | None = None,
    *,
    signal_start: int | None = None,
    signal_end: int | None = None,
    require_full_horizon: bool = False,
    contract_spec: FuturesContractSpec | None = None,
) -> list[StrategyTrade]:
    """Return non-overlapping trades while restricting where signals may fire.

    ``signal_start``/``signal_end`` are positional, inclusive boundaries. The
    full frame remains available to causal indicators for warm-up, while a
    walk-forward fold can limit entries to its train or test window.
    """
    costs = costs or CostModel()
    scores = factor_frame(df)["score"]
    opens, closes = df["open"], df["close"]
    n = len(df)
    i = max(WARMUP_DAYS, signal_start or 0)
    last_signal = min(signal_end if signal_end is not None else n - 2, n - 2)
    trades = []
    while i <= last_signal:
        if scores.iloc[i] >= score_threshold:
            entry_i = i + 1
            # Entry session is session one: hold_days=20 exits on the 20th
            # future session close, matching golden eval and decision reflection.
            raw_exit_i = entry_i + hold_days - 1
            if require_full_horizon and raw_exit_i >= n:
                break
            exit_i = min(raw_exit_i, n - 1)
            trades.append(
                StrategyTrade(
                    signal_i=i,
                    entry_i=entry_i,
                    exit_i=exit_i,
                    net_return=futures_or_equity_return(
                        float(opens.iloc[entry_i]),
                        float(closes.iloc[exit_i]),
                        costs,
                        contract_spec,
                    ),
                )
            )
            i = exit_i + 1
        else:
            i += 1
    return trades


def summarize_returns(returns: list[float]) -> tuple[float, float, float, float]:
    """Return win rate, mean return, compounded return, and max drawdown."""
    if not returns:
        return 0.0, 0.0, 0.0, 0.0
    series = pd.Series(returns, dtype=float)
    equity = (series + 1).cumprod()
    max_dd = float((equity / equity.cummax() - 1).min())
    return (
        float((series > 0).mean()),
        float(series.mean()),
        float(equity.iloc[-1] - 1),
        min(max_dd, 0.0),
    )


def backtest_score_strategy(
    symbol: str,
    df: pd.DataFrame,
    score_threshold: int = 25,
    hold_days: int = 20,
    costs: CostModel | None = None,
    *,
    signal_start: int | None = None,
    signal_end: int | None = None,
    require_full_horizon: bool = False,
    contract_spec: FuturesContractSpec | None = None,
) -> BacktestReport:
    """Replay: enter next open whenever the factor score >= threshold, exit at
    close after ``hold_days`` sessions. Same factors the analyst reports on.

    With ``contract_spec`` set this becomes a futures replay: costs follow the
    futures model and every per-trade return is a 保證金 (margin-based) return.
    """
    costs = costs or CostModel()
    trades = simulate_score_strategy(
        df,
        score_threshold=score_threshold,
        hold_days=hold_days,
        costs=costs,
        signal_start=signal_start,
        signal_end=signal_end,
        require_full_horizon=require_full_horizon,
        contract_spec=contract_spec,
    )
    returns = [trade.net_return for trade in trades]
    win_rate, avg_return, total_return, max_dd = summarize_returns(returns)

    warnings = []
    if len(returns) < MIN_TRADES:
        warnings.append(f"僅 {len(returns)} 筆交易（<{MIN_TRADES}），統計不具代表性")
    if len(df) < 200:
        warnings.append(f"資料僅 {len(df)} 個交易日，回測期間偏短")
    if contract_spec is not None:
        warnings.append(
            f"期貨成本模型：手續費每口 {contract_spec.fee_per_lot_twd:g} 元（雙邊）、"
            f"期交稅率 {contract_spec.tax_rate:g}（買賣雙方各課）；"
            "報酬為保證金基礎（槓桿），非名目本金報酬"
        )

    return BacktestReport(
        symbol=symbol,
        period_start=str(df.index[0].date() if hasattr(df.index[0], "date") else df.index[0]),
        period_end=str(df.index[-1].date() if hasattr(df.index[-1], "date") else df.index[-1]),
        entry_rule=f"score>={score_threshold}，次日開盤進場",
        hold_days=hold_days,
        n_trades=len(returns),
        win_rate=win_rate,
        avg_net_return=avg_return,
        total_return=total_return,
        max_drawdown=max_dd,
        fee_rate=0.0 if contract_spec else costs.fee_rate,
        tax_rate=contract_spec.tax_rate if contract_spec else costs.tax_rate,
        market="futures" if contract_spec else "equity",
        warnings=warnings,
    )
