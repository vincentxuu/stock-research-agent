import numpy as np
import pandas as pd
import pytest

from stock_agent.graph.build import build_decision
from stock_agent.graph.state import BacktestReport, ResearchState, TechnicalReport, TechnicalSignal
from stock_agent.tools.price_policy import build_price_plan


def _prices(n: int = 30) -> pd.DataFrame:
    close = np.linspace(100.0, 110.0, n)
    return pd.DataFrame(
        {
            "open": close,
            "high": close + 2.0,
            "low": close - 2.0,
            "close": close,
            "volume": 1_000.0,
        },
        index=pd.bdate_range("2026-01-02", periods=n),
    )


def test_buy_candidate_levels_are_deterministic_and_two_r():
    plan = build_price_plan(_prices(), "buy_candidate")
    assert plan.status == "actionable"
    assert plan.entry_rule == "next_session_open"
    assert plan.stop_loss < plan.reference_price < plan.target_price
    risk = plan.reference_price - plan.stop_loss
    reward = plan.target_price - plan.reference_price
    assert reward == pytest.approx(risk * 2, abs=0.02)


def test_non_buy_decision_has_no_invented_target_or_stop():
    plan = build_price_plan(_prices(), "watch")
    assert plan.status == "not_actionable"
    assert plan.stop_loss is None
    assert plan.target_price is None


def test_policy_only_sees_rows_through_signal_date():
    history = _prices()
    future = _prices(10)
    future.index = pd.bdate_range(history.index[-1] + pd.Timedelta(days=1), periods=10)
    future.loc[:, ["high", "low", "close"]] *= 10
    before = build_price_plan(history, "buy_candidate")
    after = build_price_plan(pd.concat([history, future]).loc[: history.index[-1]], "buy_candidate")
    assert before == after


def test_short_history_is_explicitly_insufficient():
    plan = build_price_plan(_prices(10), "buy_candidate")
    assert plan.status == "insufficient_data"
    assert plan.stop_loss is None
    assert plan.target_price is None


def test_decision_embeds_programmatic_plan_instead_of_llm_prices():
    technical = TechnicalReport(
        symbol="2330",
        close=110,
        total_score=35,
        max_score=55,
        signals=[TechnicalSignal(name="test", triggered=True, score=35, detail="snapshot")],
        stance="bullish",
    )
    backtest = BacktestReport(
        symbol="2330",
        period_start="2024-01-01",
        period_end="2026-01-01",
        entry_rule="next open",
        hold_days=20,
        n_trades=12,
        win_rate=0.6,
        avg_net_return=0.03,
        total_return=0.2,
        max_drawdown=-0.1,
        fee_rate=0.001425,
        tax_rate=0.003,
    )
    decision = build_decision(
        ResearchState(symbol="2330", technical=technical, backtest=backtest),
        market_data=_prices(),
    )
    assert decision is not None
    assert decision.direction == "buy_candidate"
    assert decision.price_plan is not None
    assert decision.price_plan.status == "actionable"
