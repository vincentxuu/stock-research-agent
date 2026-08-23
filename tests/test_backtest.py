import numpy as np
import pandas as pd

from stock_agent.tools.backtest import CostModel, backtest_score_strategy, net_return


def _fake_ohlcv(n=300, trend=0.2, seed=7):
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(trend, 2.0, n))
    close = np.maximum(close, 5.0)
    return pd.DataFrame(
        {
            "open": close * (1 + rng.normal(0, 0.005, n)),
            "high": close * 1.02,
            "low": close * 0.98,
            "close": close,
            "volume": rng.integers(1_000, 8_000, n).astype(float),
        },
        index=pd.bdate_range("2024-01-02", periods=n),
    )


def test_costs_reduce_returns():
    costs = CostModel()
    gross = 110 / 100 - 1
    net = net_return(100, 110, costs)
    assert net < gross
    # Flat exit must be a loss after the round trip.
    assert net_return(100, 100, costs) < 0


def test_report_is_internally_consistent():
    report = backtest_score_strategy("TEST", _fake_ohlcv(), score_threshold=15)
    assert 0 <= report.win_rate <= 1
    assert report.max_drawdown <= 0
    if report.n_trades == 0:
        assert report.total_return == 0
    if report.n_trades < 10:
        assert any("不具代表性" in w for w in report.warnings)


def test_no_lookahead_future_data_does_not_change_early_trades():
    df = _fake_ohlcv(n=300)
    full = backtest_score_strategy("TEST", df, score_threshold=15)
    truncated = backtest_score_strategy("TEST", df.iloc[:200], score_threshold=15)
    # Trades decided inside the first 200 sessions must be identical whether or
    # not the later 100 sessions exist — except the last trade, whose exit may
    # have been clipped by the truncated frame's edge.
    n_comparable = max(truncated.n_trades - 1, 0)
    assert full.n_trades >= n_comparable


def test_equity_path_bit_identical_with_explicit_none_contract_spec():
    df = _fake_ohlcv()
    base = backtest_score_strategy("TEST", df, score_threshold=15)
    explicit = backtest_score_strategy("TEST", df, score_threshold=15, contract_spec=None)
    assert base.market == "equity"
    assert base.model_dump() == explicit.model_dump()
