import pandas as pd
import pytest
from pydantic import ValidationError
from test_backtest import _fake_ohlcv

from stock_agent.tools.backtest import backtest_score_strategy, simulate_score_strategy
from stock_agent.tools.futures import (
    FuturesContractSpec,
    FuturesDataError,
    fetch_taiwan_futures,
    futures_round_trip_cost,
    position_pnl_with_margin,
    required_margin,
)

# --- Spec -------------------------------------------------------------------


def test_spec_defaults_and_frozen():
    spec = FuturesContractSpec(symbol="txf", multiplier_twd=200)
    assert spec.symbol == "TXF"
    # Statutory 期交稅 十萬分之2 per side, both sides (see module docstring).
    assert spec.tax_rate == 0.00002
    assert spec.margin_required_twd is None
    with pytest.raises(ValidationError):
        spec.multiplier_twd = 50


@pytest.mark.parametrize(
    "kwargs",
    [
        {"symbol": "", "multiplier_twd": 200},
        {"symbol": "TXF", "multiplier_twd": 0},
        {"symbol": "TXF", "multiplier_twd": -50},
        {"symbol": "TXF", "multiplier_twd": 200, "margin_required_twd": 0},
        {"symbol": "TXF", "multiplier_twd": 200, "fee_per_lot_twd": -1},
        {"symbol": "TXF", "multiplier_twd": 200, "tax_rate": 0.01},
    ],
)
def test_spec_validation_rejects_bad_values(kwargs):
    with pytest.raises(ValidationError):
        FuturesContractSpec(**kwargs)


# --- Fetch (offline via injected client) ------------------------------------


def _row(date, contract, *, close=20000.0, session="position"):
    return {
        "date": date,
        "futures_id": "TX",
        "contract_date": contract,
        "open": close - 10,
        "max": close + 50,
        "min": close - 60,
        "close": close,
        "spread": 5,
        "spread_per": 0.03,
        "volume": 1234.0,
        "settlement_price": close,
        "open_interest": 30000.0,
        "trading_session": session,
    }


def _fake_client(rows_by_id):
    calls = []

    def client(dataset, data_id, start_date, end_date):
        calls.append((dataset, data_id, start_date, end_date))
        return rows_by_id.get(data_id, [])

    return client, calls


def test_fetch_normalizes_columns_and_picks_near_month_regular_session():
    rows = [
        _row("2024-03-04", "202404"),
        _row("2024-03-04", "202405", close=19900.0),  # far month, must be dropped
        _row("2024-03-04", "202404", session="after_market", close=20100.0),
        _row("2024-03-05", "202404", close=20100.0),
    ]
    client, calls = _fake_client({"TX": rows})
    df = fetch_taiwan_futures("TXF", start="2024-03-01", end="2024-03-31", client=client)
    assert [c[0] for c in calls] == ["TaiwanFuturesDaily"]
    assert calls[0][1:] == ("TX", "2024-03-01", "2024-03-31")  # date filtering forwarded
    assert list(df.columns) == ["open", "high", "low", "close", "volume", "open_interest"]
    assert isinstance(df.index, pd.DatetimeIndex)
    assert [d.isoformat()[:10] for d in df.index] == ["2024-03-04", "2024-03-05"]
    assert df["high"].tolist() == [20050.0, 20150.0]
    assert df["low"].tolist() == [19940.0, 20040.0]
    assert df["open_interest"].tolist() == [30000.0, 30000.0]


def test_fetch_raises_clean_error_on_empty_response():
    client, _ = _fake_client({})
    with pytest.raises(FuturesDataError, match="No TaiwanFuturesDaily data for KWF"):
        fetch_taiwan_futures("KWF", start="2024-01-01", end="2024-01-31", client=client)


def test_fetch_raises_on_unexpected_columns():
    client, _ = _fake_client({"TX": [{"date": "2024-03-04", "open": 1.0}]})
    with pytest.raises(FuturesDataError, match="unexpected columns"):
        fetch_taiwan_futures(client=client, start="2024-01-01", end="2024-01-31")


def test_fetch_unknown_symbol_passes_through_verbatim():
    client, calls = _fake_client({})
    with pytest.raises(FuturesDataError):
        fetch_taiwan_futures("TE", start="2024-01-01", end="2024-01-31", client=client)
    assert [c[1] for c in calls] == ["TE"]


# --- Cost model -------------------------------------------------------------


def _txf_spec(**overrides):
    base = {"symbol": "TXF", "multiplier_twd": 200.0, "margin_required_twd": 214000.0}
    base.update(overrides)
    return FuturesContractSpec(**base)


def test_round_trip_cost_exact_hand_computed():
    """TXF long 1 lot, entry 20000 exit 20200.

    Fees: NT$50 × 2 sides = 100.
    Tax: statutory 0.00002 × price × 200 × 1 lot, BOTH sides:
         entry 80.0 + exit 80.8 → 160.8.  Total 260.8 TWD.
    """
    spec = _txf_spec()
    cost = futures_round_trip_cost(spec, 20000.0, 20200.0)
    assert cost == 2 * 50.0 + 0.00002 * 200.0 * 1 * (20000.0 + 20200.0)
    assert cost == pytest.approx(260.8, abs=1e-9)


def test_cost_scales_linearly_with_lots():
    spec = _txf_spec()
    one = futures_round_trip_cost(spec, 20000.0, 20200.0, lots=1)
    three = futures_round_trip_cost(spec, 20000.0, 20200.0, lots=3)
    assert three == 3 * one


def test_position_pnl_long_exact_and_margin_denominator():
    spec = _txf_spec()
    pnl = position_pnl_with_margin(spec, 20000.0, 20200.0, lots=1, direction="long")
    assert pnl.gross_pnl_twd == 40000.0  # (20200 − 20000) points × NT$200
    assert pnl.cost_twd == futures_round_trip_cost(spec, 20000.0, 20200.0)
    assert pnl.net_pnl_twd == pnl.gross_pnl_twd - pnl.cost_twd
    assert pnl.margin_twd == 214000.0
    # % return is MARGIN-based (leveraged), not notional-based.
    assert pnl.return_on_margin == (40000.0 - pnl.cost_twd) / 214000.0
    assert pnl.return_on_margin > (pnl.gross_pnl_twd - pnl.cost_twd) / (
        20000.0 * 200.0
    )  # leveraged return exceeds notional return


def test_position_pnl_short_direction_flips_sign():
    pnl = position_pnl_with_margin(_txf_spec(), 20000.0, 20200.0, direction="short")
    assert pnl.gross_pnl_twd == -40000.0
    assert pnl.net_pnl_twd == -40000.0 - pnl.cost_twd


def test_required_margin_leverage_fallback_and_error():
    spec = _txf_spec(margin_required_twd=None)
    assert required_margin(spec, 20000.0, leverage=10) == 20000.0 * 200.0 / 10
    with pytest.raises(ValueError, match="leverage"):
        required_margin(spec, 20000.0)
    with pytest.raises(ValueError, match="leverage"):
        required_margin(spec, 20000.0, leverage=0)


# --- Backtest integration ---------------------------------------------------


def test_backtest_futures_path_trades_costs_and_labels():
    df = _fake_ohlcv()
    spec = _txf_spec()
    report = backtest_score_strategy("TEST", df, score_threshold=15, contract_spec=spec)
    trades = simulate_score_strategy(df, score_threshold=15, contract_spec=spec)
    assert report.market == "futures"
    assert report.tax_rate == spec.tax_rate
    assert report.n_trades == len(trades)
    assert trades, "synthetic trending series should trigger at least one trade"
    assert any("保證金基礎" in w for w in report.warnings)

    trade = trades[0]
    entry_px = float(df["open"].iloc[trade.entry_i])
    exit_px = float(df["close"].iloc[trade.exit_i])
    expected = (
        (exit_px - entry_px) * 200.0
        - (2 * spec.fee_per_lot_twd + spec.tax_rate * 200.0 * (entry_px + exit_px))
    ) / spec.margin_required_twd
    assert trade.net_return == expected
