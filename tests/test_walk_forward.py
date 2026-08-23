import json

import numpy as np
import pandas as pd
import pytest

from stock_agent.tools import backtest as backtest_module
from stock_agent.tools.backtest import simulate_score_strategy
from stock_agent.tools.walk_forward import (
    RunCard,
    WalkForwardConfig,
    walk_forward_run,
    write_run_card,
)


def _ohlcv(n: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(31)
    close = 100 + np.cumsum(rng.normal(0.15, 1.0, n))
    return pd.DataFrame(
        {
            "open": close * (1 + rng.normal(0, 0.002, n)),
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": rng.integers(1_000, 7_000, n).astype(float),
        },
        index=pd.bdate_range("2023-01-02", periods=n),
    )


def _config() -> WalkForwardConfig:
    return WalkForwardConfig(
        train_sessions=80,
        test_sessions=30,
        step_sessions=30,
        thresholds=[15, 25],
        hold_days=5,
    )


def test_fold_boundaries_are_exact_and_oos_windows_do_not_overlap():
    card = walk_forward_run("TEST", _ohlcv(), _config(), created_at="2026-08-22T12:00:00+08:00")
    assert len(card.folds) == 5
    for current, following in zip(card.folds, card.folds[1:], strict=False):
        assert pd.Timestamp(current.train_end) < pd.Timestamp(current.test_start)
        assert pd.Timestamp(current.test_end) < pd.Timestamp(following.test_start)
    for fold in card.folds:
        assert all(
            fold.test_start
            <= trade.signal_date
            < trade.entry_date
            <= trade.exit_date
            <= fold.test_end
            for trade in fold.test_trades
        )


def test_future_mutation_does_not_change_completed_fold():
    original = _ohlcv()
    changed = original.copy()
    changed.iloc[110:, changed.columns.get_loc("close")] *= 3
    changed.iloc[110:, changed.columns.get_loc("volume")] *= 4
    first = walk_forward_run(
        "TEST", original, _config(), created_at="2026-08-22T12:00:00+08:00"
    ).folds[0]
    mutated = walk_forward_run(
        "TEST", changed, _config(), created_at="2026-08-22T12:00:00+08:00"
    ).folds[0]
    assert first == mutated


def test_incomplete_tail_trade_is_not_shortened(monkeypatch):
    data = _ohlcv(100)

    def fake_factors(df):
        scores = pd.Series(0, index=df.index)
        scores.iloc[[60, 61, 95]] = 50
        return pd.DataFrame({"score": scores}, index=df.index)

    monkeypatch.setattr(backtest_module, "factor_frame", fake_factors)
    trades = simulate_score_strategy(
        data,
        score_threshold=25,
        hold_days=5,
        signal_start=60,
        signal_end=95,
        require_full_horizon=True,
    )
    assert [(trade.signal_i, trade.entry_i, trade.exit_i) for trade in trades] == [(60, 61, 65)]


def test_short_history_returns_serializable_warning_card(tmp_path):
    card = walk_forward_run("TEST", _ohlcv(90), _config(), created_at="2026-08-22T12:00:00+08:00")
    assert card.folds == []
    assert card.out_of_sample_n_trades == 0
    assert card.warnings
    path = write_run_card(card, tmp_path / "nested")
    restored = RunCard.model_validate_json(path.read_text(encoding="utf-8"))
    assert restored == card
    assert json.loads(path.read_text(encoding="utf-8"))["schema_version"] == 1


def test_overlapping_test_windows_are_rejected():
    config = _config().model_copy(update={"step_sessions": 21})
    with pytest.raises(ValueError, match="avoid overlapping OOS folds"):
        walk_forward_run("TEST", _ohlcv(), config)
