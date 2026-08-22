from pathlib import Path

import numpy as np
import pandas as pd

from stock_agent.eval import GoldenCase, evaluate_case, load_cases, run_eval


def _ohlcv() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    close = 100 + np.cumsum(rng.normal(0.1, 0.8, 140))
    return pd.DataFrame(
        {
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": rng.integers(1_000, 5_000, 140).astype(float),
        },
        index=pd.bdate_range("2024-01-02", periods=140),
    )


def test_historical_prediction_does_not_see_future_prices():
    base = _ohlcv()
    as_of_i = 100
    up, down = base.copy(), base.copy()
    up.iloc[as_of_i + 1 :, up.columns.get_loc("close")] *= 1.2
    down.iloc[as_of_i + 1 :, down.columns.get_loc("close")] *= 0.8
    as_of = base.index[as_of_i].date().isoformat()

    up_result = evaluate_case(
        GoldenCase(id="up", symbol="TEST", as_of=as_of, expected_outcome="up"), up
    )
    down_result = evaluate_case(
        GoldenCase(id="down", symbol="TEST", as_of=as_of, expected_outcome="down"), down
    )

    assert up_result.predicted_direction == down_result.predicted_direction
    assert up_result.technical_score == down_result.technical_score
    assert up_result.realized_outcome == "up"
    assert down_result.realized_outcome == "down"


def test_summary_excludes_stale_labels_from_accuracy():
    df = _ohlcv()
    as_of = df.index[100].date().isoformat()
    realized = evaluate_case(
        GoldenCase(id="probe", symbol="TEST", as_of=as_of, expected_outcome="flat"), df
    ).realized_outcome
    stale = {"up": "down", "flat": "up", "down": "up"}[realized]
    cases = [
        GoldenCase(id="valid", symbol="TEST", as_of=as_of, expected_outcome=realized),
        GoldenCase(id="stale", symbol="TEST", as_of=as_of, expected_outcome=stale),
    ]
    summary = run_eval(cases, lambda _: df)
    assert summary.valid_cases == 1
    assert summary.inconsistent_labels == ["stale"]


def test_repository_has_ten_unique_golden_cases():
    cases = load_cases(Path("evals/golden_cases.jsonl"))
    assert len(cases) == 10
