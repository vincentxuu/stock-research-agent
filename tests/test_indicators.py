import numpy as np
import pandas as pd

from stock_agent.tools.indicators import rsi, score_technicals


def _fake_ohlcv(n=120, trend=0.3):
    rng = np.random.default_rng(42)
    close = 100 + np.cumsum(rng.normal(trend, 1.5, n))
    df = pd.DataFrame(
        {
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": rng.integers(1_000, 5_000, n).astype(float),
        }
    )
    return df


def test_rsi_bounds():
    df = _fake_ohlcv()
    values = rsi(df["close"]).dropna()
    assert ((values >= 0) & (values <= 100)).all()


def test_score_report_shape():
    report = score_technicals("2330", _fake_ohlcv())
    assert report.symbol == "2330"
    assert 0 <= report.total_score <= report.max_score
    assert len(report.signals) == 3
    assert report.stance in {"bullish", "neutral", "bearish"}
    assert all(signal.triggered or signal.score == 0 for signal in report.signals)
