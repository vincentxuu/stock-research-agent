from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from stock_agent import llm
from stock_agent.graph import build as build_module
from stock_agent.graph.state import (
    BacktestReport,
    FundamentalReport,
    ResearchState,
    SentimentReport,
    TechnicalReport,
    TechnicalSignal,
)
from stock_agent.tools.market_data import MarketDataError


def _technical_report() -> TechnicalReport:
    return TechnicalReport(
        symbol="2330",
        close=100.0,
        total_score=35,
        max_score=55,
        signals=[
            TechnicalSignal(name="RSI", triggered=True, score=20, detail="RSI=25"),
            TechnicalSignal(name="EMA", triggered=True, score=15, detail="EMA20 > EMA60"),
            TechnicalSignal(name="volume", triggered=False, score=0, detail="量比=1.0x"),
        ],
        stance="bullish",
    )


def _backtest(expectancy: float = 0.03) -> BacktestReport:
    return BacktestReport(
        symbol="2330",
        period_start="2024-01-01",
        period_end="2026-01-01",
        entry_rule="score>=25，次日開盤進場",
        hold_days=20,
        n_trades=12,
        win_rate=0.6,
        avg_net_return=expectancy,
        total_return=0.2,
        max_drawdown=-0.1,
        fee_rate=0.001425,
        tax_rate=0.003,
    )


def _fundamentals() -> FundamentalReport:
    return FundamentalReport(
        symbol="2330",
        revenue_month="2026-07",
        revenue_yoy=0.1,
        inst_net_buy_20d=1_000,
        inst_trend="buying",
    )


def _sentiment(method: str = "llm") -> SentimentReport:
    return SentimentReport(
        symbol="2330",
        n_posts=1,
        positive=1,
        negative=0,
        neutral=0,
        score=1.0,
        method=method,
        llm_provider="anthropic_api" if method == "llm" else None,
        llm_model="cheap" if method == "llm" else None,
    )


def _patch_successful_data(monkeypatch, *, expectancy: float = 0.03) -> None:
    market_frame = object()
    monkeypatch.setattr(build_module, "fetch_ohlcv", lambda *args, **kwargs: market_frame)
    monkeypatch.setattr(build_module, "score_technicals", lambda *args: _technical_report())
    monkeypatch.setattr(
        build_module,
        "backtest_score_strategy",
        lambda *args, **kwargs: _backtest(expectancy),
    )
    monkeypatch.setattr(build_module, "fetch_fundamentals", lambda symbol: _fundamentals())
    monkeypatch.setattr(build_module, "load_decision_log", lambda *args: ([], []))


def test_graph_success_fans_in_outputs_and_llm_provenance(monkeypatch, tmp_path):
    _patch_successful_data(monkeypatch)
    analyst_generation = llm.GenerationResult(
        "[1]",
        "anthropic_api",
        "cheap",
        "analyst",
        usage=llm.Usage(input_tokens=10, output_tokens=2),
        cost_usd=0.001,
    )
    monkeypatch.setattr(build_module, "load_cached_posts", lambda symbol: [{"text": "看多"}])
    monkeypatch.setattr(
        build_module,
        "analyze_sentiment_with_trace",
        lambda *args, **kwargs: (_sentiment(), analyst_generation),
    )
    monkeypatch.setattr(
        llm,
        "generate_result",
        lambda *args, **kwargs: llm.GenerationResult(
            "LLM research report",
            "claude_cli",
            "deep",
            "synthesis",
            usage=llm.Usage(input_tokens=20, output_tokens=4),
            cost_usd=0.002,
        ),
    )

    result = build_module.build_graph().invoke(
        ResearchState(symbol="2330", decision_log_dir=str(tmp_path))
    )

    assert result["technical"].symbol == "2330"
    assert result["sentiment"].method == "llm"
    assert result["fundamental"].inst_trend == "buying"
    assert result["backtest"].n_trades == 12
    assert result["reflection"].matured_decisions == 0
    assert result["decision"].direction == "buy_candidate"
    assert result["report"] == "LLM research report"
    calls = {(call.role, call.provider, call.status) for call in result["llm_calls"]}
    assert calls == {
        ("analyst", "anthropic_api", "success"),
        ("synthesis", "claude_cli", "success"),
    }


def test_graph_provider_unavailable_degrades_to_lexicon_and_template(monkeypatch, tmp_path):
    _patch_successful_data(monkeypatch)
    monkeypatch.setattr(build_module, "load_cached_posts", lambda symbol: [{"text": "看多"}])

    def unavailable(prompt, *, role="synthesis", **kwargs):
        model = "cheap" if role == "analyst" else "deep"
        return llm.GenerationResult(None, None, model, role, status="unavailable")

    monkeypatch.setattr(llm, "generate_result", unavailable)
    result = build_module.build_graph().invoke(
        ResearchState(symbol="2330", decision_log_dir=str(tmp_path))
    )

    assert result["sentiment"].method == "lexicon"
    assert "規則式，未經 LLM 潤飾" in result["report"]
    assert result["decision"].direction == "buy_candidate"
    assert {(call.role, call.status) for call in result["llm_calls"]} == {
        ("analyst", "unavailable"),
        ("synthesis", "unavailable"),
    }


def test_negative_expectancy_cannot_surface_an_optimistic_llm_report(monkeypatch, tmp_path):
    _patch_successful_data(monkeypatch, expectancy=-0.02)
    monkeypatch.setattr(build_module, "load_cached_posts", lambda symbol: [])
    monkeypatch.setattr(
        llm,
        "generate_result",
        lambda *args, **kwargs: llm.GenerationResult(
            "ROGUE OPTIMISTIC BUY RECOMMENDATION",
            "anthropic_api",
            "deep",
            "synthesis",
        ),
    )

    result = build_module.build_graph().invoke(
        ResearchState(symbol="2330", decision_log_dir=str(tmp_path))
    )

    assert result["decision"].direction == "watch"
    assert result["decision"].backtest_expectancy == -0.02
    assert "期望值為負" in result["decision"].counterpoint
    assert "ROGUE OPTIMISTIC" not in result["report"]
    assert "規則式，未經 LLM 潤飾" in result["report"]


def test_uncited_numeric_llm_claim_falls_back_to_verified_template(monkeypatch, tmp_path):
    _patch_successful_data(monkeypatch, expectancy=0.03)
    monkeypatch.setattr(build_module, "load_cached_posts", lambda symbol: [])
    monkeypatch.setattr(
        llm,
        "generate_result",
        lambda *args, **kwargs: llm.GenerationResult(
            "建議目標價 999 元",
            "anthropic_api",
            "deep",
            "synthesis",
        ),
    )

    result = build_module.build_graph().invoke(
        ResearchState(symbol="2330", decision_log_dir=str(tmp_path))
    )

    assert "999" not in result["report"]
    assert "規則式，未經 LLM 潤飾" in result["report"]
    assert result["report_validation"].status == "fallback"
    assert result["report_validation"].violations
    assert any("snapshot citation" in error for error in result["errors"])


def test_concurrent_same_symbol_runs_keep_their_own_market_snapshot(monkeypatch, tmp_path):
    frames = iter(
        [
            pd.DataFrame(
                {
                    "open": [close] * 40,
                    "high": [close + 2] * 40,
                    "low": [close - 2] * 40,
                    "close": [close] * 40,
                    "volume": [1_000] * 40,
                },
                index=pd.bdate_range("2026-01-01", periods=40),
            )
            for close in (100.0, 200.0)
        ]
    )
    fetch_lock = threading.Lock()
    score_barrier = threading.Barrier(2)

    def fetch(*args, **kwargs):
        with fetch_lock:
            return next(frames)

    def score(symbol, frame):
        score_barrier.wait(timeout=5)
        return _technical_report().model_copy(update={"close": float(frame["close"].iloc[-1])})

    monkeypatch.setattr(build_module, "fetch_ohlcv", fetch)
    monkeypatch.setattr(build_module, "score_technicals", score)
    monkeypatch.setattr(
        build_module,
        "backtest_score_strategy",
        lambda *args, **kwargs: _backtest(0.03),
    )
    monkeypatch.setattr(build_module, "fetch_fundamentals", lambda symbol: _fundamentals())
    monkeypatch.setattr(build_module, "load_cached_posts", lambda symbol: [])
    monkeypatch.setattr(build_module, "load_decision_log", lambda *args: ([], []))
    monkeypatch.setattr(
        llm,
        "generate_result",
        lambda *args, **kwargs: llm.GenerationResult(
            None, None, "deep", "synthesis", status="disabled"
        ),
    )

    def run():
        return build_module.build_graph().invoke(
            ResearchState(symbol="2330", decision_log_dir=str(tmp_path))
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: run(), range(2)))

    observed = sorted(
        (result["technical"].close, result["decision"].price_plan.reference_price)
        for result in results
    )
    assert observed == [(100.0, 100.0), (200.0, 200.0)]


def test_invalid_symbol_market_data_failure_still_returns_structured_result(
    monkeypatch, tmp_path
):
    def no_market_data(*args, **kwargs):
        raise MarketDataError("No OHLCV data for BAD")

    monkeypatch.setattr(build_module, "fetch_ohlcv", no_market_data)
    monkeypatch.setattr(
        build_module,
        "score_technicals",
        lambda *args: (_ for _ in ()).throw(AssertionError("must not score missing data")),
    )
    monkeypatch.setattr(build_module, "load_cached_posts", lambda symbol: [])
    monkeypatch.setattr(
        build_module,
        "fetch_fundamentals",
        lambda symbol: FundamentalReport(symbol=symbol, notes=["資料源無資料"]),
    )
    monkeypatch.setattr(build_module, "load_decision_log", lambda *args: ([], []))
    monkeypatch.setattr(
        llm,
        "generate_result",
        lambda *args, **kwargs: llm.GenerationResult(
            None, None, "deep", "synthesis", status="unavailable"
        ),
    )

    result = build_module.build_graph().invoke(
        ResearchState(symbol="BAD", decision_log_dir=str(tmp_path))
    )

    assert result["decision"] is None
    assert result.get("technical") is None
    assert result.get("backtest") is None
    assert result["fundamental"].symbol == "BAD"
    assert result["errors"] == ["No OHLCV data for BAD"]
    assert result["report"].startswith("資料不足，無法產出報告。錯誤：")
    assert [(call.role, call.status) for call in result["llm_calls"]] == [
        ("synthesis", "unavailable")
    ]
