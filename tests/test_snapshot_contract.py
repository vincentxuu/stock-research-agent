from __future__ import annotations

import math

import pandas as pd
import pytest
from pydantic import ValidationError

from stock_agent.graph.state import (
    BacktestReport,
    Decision,
    EvidenceFact,
    FundamentalReport,
    MarketDataSnapshot,
    ResearchState,
    SentimentReport,
    TechnicalReport,
    TechnicalSignal,
)
from stock_agent.tools.snapshot import (
    build_market_data_snapshot,
    render_evidence_manifest,
    validate_and_render_report,
)


def _state() -> ResearchState:
    return ResearchState(
        symbol="2330",
        technical=TechnicalReport(
            symbol="2330",
            close=100.0,
            total_score=20,
            max_score=55,
            signals=[
                TechnicalSignal(
                    name="RSI(14) 超賣回升",
                    triggered=True,
                    score=20,
                    detail="UNTRUSTED DETAIL 999",
                )
            ],
            stance="neutral",
        ),
        sentiment=SentimentReport(
            symbol="2330",
            n_posts=2,
            positive=1,
            negative=0,
            neutral=1,
            score=0.5,
            method="lexicon",
            top_snippets=["UNTRUSTED SNIPPET 888"],
        ),
        fundamental=FundamentalReport(
            symbol="2330",
            revenue_month="2026-07",
            revenue_yoy=0.1,
            inst_net_buy_20d=1_000,
            inst_trend="buying",
            notes=["UNTRUSTED NOTE 777"],
        ),
        backtest=BacktestReport(
            symbol="2330",
            period_start="2024-01-01",
            period_end="2026-01-01",
            entry_rule="UNTRUSTED RULE 666",
            hold_days=20,
            n_trades=12,
            win_rate=0.6,
            avg_net_return=0.03,
            total_return=0.2,
            max_drawdown=-0.1,
            fee_rate=0.001425,
            tax_rate=0.003,
            warnings=["UNTRUSTED WARNING 555"],
        ),
        decision=Decision(
            symbol="2330",
            as_of="2026-08-22",
            direction="watch",
            confidence=0.47,
            technical_score=20,
            backtest_win_rate=0.6,
            backtest_expectancy=0.03,
            key_reasons=["UNTRUSTED REASON 444"],
            counterpoint="UNTRUSTED COUNTERPOINT 333",
        ),
    )


def _market_frame(*, reverse_columns: bool = False) -> pd.DataFrame:
    columns = {
        "open": [98.0, 99.0],
        "high": [101.0, 102.0],
        "low": [97.0, 98.0],
        "close": [99.0, 100.0],
        "volume": [900.0, 1_000.0],
    }
    if reverse_columns:
        columns = dict(reversed(columns.items()))
    return pd.DataFrame(columns, index=pd.to_datetime(["2026-08-21", "2026-08-22"]))


def test_snapshot_hash_is_deterministic_and_column_order_independent():
    first = build_market_data_snapshot(_state(), _market_frame())
    second = build_market_data_snapshot(_state(), _market_frame(reverse_columns=True))

    assert first.snapshot_id == second.snapshot_id
    assert first.source_hashes == second.source_hashes
    assert [fact.id for fact in first.facts] == sorted(fact.id for fact in first.facts)
    assert len(first.snapshot_id) == 64


def test_snapshot_excludes_all_untrusted_free_text():
    snapshot = build_market_data_snapshot(_state(), _market_frame())
    serialized = snapshot.model_dump_json()

    assert "UNTRUSTED" not in serialized
    assert "top_snippets" not in serialized
    assert "notes" not in serialized
    assert "detail" not in serialized
    assert "key_reasons" not in serialized
    assert "counterpoint" not in serialized
    assert "entry_rule" not in serialized
    assert "warnings" not in serialized
    assert {"technical.close", "sentiment.score", "fundamental.revenue_yoy"} <= {
        fact.id for fact in snapshot.facts
    }


def test_manifest_and_valid_report_render_exact_snapshot_values():
    snapshot = build_market_data_snapshot(_state(), _market_frame())
    manifest = render_evidence_manifest(snapshot)
    content = "收盤為 {{technical.close}}，回測勝率為 {{backtest.win_rate}}。"

    rendered, validation = validate_and_render_report(content, snapshot)

    assert "{{technical.close}} = 100.00" in manifest
    assert rendered == (
        "收盤為 100.00 [technical.close]，"
        "回測勝率為 60.00% [backtest.win_rate]。"
    )
    assert validation.status == "verified"
    assert validation.cited_fact_ids == ["technical.close", "backtest.win_rate"]
    assert validation.violations == []


@pytest.mark.parametrize(
    ("content", "violation"),
    [
        ("模型自行聲稱目標價 999 元。", "bare Arabic digit"),
        ("收盤為 {{technical.unknown}}。", "unknown evidence IDs"),
        ("收盤為 {{technical-close}}。", "malformed evidence placeholder"),
        ("模型自行聲稱勝率百分之五十。", "Chinese quantity"),
        ("預期上漲兩成。", "Chinese quantity"),
    ],
)
def test_invalid_llm_numbers_or_placeholders_force_fallback(content: str, violation: str):
    snapshot = build_market_data_snapshot(_state())

    rendered, validation = validate_and_render_report(content, snapshot)

    assert rendered is None
    assert validation.status == "fallback"
    assert any(violation in item for item in validation.violations)


def test_nonfinite_evidence_is_rejected():
    with pytest.raises(ValidationError, match="finite"):
        EvidenceFact(
            id="technical.close",
            category="technical",
            source_field="technical.close",
            value=math.inf,
            unit="price",
            display="inf",
        )

    state = _state()
    state.technical.close = math.nan
    with pytest.raises(ValidationError, match="finite"):
        build_market_data_snapshot(state)


def test_duplicate_fact_ids_are_rejected():
    fact = EvidenceFact(
        id="technical.close",
        category="technical",
        source_field="technical.close",
        value=100.0,
        unit="price",
        display="100.00",
    )

    with pytest.raises(ValidationError, match="unique"):
        MarketDataSnapshot(
            symbol="2330",
            as_of="2026-08-22",
            snapshot_id="0" * 64,
            facts=[fact, fact.model_copy()],
            source_hashes={},
        )
