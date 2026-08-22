import json

from stock_agent.tools import fundamental as fund_mod
from stock_agent.tools.fundamental import fetch_fundamentals
from stock_agent.tools.sentiment import analyze_sentiment, load_cached_posts


def test_sentiment_lexicon_classification():
    posts = [
        {"text": "台積電看多，法說會利多，目標價上調"},
        {"text": "這檔要崩了，快賣出，破底了"},
        {"text": "今天天氣不錯"},
    ]
    report = analyze_sentiment("2330", posts, use_llm=False)
    assert (report.positive, report.negative, report.neutral) == (1, 1, 1)
    assert report.method == "lexicon"
    assert report.score == 0.0


def test_sentiment_empty_cache_returns_structure(tmp_path):
    assert load_cached_posts("9999", cache_dir=tmp_path) == []
    report = analyze_sentiment("9999", [])
    assert report.method == "none"
    assert report.n_posts == 0


def test_sentiment_cache_roundtrip(tmp_path):
    (tmp_path / "2330.json").write_text(
        json.dumps([{"text": "看多"}], ensure_ascii=False), encoding="utf-8"
    )
    assert len(load_cached_posts("2330", cache_dir=tmp_path)) == 1


def test_fundamental_parses_revenue_and_chips(monkeypatch):
    def fake_get(dataset, symbol, start_date):
        if dataset == "TaiwanStockMonthRevenue":
            return [
                {"revenue_year": 2025, "revenue_month": 7, "revenue": 100},
                {"revenue_year": 2026, "revenue_month": 7, "revenue": 120},
            ]
        return [
            {"date": "2026-08-20", "buy": 900, "sell": 100},
            {"date": "2026-08-21", "buy": 800, "sell": 200},
        ]

    monkeypatch.setattr(fund_mod, "_get", fake_get)
    report = fetch_fundamentals("2330")
    assert report.revenue_month == "2026-07"
    assert abs(report.revenue_yoy - 0.2) < 1e-9
    assert report.inst_net_buy_20d == 1400
    assert report.inst_trend == "buying"
    assert report.notes == []


def test_fundamental_degrades_to_notes(monkeypatch):
    def boom(dataset, symbol, start_date):
        raise RuntimeError("FinMind down")

    monkeypatch.setattr(fund_mod, "_get", boom)
    report = fetch_fundamentals("2330")
    assert report.inst_trend == "unknown"
    assert len(report.notes) == 2
