"""籌碼分析師離線測試：transport 以 monkeypatch 注入（比照 test_analysts.py）。"""

import re

import pytest
import requests

from stock_agent.graph.state import ChipsReport
from stock_agent.tools import chips as chips_mod
from stock_agent.tools.chips import (
    DATASET_INSTITUTIONAL,
    DATASET_MARGIN,
    DATASET_SECURITIES_LENDING,
    build_chips_facts,
    fetch_chips,
    run_chips_analyst,
)

FACT_ID_RE = re.compile(r"^[a-z][a-z0-9_]*(?:\.[a-z0-9_]+)+$")
AS_OF = chips_mod.date(2026, 8, 23)


def _session_dates(n):
    """n 個連續（略過週末不影響測試）交易日字串，起始 2026-07-01。"""
    base = chips_mod.date(2026, 7, 1)
    return [(base + chips_mod.timedelta(days=i)).isoformat() for i in range(n)]


def _inst_rows(*, buyer="外資及陸資"):
    """20 sessions × 三種法人；指定類別天天買超、其餘賣超。"""
    rows = []
    for d in _session_dates(20):
        for name in ("外資及陸資", "投信", "自營商"):
            net = 2000 if name == buyer else -500
            rows.append(
                {
                    "date": d,
                    "stock_id": "2330",
                    "name": name,
                    "buy": max(net, 0),
                    "sell": max(-net, 0),
                }
            )
    return rows


def _margin_rows():
    """21 sessions：融資餘額 1,000,000 → 1,100,000；融券 200,000 → 180,000。"""
    rows = []
    balances = [1_000_000 + i * 5_000 for i in range(21)]
    shorts = [200_000 - i * 1_000 for i in range(21)]
    for d, m, s in zip(_session_dates(21), balances, shorts, strict=True):
        rows.append(
            {
                "date": d,
                "stock_id": "2330",
                "MarginPurchaseTodayBalance": m,
                "ShortSaleTodayBalance": s,
            }
        )
    return rows


def _lending_rows():
    return [
        {"date": d, "stock_id": "2330", "transaction_type": "議借", "volume": 10_000}
        for d in _session_dates(20)
    ]


def _patch_all(monkeypatch, inst=None, margin=None, lending=None, fail=()):
    calls = []

    def fake_get(dataset, symbol, start_date):
        calls.append((dataset, symbol, start_date))
        payload = {
            DATASET_INSTITUTIONAL: inst,
            DATASET_MARGIN: margin,
            DATASET_SECURITIES_LENDING: lending,
        }[dataset]
        if dataset in fail:
            raise requests.RequestException(f"boom {dataset}")
        return payload

    monkeypatch.setattr(chips_mod, "_get", fake_get)
    return calls


# --- Happy path --------------------------------------------------------------


def test_fetch_chips_happy_path(monkeypatch):
    _patch_all(
        monkeypatch,
        inst=_inst_rows(),
        margin=_margin_rows(),
        lending=_lending_rows(),
    )
    report = fetch_chips("2330", as_of=AS_OF)
    assert isinstance(report, ChipsReport)
    assert report.symbol == "2330"
    assert report.as_of == AS_OF.isoformat()
    # 外資 20 天每天 +2000；投信/自營商各 -500/天（合計每日 +1000）。
    assert report.foreign_net_20d == pytest.approx(40_000)
    assert report.trust_net_20d == pytest.approx(-10_000)
    assert report.dealer_net_20d == pytest.approx(-10_000)
    # 外資天天買超（20/20 ≥ 60%）→ buying。
    assert report.trend == "buying"
    # 融資：最後一天 1,100,000 − 視窗基準（第 1 天 1,000,000，21 筆取 -21）。
    assert report.margin_balance_change == pytest.approx(100_000)
    assert report.short_margin_change == pytest.approx(-20_000)
    assert report.borrow_sell_20d == pytest.approx(200_000)
    assert report.notes == []


def test_run_chips_analyst_wraps_report(monkeypatch):
    _patch_all(monkeypatch, inst=_inst_rows(), margin=[], lending=[])
    result = run_chips_analyst("2330")
    assert set(result) == {"chips"}
    assert isinstance(result["chips"], ChipsReport)


# --- Partial degradation ------------------------------------------------------


def test_partial_degradation_keeps_other_datasets(monkeypatch):
    _patch_all(monkeypatch, inst=_inst_rows(), fail=(DATASET_MARGIN,))
    report = fetch_chips("2330", as_of=AS_OF)
    assert report.foreign_net_20d == pytest.approx(40_000)
    assert report.margin_balance_change is None
    assert report.short_margin_change is None
    assert any("融資融券" in n for n in report.notes)


def test_total_failure_degrades_to_notes_without_crash(monkeypatch):
    _patch_all(
        monkeypatch,
        fail=(DATASET_INSTITUTIONAL, DATASET_MARGIN, DATASET_SECURITIES_LENDING),
    )
    report = fetch_chips("2330", as_of=AS_OF)
    assert report.foreign_net_20d is None
    assert report.trend == "unknown"
    assert len(report.notes) == 3


def test_finmind_error_payload_degrades_to_note(monkeypatch):
    def fake_get(dataset, symbol, start_date):
        raise RuntimeError(f"FinMind {dataset}: quota exceeded")

    monkeypatch.setattr(chips_mod, "_get", fake_get)
    report = fetch_chips("2330", as_of=AS_OF)
    assert all("quota exceeded" in n for n in report.notes)


# --- Empty payload ------------------------------------------------------------


def test_empty_payload_returns_valid_structure(monkeypatch):
    _patch_all(monkeypatch, inst=[], margin=[], lending=[])
    report = fetch_chips("2330", as_of=AS_OF)
    assert report.foreign_net_20d is None
    assert report.trust_net_20d is None
    assert report.dealer_net_20d is None
    assert report.trend == "unknown"
    assert report.margin_balance_change is None
    assert report.borrow_sell_20d is None
    assert report.notes == []


# --- Point-in-time discipline --------------------------------------------------


def test_queries_only_look_back_from_as_of(monkeypatch):
    calls = _patch_all(
        monkeypatch,
        inst=_inst_rows(),
        margin=_margin_rows(),
        lending=_lending_rows(),
    )
    fetch_chips("2330", as_of=AS_OF)
    datasets = {c[0] for c in calls}
    assert datasets == {DATASET_INSTITUTIONAL, DATASET_MARGIN, DATASET_SECURITIES_LENDING}
    for _, _, start_date in calls:
        assert start_date <= AS_OF.isoformat()


def test_trend_mixed_and_selling_thresholds():
    dates = _session_dates(20)
    mixed = [{"date": d, "buy": 100, "sell": 0} for d in dates[:11]] + [
        {"date": d, "buy": 0, "sell": 100} for d in dates[11:]
    ]
    assert chips_mod._flow_trend(chips_mod._daily_nets(mixed)) == "mixed"
    selling = [{"date": d, "buy": 0, "sell": 100} for d in dates]
    assert chips_mod._flow_trend(chips_mod._daily_nets(selling)) == "selling"


# --- Evidence facts ------------------------------------------------------------


def test_build_chips_facts_ids_valid_unique_and_skip_none():
    report = ChipsReport(
        symbol="2330",
        as_of="2026-08-23",
        foreign_net_20d=20_000.0,
        trust_net_20d=-10_000.0,
        dealer_net_20d=None,
        trend="buying",
        margin_balance_change=100_000.0,
        short_margin_change=None,
        borrow_sell_20d=200_000.0,
    )
    facts = build_chips_facts(report)
    ids = [f.id for f in facts]
    assert all(FACT_ID_RE.match(fid) for fid in ids)
    assert len(ids) == len(set(ids))
    assert "chips.dealer_net_20d" not in ids  # None 值不得進 snapshot
    by_id = {f.id: f for f in facts}
    assert by_id["chips.trend"].value == "buying"
    assert by_id["chips.foreign_net_20d"].value == 20_000.0
