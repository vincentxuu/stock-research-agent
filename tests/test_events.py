"""事件監控離線測試：transport 以 monkeypatch 注入；PIT 紀律重點覆蓋。"""

import re

import requests

from stock_agent.graph.state import EventReport
from stock_agent.tools import events as events_mod
from stock_agent.tools.events import (
    DATASET_CONFERENCE,
    DATASET_DISPOSITION,
    DATASET_DIVIDEND,
    build_event_facts,
    fetch_events,
    run_events_monitor,
)

FACT_ID_RE = re.compile(r"^[a-z][a-z0-9_]*(?:\.[a-z0-9_]+)+$")
AS_OF = events_mod.date(2026, 8, 23)


def _disposition_row(*, announced="2026-08-01", period_start="2026-08-03", period_end="2026-09-15"):
    return {
        "date": announced,
        "stock_id": "2330",
        "stock_name": "台積電",
        "disposition_cnt": 1,
        "condition": "連續三日被動賣出",
        "measure": "預收款券",
        "period_start": period_start,
        "period_end": period_end,
    }


def _dividend_row(*, cash_ex="2026-09-01", stock_ex="", announcement="2026-06-01"):
    return {
        "date": announcement or "2026-06-01",
        "stock_id": "2330",
        "year": "2025",
        "CashEarningsDistribution": 2.5,
        "CashStatutorySurplus": 0.5,
        "StockEarningsDistribution": 0.8,
        "StockStatutorySurplus": 0.0,
        "CashExDividendTradingDate": cash_ex,
        "StockExDividendTradingDate": stock_ex,
        "AnnouncementDate": announcement,
    }


def _patch_all(monkeypatch, disposition=None, dividend=None, conference=None, fail=()):
    calls = []

    def fake_get(dataset, symbol, start_date):
        calls.append((dataset, symbol, start_date))
        payload = {
            DATASET_DISPOSITION: disposition,
            DATASET_DIVIDEND: dividend,
            DATASET_CONFERENCE: conference,
        }[dataset]
        if dataset in fail:
            raise requests.RequestException(f"boom {dataset}")
        return payload

    monkeypatch.setattr(events_mod, "_get", fake_get)
    return calls


# --- Happy path ----------------------------------------------------------------


def test_fetch_events_happy_path(monkeypatch):
    _patch_all(
        monkeypatch,
        disposition=[_disposition_row()],
        dividend=[_dividend_row()],
        conference=[],
    )
    report = fetch_events("2330", as_of=AS_OF)
    assert isinstance(report, EventReport)
    assert report.as_of == AS_OF.isoformat()
    types = {e.type for e in report.events}
    assert types == {"disposition", "dividend"}
    by_type = {e.type: e for e in report.events}
    # 處置期間結束日 2026-09-15 在未來，但公告日 2026-08-01 ≤ as_of → upcoming。
    assert by_type["disposition"].status == "upcoming"
    assert by_type["disposition"].date == "2026-09-15"
    # 除權息交易日 2026-09-01 在未來，公告日 2026-06-01 ≤ as_of → upcoming。
    div = by_type["dividend"]
    assert div.status == "upcoming"
    assert div.date == "2026-09-01"
    assert "現金股利 3 元" in div.description
    assert report.notes == []


def test_past_events_marked_past(monkeypatch):
    _patch_all(
        monkeypatch,
        disposition=[
            _disposition_row(
                announced="2026-03-01", period_start="2026-03-03", period_end="2026-03-21"
            )
        ],
        dividend=[_dividend_row(cash_ex="2026-07-01")],
        conference=[],
    )
    report = fetch_events("2330", as_of=AS_OF)
    assert all(e.status == "past" for e in report.events)


def test_run_events_monitor_wraps_report(monkeypatch):
    _patch_all(monkeypatch, disposition=[], dividend=[], conference=[])
    result = run_events_monitor("2330")
    assert set(result) == {"events"}
    assert isinstance(result["events"], EventReport)


# --- PIT guard ------------------------------------------------------------------


def test_future_dividend_without_verifiable_announcement_downgrades_to_note(monkeypatch):
    _patch_all(
        monkeypatch,
        dividend=[_dividend_row(announcement="")],
        disposition=[],
        conference=[],
    )
    report = fetch_events("2330", as_of=AS_OF)
    assert not [e for e in report.events if e.type == "dividend"]
    assert any("無法以公告日期驗證" in n for n in report.notes)


def test_future_disposition_with_future_announcement_is_impossible_but_guarded(monkeypatch):
    """公告日晚於 as_of 的資料列（不該發生，但防禦）不得標為 upcoming。"""
    _patch_all(
        monkeypatch,
        disposition=[_disposition_row(announced="2026-08-30")],
        dividend=[],
        conference=[],
    )
    report = fetch_events("2330", as_of=AS_OF)
    assert not [e for e in report.events if e.type == "disposition"]
    assert any("處置事件無法以公告日期驗證" in n for n in report.notes)


# --- Degradation / empty ---------------------------------------------------------


def test_all_datasets_fail_degrades_to_notes(monkeypatch):
    _patch_all(
        monkeypatch,
        fail=(DATASET_DISPOSITION, DATASET_DIVIDEND, DATASET_CONFERENCE),
    )
    report = fetch_events("2330", as_of=AS_OF)
    assert report.events == []
    assert len(report.notes) == 3
    assert any("Backer/Sponsor" in n for n in report.notes)
    assert any(DATASET_CONFERENCE in n for n in report.notes)


def test_empty_payload_returns_valid_structure(monkeypatch):
    _patch_all(monkeypatch, disposition=[], dividend=[], conference=[])
    report = fetch_events("2330", as_of=AS_OF)
    assert report.symbol == "2330"
    assert report.events == []
    assert report.notes == []


# --- Point-in-time queries --------------------------------------------------------


def test_queries_only_look_back_from_as_of(monkeypatch):
    calls = _patch_all(
        monkeypatch,
        disposition=[_disposition_row()],
        dividend=[_dividend_row()],
        conference=[],
    )
    fetch_events("2330", as_of=AS_OF)
    datasets = {c[0] for c in calls}
    assert datasets == {DATASET_DISPOSITION, DATASET_DIVIDEND, DATASET_CONFERENCE}
    for _, _, start_date in calls:
        assert start_date <= AS_OF.isoformat()


# --- Evidence facts ---------------------------------------------------------------


def test_build_event_facts_ids_valid_unique():
    report = EventReport(
        symbol="2330",
        as_of="2026-08-23",
        events=[
            events_mod.MarketEvent(
                type="dividend",
                date="2026-09-01",
                description="除權息交易日 2026-09-01",
                status="upcoming",
            ),
            events_mod.MarketEvent(
                type="disposition", date="2026-08-21", description="處置結束", status="past"
            ),
        ],
    )
    facts = build_event_facts(report)
    ids = [f.id for f in facts]
    assert all(FACT_ID_RE.match(fid) for fid in ids)
    assert len(ids) == len(set(ids))
    by_id = {f.id: f for f in facts}
    assert by_id["events.total"].value == 2
    assert by_id["events.dividend_count"].value == 1
    assert by_id["events.items.0.type"].value == "dividend"
    assert by_id["events.items.1.status"].value == "past"


def test_fact_ids_never_collide_across_many_events():
    rows = [
        events_mod.MarketEvent(
            type="dividend", date=f"2026-09-{i:02d}", description=str(i), status="upcoming"
        )
        for i in range(1, 10)
    ]
    report = EventReport(symbol="2330", as_of="2026-08-23", events=rows)
    facts = build_event_facts(report)
    ids = [f.id for f in facts]
    assert len(ids) == len(set(ids))
