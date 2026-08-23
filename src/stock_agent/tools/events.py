"""事件監控：處置股、除權息、法說會（PLAN.md M4）。

FinMind 開放資料。每個網路失敗都降級為報告上的 notes，不讓圖中斷。

Point-in-time 紀律（PLAN.md M4）：歷史事件一律可引用；未來日期的事件只有在
「公告/來源日期 ≤ as_of 可驗證」時才進 events，否則降級為 note。

資料集名稱已對照官方文件 https://finmind.github.io/llms-full.txt 驗證：
- TaiwanStockDispositionSecuritiesPeriod（公布處置有價證券表）——已驗證，
  但屬 Backer/Sponsor 付費層級，免費 token 將收到 API 錯誤並降級為 note。
- TaiwanStockDividend（股利政策表，含 AnnouncementDate 可做 PIT 驗證）——已驗證。
- DATASET_CONFERENCE = "TaiwanStockConference" —— **無法**在官方資料集列表
  （88 個台股市場資料集）中驗證；依規格以常數保留、失敗即降級為 note，
  不猜測其他名稱。
"""

from __future__ import annotations

import os
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import requests

from stock_agent.graph.state import EventReport, EvidenceFact, MarketEvent

FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"

# Verified against https://finmind.github.io/llms-full.txt (official dataset list).
DATASET_DISPOSITION = "TaiwanStockDispositionSecuritiesPeriod"
DATASET_DIVIDEND = "TaiwanStockDividend"
# NOT verifiable in the official dataset list; kept behind a constant on purpose.
# Every call is expected to fail for now and degrade to a note.
DATASET_CONFERENCE = "TaiwanStockConference"

EVENT_LOOKBACK_DAYS = 400
EVENT_HORIZON_DAYS = 90


def _get(dataset: str, symbol: str, start_date: str) -> list[dict]:
    params = {"dataset": dataset, "data_id": symbol, "start_date": start_date}
    if token := os.environ.get("FINMIND_TOKEN"):
        params["token"] = token
    resp = requests.get(FINMIND_URL, params=params, timeout=15)
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("status") != 200:
        raise RuntimeError(f"FinMind {dataset}: {payload.get('msg', 'unknown error')}")
    return payload.get("data", [])


def _iso(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def _upcoming_status(event_date: date | None, announcement_date: date | None, as_of: date) -> str:
    """PIT guard: a future-dated event needs a historically-verifiable announcement.

    Returns 'past' (event already happened), 'upcoming' (future AND announced
    ≤ as_of), or 'unverified' (future but cannot PIT-verify → caller downgrades
    to a note).
    """
    if event_date is None or event_date < as_of:
        return "past"
    if announcement_date is not None and announcement_date <= as_of:
        return "upcoming"
    return "unverified"


def _disposition_events(rows: list[dict], as_of: date, notes: list[str]) -> list[MarketEvent]:
    """處置股：事件日取處置期間結束日；公告日留在描述與 PIT 驗證。"""
    events: list[MarketEvent] = []
    for row in rows:
        announced = _iso(row.get("date"))
        period_end = _iso(row.get("period_end")) or _iso(row.get("period_start"))
        condition = row.get("condition") or ""
        measure = row.get("measure") or ""
        description = (
            f"公布處置（{condition}／{measure}），"
            f"處置期間 {row.get('period_start', '?')} ~ {row.get('period_end', '?')}，"
            f"公告日 {row.get('date', '?')}"
        )
        status = _upcoming_status(period_end, announced, as_of)
        if status == "unverified":
            notes.append(f"處置事件無法以公告日期驗證，降級為備註：{description}")
            continue
        event_day = period_end or announced
        events.append(
            MarketEvent(
                type="disposition",
                date=event_day.isoformat() if event_day else row["date"],
                description=description,
                status=status,
            )
        )
    return events


def _dividend_events(rows: list[dict], as_of: date, notes: list[str]) -> list[MarketEvent]:
    """除權息：以 AnnouncementDate 做 PIT 驗證，取現金/股票除權息交易日較晚者為事件日。"""
    events: list[MarketEvent] = []
    for row in rows:
        cash_ex = _iso(row.get("CashExDividendTradingDate"))
        stock_ex = _iso(row.get("StockExDividendTradingDate"))
        ex_dates = [d for d in (cash_ex, stock_ex) if d is not None]
        if not ex_dates:
            continue
        event_day = max(ex_dates)
        cash = float(row.get("CashEarningsDistribution") or 0) + float(
            row.get("CashStatutorySurplus") or 0
        )
        stock = float(row.get("StockEarningsDistribution") or 0) + float(
            row.get("StockStatutorySurplus") or 0
        )
        parts = []
        if cash:
            parts.append(f"現金股利 {cash:g} 元")
        if stock:
            parts.append(f"股票股利 {stock:g} 元")
        announced_raw = row.get("AnnouncementDate")
        announced = _iso(announced_raw)
        description = (
            f"除權息交易日 {event_day.isoformat()}（{'、'.join(parts) or '內容未揭露'}），"
            f"公告日 {announced_raw or '未知'}"
        )
        status = _upcoming_status(event_day, announced, as_of)
        if status == "unverified":
            notes.append(
                f"未來除權息（{event_day.isoformat()}）無法以公告日期驗證，僅供參考不列入事件。"
            )
            continue
        events.append(
            MarketEvent(
                type="dividend",
                date=event_day.isoformat(),
                description=description,
                status=status,
            )
        )
    return events


_CONFERENCE_ANNOUNCE_KEYS = ("announcement_date", "announce_date", "create_time", "announced_at")


def _conference_events(rows: list[dict], as_of: date, notes: list[str]) -> list[MarketEvent]:
    """法說會：DATASET_CONFERENCE 未經官方驗證，欄位以寬鬆鍵名讀取，缺漏即降級。"""
    events: list[MarketEvent] = []
    for row in rows:
        event_day = _iso(row.get("date"))
        title = row.get("title") or row.get("subject") or row.get("name") or "法人說明會"
        description = f"{title}（{row.get('location', '')}）".rstrip()
        announced = next(
            (d for key in _CONFERENCE_ANNOUNCE_KEYS if (d := _iso(row.get(key)))), None
        )
        status = _upcoming_status(event_day, announced, as_of)
        if status == "unverified" or event_day is None:
            notes.append(f"法說會資料無法以公告日期驗證，降級為備註：{description}")
            continue
        events.append(
            MarketEvent(
                type="conference",
                date=event_day.isoformat(),
                description=description,
                status=status,
            )
        )
    return events


def _display(value: str | int | float | bool, unit: str | None) -> str:  # noqa: PYI041
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, int):
        suffix = {"events": " 個"}.get(unit or "", "")
        return f"{value:,}{suffix}"
    return value


def build_event_facts(report: EventReport) -> list[EvidenceFact]:
    """EvidenceFact manifest for EventReport so snapshot building can extend.

    IDs (all match the evidence-id grammar):
      events.total, events.disposition_count / dividend_count /
      conference_count, events.items.{index}.date / .type / .status
    """
    facts: list[EvidenceFact] = []

    def add(fact_id: str, value: str | int | float | bool | None) -> None:  # noqa: PYI041
        if value is None:
            return
        facts.append(
            EvidenceFact(
                id=fact_id,
                category="events",
                source_field=fact_id.removeprefix("events."),
                value=value,
                display=_display(value, None),
            )
        )

    add("events.total", len(report.events))
    for kind in ("disposition", "dividend", "conference"):
        count = sum(1 for e in report.events if e.type == kind)
        add(f"events.{kind}_count", count)
    for index, event in enumerate(report.events):
        prefix = f"events.items.{index}"
        add(f"{prefix}.date", event.date)
        add(f"{prefix}.type", event.type)
        add(f"{prefix}.status", event.status)
    return facts


def fetch_events(symbol: str, as_of: date | None = None) -> EventReport:
    today = as_of or datetime.now(tz=ZoneInfo("Asia/Taipei")).date()
    start = (today - timedelta(days=EVENT_LOOKBACK_DAYS)).isoformat()
    stale_before = today - timedelta(days=EVENT_HORIZON_DAYS)
    events: list[MarketEvent] = []
    notes: list[str] = []

    try:
        rows = _get(DATASET_DISPOSITION, symbol, start)
        # 只看處置期間尚未結束或近期已結束的紀錄。
        rows = [
            r
            for r in rows
            if not (_iso(r.get("period_end")) and _iso(r.get("period_end")) < stale_before)
        ]
        events.extend(_disposition_events(rows, today, notes))
    except (requests.RequestException, RuntimeError, KeyError) as exc:
        notes.append(f"處置股資料取得失敗（此資料集需 Backer/Sponsor 層級）：{exc}")

    try:
        rows = _get(DATASET_DIVIDEND, symbol, start)
        events.extend(_dividend_events(rows, today, notes))
    except (requests.RequestException, RuntimeError, KeyError) as exc:
        notes.append(f"除權息資料取得失敗：{exc}")

    try:
        rows = _get(DATASET_CONFERENCE, symbol, start)
        events.extend(_conference_events(rows, today, notes))
    except (requests.RequestException, RuntimeError, KeyError) as exc:
        notes.append(f"法說會資料取得失敗（資料集 {DATASET_CONFERENCE} 未經官方驗證）：{exc}")

    events.sort(key=lambda e: e.date)
    return EventReport(symbol=symbol, as_of=today.isoformat(), events=events, notes=notes)


def run_events_monitor(symbol: str) -> dict:
    """Graph-node entry point: wraps fetch_events for LangGraph wiring."""
    return {"events": fetch_events(symbol)}
