"""籌碼分析師：三大法人分類買賣超、融資融券、借券（PLAN.md M4）。

FinMind 開放資料，免費層級即可（FINMIND_TOKEN 可提高速率限制，非必填）。
每個網路失敗都降級為報告上的 notes，不讓圖中斷——缺資料的分析師仍須回傳結構。

資料集名稱已對照官方文件 https://finmind.github.io/llms-full.txt 驗證：
- TaiwanStockInstitutionalInvestorsBuySell（個股三大法人買賣表）
- TaiwanStockMarginPurchaseShortSale（個股融資融券表）
- TaiwanStockSecuritiesLending（借券成交明細）
"""

from __future__ import annotations

import os
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import requests

from stock_agent.graph.state import ChipsReport, EvidenceFact

FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
INST_SESSIONS = 20

# Verified against https://finmind.github.io/llms-full.txt (official dataset list).
DATASET_INSTITUTIONAL = "TaiwanStockInstitutionalInvestorsBuySell"
DATASET_MARGIN = "TaiwanStockMarginPurchaseShortSale"
DATASET_SECURITIES_LENDING = "TaiwanStockSecuritiesLending"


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


def _investor_class(name: str) -> str | None:
    """Map FinMind's investor `name` to 外資/投信/自營商 buckets."""
    if "外資" in name:
        return "foreign"
    if "投信" in name:
        return "trust"
    if "自營商" in name:
        return "dealer"
    return None


def _type_nets(rows: list[dict]) -> dict[str, float | None]:
    """Per-investor-type net buy (shares) over the last INST_SESSIONS sessions."""
    by_class_dates: dict[str, dict[str, float]] = {}
    for row in rows:
        klass = _investor_class(row["name"])
        if klass is None:
            continue
        dates = by_class_dates.setdefault(klass, {})
        dates[row["date"]] = dates.get(row["date"], 0.0) + (float(row["buy"]) - float(row["sell"]))
    nets: dict[str, float | None] = {"foreign": None, "trust": None, "dealer": None}
    for klass, dates in by_class_dates.items():
        recent = [dates[d] for d in sorted(dates)[-INST_SESSIONS:]]
        nets[klass] = sum(recent)
    return nets


def _daily_nets(rows: list[dict]) -> dict[str, float]:
    """Combined buy-sell net per date across every investor type."""
    by_date: dict[str, float] = {}
    for row in rows:
        by_date[row["date"]] = by_date.get(row["date"], 0.0) + (
            float(row["buy"]) - float(row["sell"])
        )
    return by_date


def _flow_trend(daily: dict[str, float]) -> str:
    """Same buying-days-ratio heuristic as fundamental._inst_flow."""
    if not daily:
        return "unknown"
    recent = [daily[d] for d in sorted(daily)[-INST_SESSIONS:]]
    buying_days = sum(v > 0 for v in recent)
    if buying_days >= len(recent) * 0.6:
        return "buying"
    if buying_days <= len(recent) * 0.4:
        return "selling"
    return "mixed"


def _balance_changes(rows: list[dict]) -> tuple[float | None, float | None]:
    """融資/融券 today-balance change across the last INST_SESSIONS sessions."""
    if not rows:
        return None, None
    ordered = sorted(rows, key=lambda r: r["date"])
    margin = [float(r["MarginPurchaseTodayBalance"]) for r in ordered]
    short = [float(r["ShortSaleTodayBalance"]) for r in ordered]

    def change(balances: list[float]) -> float | None:
        baseline = balances[-(INST_SESSIONS + 1)] if len(balances) > INST_SESSIONS else balances[0]
        return balances[-1] - baseline

    return change(margin), change(short)


def _borrow_volume(rows: list[dict]) -> float | None:
    """Total 借券成交 volume (shares) over the last INST_SESSIONS sessions."""
    if not rows:
        return None
    by_date: dict[str, float] = {}
    for row in rows:
        by_date[row["date"]] = by_date.get(row["date"], 0.0) + float(row["volume"])
    recent = [by_date[d] for d in sorted(by_date)[-INST_SESSIONS:]]
    return sum(recent)


def _display(value: str | int | float | bool, unit: str | None) -> str:  # noqa: PYI041
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, float):
        if unit == "shares":
            return f"{value:+,.0f} 股"
        return f"{value:.4g}"
    if isinstance(value, int):
        return f"{value:,}"
    return value


def build_chips_facts(report: ChipsReport) -> list[EvidenceFact]:
    """EvidenceFact manifest for ChipsReport so snapshot building can extend.

    IDs (all match the evidence-id grammar):
      chips.foreign_net_20d / trust / dealer, chips.trend,
      chips.margin_balance_change, chips.short_margin_change,
      chips.borrow_sell_20d
    """
    facts: list[EvidenceFact] = []

    def add(fact_id: str, value: str | int | float | None, unit: str | None = None) -> None:  # noqa: PYI041
        if value is None:
            return
        facts.append(
            EvidenceFact(
                id=fact_id,
                category="chips",
                source_field=fact_id.removeprefix("chips."),
                value=value,
                unit=unit,
                display=_display(value, unit),
            )
        )

    add("chips.foreign_net_20d", report.foreign_net_20d, "shares")
    add("chips.trust_net_20d", report.trust_net_20d, "shares")
    add("chips.dealer_net_20d", report.dealer_net_20d, "shares")
    add("chips.trend", report.trend)
    add("chips.margin_balance_change", report.margin_balance_change, "shares")
    add("chips.short_margin_change", report.short_margin_change, "shares")
    add("chips.borrow_sell_20d", report.borrow_sell_20d, "shares")
    return facts


def fetch_chips(symbol: str, as_of: date | None = None) -> ChipsReport:
    today = as_of or datetime.now(tz=ZoneInfo("Asia/Taipei")).date()
    notes: list[str] = []

    nets: dict[str, float | None] = {"foreign": None, "trust": None, "dealer": None}
    trend = "unknown"
    try:
        rows = _get(DATASET_INSTITUTIONAL, symbol, (today - timedelta(days=45)).isoformat())
        nets = _type_nets(rows)
        trend = _flow_trend(_daily_nets(rows))
    except (requests.RequestException, RuntimeError, KeyError) as exc:
        notes.append(f"三大法人買賣超取得失敗：{exc}")

    margin_change, short_change = None, None
    try:
        rows = _get(DATASET_MARGIN, symbol, (today - timedelta(days=60)).isoformat())
        margin_change, short_change = _balance_changes(rows)
    except (requests.RequestException, RuntimeError, KeyError) as exc:
        notes.append(f"融資融券餘額取得失敗：{exc}")

    borrow_volume = None
    try:
        rows = _get(DATASET_SECURITIES_LENDING, symbol, (today - timedelta(days=45)).isoformat())
        borrow_volume = _borrow_volume(rows)
    except (requests.RequestException, RuntimeError, KeyError) as exc:
        notes.append(f"借券成交資料取得失敗：{exc}")

    return ChipsReport(
        symbol=symbol,
        as_of=today.isoformat(),
        foreign_net_20d=nets["foreign"],
        trust_net_20d=nets["trust"],
        dealer_net_20d=nets["dealer"],
        trend=trend,  # type: ignore[arg-type]
        margin_balance_change=margin_change,
        short_margin_change=short_change,
        borrow_sell_20d=borrow_volume,
        notes=notes,
    )


def run_chips_analyst(symbol: str) -> dict:
    """Graph-node entry point: wraps fetch_chips for LangGraph wiring."""
    return {"chips": fetch_chips(symbol)}
