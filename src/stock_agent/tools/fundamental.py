"""Chips (institutional flows) and monthly revenue via FinMind open data.

Free-tier friendly: a FINMIND_TOKEN env var raises rate limits but is not
required. Every network failure degrades to notes on the report instead of
crashing the graph — an analyst with missing data must still return structure.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import requests

from stock_agent.graph.state import FundamentalReport

FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
INST_SESSIONS = 20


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


def _revenue_yoy(rows: list[dict]) -> tuple[str | None, float | None]:
    if not rows:
        return None, None
    latest = rows[-1]
    month_label = f"{latest['revenue_year']}-{latest['revenue_month']:02d}"
    prior = [
        r
        for r in rows
        if r["revenue_year"] == latest["revenue_year"] - 1
        and r["revenue_month"] == latest["revenue_month"]
    ]
    if not prior or not prior[0]["revenue"]:
        return month_label, None
    return month_label, latest["revenue"] / prior[0]["revenue"] - 1


def _inst_flow(rows: list[dict]) -> tuple[float | None, str]:
    if not rows:
        return None, "unknown"
    by_date: dict[str, float] = {}
    for r in rows:
        by_date[r["date"]] = by_date.get(r["date"], 0.0) + (r["buy"] - r["sell"])
    recent = [by_date[d] for d in sorted(by_date)[-INST_SESSIONS:]]
    net = sum(recent)
    buying_days = sum(v > 0 for v in recent)
    if buying_days >= len(recent) * 0.6:
        trend = "buying"
    elif buying_days <= len(recent) * 0.4:
        trend = "selling"
    else:
        trend = "mixed"
    return net, trend


def fetch_fundamentals(symbol: str) -> FundamentalReport:
    today = datetime.now(tz=ZoneInfo("Asia/Taipei")).date()
    notes: list[str] = []

    revenue_month, revenue_yoy = None, None
    try:
        rows = _get(
            "TaiwanStockMonthRevenue", symbol, (today - timedelta(days=430)).isoformat()
        )
        revenue_month, revenue_yoy = _revenue_yoy(rows)
    except (requests.RequestException, RuntimeError, KeyError) as exc:
        notes.append(f"月營收取得失敗：{exc}")

    inst_net, inst_trend = None, "unknown"
    try:
        rows = _get(
            "TaiwanStockInstitutionalInvestorsBuySell",
            symbol,
            (today - timedelta(days=45)).isoformat(),
        )
        inst_net, inst_trend = _inst_flow(rows)
    except (requests.RequestException, RuntimeError, KeyError) as exc:
        notes.append(f"法人買賣超取得失敗：{exc}")

    return FundamentalReport(
        symbol=symbol,
        revenue_month=revenue_month,
        revenue_yoy=revenue_yoy,
        inst_net_buy_20d=inst_net,
        inst_trend=inst_trend,
        notes=notes,
    )
