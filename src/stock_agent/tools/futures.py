"""Taiwan index-futures data source and cost model (台指期擴充, PLAN.md M4).

The backtest engine is market-agnostic: it only needs OHLCV rows and a
per-trade return.  This module supplies the two missing futures pieces:

- ``fetch_taiwan_futures`` — FinMind daily near-month contract bars, normalized
  to the same OHLCV schema the stock path uses (plus ``open_interest``).
- Cost math — Taiwan futures have a fundamentally different cost structure
  from stocks: no securities transaction tax, a much lighter futures
  transaction tax charged to BOTH sides, flat per-lot brokerage fees, and
  leveraged margin-based returns instead of notional returns.

Verified constants (2026-08):
- Futures transaction tax for stock-index futures (期貨交易稅條例 §2, 財政部
  徵收率): 十萬分之2 = 0.00002 of contract value per side, levied on 買賣雙方
  (both buyer AND seller pay).  Official examples: TXF at 10000 points →
  NT$40 tax per lot per side (200 × 10000 × 0.00002).  Sources: 財政部稅務入口網
  (etax.nat.gov.tw), moneywise.fsc.gov.tw.  NOTE: an earlier draft of the M4
  ticket said 千分之0.2 (0.0002); that figure is wrong — the statutory levy is
  0.00002 per side, which matches PLAN.md's "期交稅 0.002%".
- Contract multipliers are fixed TAIFEX contract specs: TXF 大臺指 = NT$200
  per index point, MXF 小臺指 = NT$50 per point (confirmed by the official
  tax example above using multiplier 200).
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import pandas as pd
import pydantic
import requests
from pydantic import BaseModel, ConfigDict, Field

FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
DATASET = "TaiwanFuturesDaily"  # FinMind's canonical name; the ticket said "TaiwanFutures".

# FinMind indexes near-month continuous main contracts as TX / MTX while TAIFEX
# (and humans) say TXF / MXF; try both, like market_data.py tries .TW then .TWO.
SYMBOL_ALIASES: dict[str, tuple[str, ...]] = {
    "TXF": ("TX", "TXF"),
    "MXF": ("MTX", "MXF"),
}


class FuturesDataError(RuntimeError):
    pass


class FuturesContractSpec(BaseModel):
    """Per-contract economics. Frozen: cost math depends on it being stable."""

    model_config = ConfigDict(frozen=True)

    symbol: str = Field(min_length=2)
    # TAIFEX fixed contract specs: TXF=200, MXF=50 TWD per index point.
    multiplier_twd: float = Field(gt=0)
    # Latest published maintenance margin in TWD per lot; None → callers must
    # pass a leverage ratio and margin is derived from notional.
    margin_required_twd: float | None = Field(default=None, gt=0)
    # 期交稅: statutory 十萬分之2 per side, BOTH sides (see module docstring).
    tax_rate: float = Field(default=0.00002, ge=0, le=0.001)
    # Flat broker commission per lot per side (~NT$50 round-number retail rate).
    fee_per_lot_twd: float = Field(default=50.0, ge=0)

    @pydantic.field_validator("symbol")
    @classmethod
    def _upper(cls, value: str) -> str:
        symbol = value.strip().upper()
        if not symbol:
            raise ValueError("symbol must be non-empty")
        return symbol


def _http_get(dataset: str, data_id: str, start_date: str, end_date: str) -> list[dict]:
    """Same request mechanism as fundamental.py's FinMind client."""
    params = {
        "dataset": dataset,
        "data_id": data_id,
        "start_date": start_date,
        "end_date": end_date,
    }
    if token := os.environ.get("FINMIND_TOKEN"):
        params["token"] = token
    resp = requests.get(FINMIND_URL, params=params, timeout=15)
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("status") != 200:
        raise FuturesDataError(f"FinMind {dataset}: {payload.get('msg', 'unknown error')}")
    return payload.get("data", [])


def _normalize(rows: list[dict]) -> pd.DataFrame:
    """Rows → OHLCV schema of the stock path (+ open_interest), nearest month.

    FinMind returns every listed contract month per day plus an after-market
    session.  We keep the regular (position) session and, per date, the
    nearest-month contract — the liquid "main contract" series backtests want.
    """
    df = pd.DataFrame(rows)
    if df.empty:
        raise FuturesDataError(f"FinMind {DATASET}: empty response")
    missing = {"date", "open", "close"}.difference(df.columns)
    if missing:
        raise FuturesDataError(
            f"FinMind {DATASET}: unexpected columns; missing {', '.join(sorted(missing))}"
        )
    if "trading_session" in df.columns:
        df = df[df["trading_session"] == "position"]
        if df.empty:
            raise FuturesDataError(f"FinMind {DATASET}: no regular-session rows")
    if "contract_date" in df.columns:
        df = df[df["contract_date"] == df.groupby("date")["contract_date"].transform("min")]
    df = df.rename(columns={"max": "high", "min": "low"})
    keep = ["open", "high", "low", "close", "volume", "open_interest"]
    present = [c for c in keep if c in df.columns]
    df = df[list(dict.fromkeys(["date", *present]))].dropna(subset=present)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").set_index("date")


def fetch_taiwan_futures(
    symbol: str = "TXF",
    *,
    start: str,
    end: str,
    client: Callable[[str, str, str, str], list[dict]] | None = None,
) -> pd.DataFrame:
    """Daily near-month main-contract bars for a TAIFEX index future.

    Columns match the stock OHLCV schema (open/high/low/close/volume, date
    index) plus ``open_interest`` when the source provides it.  ``client``
    mirrors the default HTTP getter's signature so tests run fully offline.
    """
    get_rows = client or _http_get
    failures: list[str] = []
    for data_id in SYMBOL_ALIASES.get(symbol.upper(), (symbol.upper(),)):
        try:
            normalized = _normalize(get_rows(DATASET, data_id, start, end))
        except (FuturesDataError, requests.RequestException) as exc:
            failures.append(f"{data_id}: {type(exc).__name__}: {exc}")
            continue
        if not normalized.empty:
            return normalized
        failures.append(f"{data_id}: empty")
    raise FuturesDataError(
        f"No TaiwanFuturesDaily data for {symbol} ({start}..{end}); tried {', '.join(failures)}"
    )


def futures_round_trip_cost(
    spec: FuturesContractSpec,
    entry_price: float,
    exit_price: float,
    lots: int = 1,
) -> float:
    """Total TWD cost of one round trip: fees both sides + tax both sides.

    Taiwan charges 期交稅 on each transaction's contract value to buyer and
    seller alike (statutory 十萬分之2), so unlike the stock path where tax hits
    only the sell, here both entry and exit notional are taxed.
    """
    fees = 2 * spec.fee_per_lot_twd * lots
    taxes = spec.tax_rate * spec.multiplier_twd * lots * (entry_price + exit_price)
    return fees + taxes


def required_margin(
    spec: FuturesContractSpec,
    entry_price: float,
    lots: int = 1,
    *,
    leverage: float | None = None,
) -> float:
    """Margin backing ``lots`` positions: published amount or notional/leverage."""
    if spec.margin_required_twd is not None:
        return spec.margin_required_twd * lots
    if leverage is None or leverage <= 1:
        raise ValueError(f"{spec.symbol}: set margin_required_twd on the spec or pass leverage > 1")
    return abs(entry_price) * spec.multiplier_twd * lots / leverage


@dataclass(frozen=True)
class PositionPnl:
    gross_pnl_twd: float
    cost_twd: float
    net_pnl_twd: float
    margin_twd: float
    # net_pnl_twd / margin_twd — MARGIN-based (leveraged), NOT notional-based.
    # Any report surfacing this as a percentage must label it 保證金報酬率.
    return_on_margin: float


def position_pnl_with_margin(
    spec: FuturesContractSpec,
    entry_price: float,
    exit_price: float,
    lots: int = 1,
    direction: Literal["long", "short"] = "long",
    *,
    leverage: float | None = None,
) -> PositionPnl:
    """Absolute P&L in TWD (points × multiplier × lots) minus round-trip costs.

    Returns are expressed against required margin — the leveraged denominator
    a futures trader actually posts — never the full contract notional.
    """
    points = exit_price - entry_price if direction == "long" else entry_price - exit_price
    gross = points * spec.multiplier_twd * lots
    cost = futures_round_trip_cost(spec, entry_price, exit_price, lots=lots)
    net = gross - cost
    margin = required_margin(spec, entry_price, lots=lots, leverage=leverage)
    return PositionPnl(
        gross_pnl_twd=gross,
        cost_twd=cost,
        net_pnl_twd=net,
        margin_twd=margin,
        return_on_margin=net / margin,
    )
