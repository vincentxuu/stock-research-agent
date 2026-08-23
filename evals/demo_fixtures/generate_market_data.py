"""Regenerate the fixed M5.5 demo fixtures. Run from repo root:

    .venv/bin/python evals/demo_fixtures/generate_market_data.py

Deterministic by construction: the price path is a hand-designed regime
schedule (no RNG), so re-running this script always reproduces the exact
same ``market_data.csv`` byte-for-byte. The schedule plants

* nine crash/rebound episodes so the factor score (indicators.py) fires
  often enough for a walk-forward-able, positive-expectancy PIT history;
* a steady final stretch that ends with EMA20 > EMA60 and a volume spike,
  i.e. the demo as-of day fires a real technical signal.
"""

from __future__ import annotations

import pathlib

import pandas as pd

START = "2024-08-26"
END = "2026-08-21"  # frozen demo as_of date
BASE_PRICE = 620.0
BASE_VOLUME = 25_000_000


def daily_multipliers(n: int) -> list[float]:
    """Close-to-close growth factors; pure arithmetic, no randomness."""
    mult = [1.0004] * n  # mild baseline drift
    episode_start = 70
    while episode_start + 30 < n - 70:  # keep the final 70 days crash-free
        for offset in range(6):  # crash leg: RSI dives below the oversold line
            mult[episode_start + offset] = 0.978 - 0.001 * offset
        for offset in range(22):  # rebound leg: mean reversion pays the signal
            mult[episode_start + 6 + offset] = 1.011
        # gentle fade after each rebound so episodes stay separated
        mult[episode_start + 28] = 0.999
        mult[episode_start + 29] = 0.998
        episode_start += 36
    # final stretch: steady uptrend so EMA20 > EMA60 on the demo as_of day
    for index in range(n - 60, n):
        mult[index] = 1.0015
    return mult


def volumes(n: int) -> list[int]:
    volume = []
    episode_start = 70
    spike_days: set[int] = set()
    while episode_start + 30 < n - 70:
        spike_days.update(range(episode_start, episode_start + 6))
        spike_days.add(episode_start + 6)
        episode_start += 36
    wave = [0.9 + 0.2 * ((day % 20) / 19) for day in range(n)]
    for day in range(n):
        value = BASE_VOLUME * wave[day]
        if day in spike_days:
            value *= 2.3
        volume.append(int(value))
    volume[-1] = int(BASE_VOLUME * 2.7)  # demo-day volume spike fires the signal
    return volume


def main() -> None:
    days = pd.bdate_range(START, END)
    n = len(days)
    mult = daily_multipliers(n)
    closes = [BASE_PRICE]
    for factor in mult[1:]:
        closes.append(round(closes[-1] * factor, 2))
    volume = volumes(n)
    rows = []
    for day_index in range(n):
        prev_close = closes[day_index - 1] if day_index else closes[0]
        gap = 1.0008 if day_index % 3 == 0 else 0.9994
        open_price = round(prev_close * gap, 2)
        close_price = closes[day_index]
        high = round(max(open_price, close_price) * 1.006, 2)
        low = round(min(open_price, close_price) * 0.994, 2)
        rows.append(
            {
                "date": days[day_index].date().isoformat(),
                "open": open_price,
                "high": high,
                "low": low,
                "close": close_price,
                "volume": volume[day_index],
            }
        )
    frame = pd.DataFrame(rows)
    out = pathlib.Path(__file__).with_name("market_data.csv")
    frame.to_csv(out, index=False)
    print(f"wrote {out} ({len(frame)} rows, {rows[0]['date']}..{rows[-1]['date']})")


if __name__ == "__main__":
    main()
