"""Run the 10-case point-in-time golden evaluation."""

from __future__ import annotations

import argparse
from datetime import timedelta
from pathlib import Path

import pandas as pd

from stock_agent.eval import GoldenCase, load_cases, run_eval, write_summary
from stock_agent.tools.market_data import fetch_ohlcv


def _load_market_data(cases: list[GoldenCase], data_dir: Path | None) -> dict[str, pd.DataFrame]:
    by_symbol: dict[str, list[GoldenCase]] = {}
    for case in cases:
        by_symbol.setdefault(case.symbol, []).append(case)

    frames = {}
    for symbol, symbol_cases in by_symbol.items():
        if data_dir is not None:
            frames[symbol] = pd.read_csv(data_dir / f"{symbol}.csv", index_col=0, parse_dates=True)
            continue
        earliest = min(pd.Timestamp(case.as_of) for case in symbol_cases) - timedelta(days=450)
        latest = max(pd.Timestamp(case.as_of) for case in symbol_cases) + timedelta(days=120)
        frames[symbol] = fetch_ohlcv(
            symbol,
            start=earliest.date().isoformat(),
            end=latest.date().isoformat(),
        )
    return frames


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=Path("evals/golden_cases.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("evals/results/latest.json"))
    parser.add_argument("--data-dir", type=Path, help="Optional offline OHLCV CSV directory")
    parser.add_argument("--flat-band", type=float, default=0.02)
    args = parser.parse_args()

    cases = load_cases(args.cases)
    frames = _load_market_data(cases, args.data_dir)
    summary = run_eval(cases, frames.__getitem__, flat_band=args.flat_band)
    write_summary(summary, args.output)
    print(
        f"golden eval: {summary.correct_cases}/{summary.valid_cases} correct "
        f"({summary.accuracy:.1%}); labels={summary.valid_cases}/{summary.total_cases} consistent"
    )
    print(f"result: {args.output}")
    if summary.inconsistent_labels:
        print("inconsistent labels: " + ", ".join(summary.inconsistent_labels))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
