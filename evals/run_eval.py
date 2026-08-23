"""Run the point-in-time golden evaluation, the M5.4 deterministic suite,
or the opt-in real-model regression suite."""

from __future__ import annotations

import argparse
import os
import shutil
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


def _provider_available() -> bool:
    """Same provider ladder llm.py uses: API credentials or the claude CLI."""
    return bool(os.environ.get("ANTHROPIC_API_KEY")) or shutil.which("claude") is not None


def _run_real(args: argparse.Namespace) -> int:
    from stock_agent.eval_harness import (
        INVARIANT_CATEGORIES,
        load_real_regression_cases,
        run_real_regression,
        write_report,
    )

    if (
        os.environ.get("PYTEST_CURRENT_TEST")
        and os.environ.get("STOCK_AGENT_EVAL_REAL_FORCE") != "1"
    ):
        print(
            "refusing to spend real model calls inside pytest; "
            "set STOCK_AGENT_EVAL_REAL_FORCE=1 to force"
        )
        return 3
    if not _provider_available():
        print(
            "--real needs a provider: set ANTHROPIC_API_KEY (or install the claude CLI); "
            "no model call was made"
        )
        return 3

    cases = load_real_regression_cases(args.cases)
    report = run_real_regression(cases)
    output = write_report(report, args.results_dir)

    print(f"real-model regression: {len(cases)} cases | code_version={report.code_version[:12]}")
    print(f"mode={report.mode} | {report.note}")
    header = f"{'category':<22} {'passed':>7} {'total':>6} {'pass_rate':>10}"
    print(header)
    print("-" * len(header))
    for category, summary in report.category_summary.items():
        marker = "*" if category in INVARIANT_CATEGORIES else " "
        print(
            f"{marker}{category:<21} {summary.passed:>7} {summary.total:>6} "
            f"{summary.pass_rate:>10.0%}"
        )
    total_passed = sum(1 for case in report.cases if case.passed)
    total_rate = (total_passed / len(report.cases)) if report.cases else 0.0
    print("-" * len(header))
    print(f"{'total':<23} {total_passed:>7} {len(report.cases):>6} {total_rate:>9.0%}")
    print(
        "note: imperfect scores are results, not gate failures; compare against the "
        "baseline before setting tolerances (PLAN.md M5.4)"
    )
    for case in report.cases:
        if not case.passed:
            print(f"  FAIL [{case.category}] {case.case_id}: {case.detail}")
    print(f"result: {output}")
    return 0 if report.all_invariants_passed else 2


def _run_deterministic(args: argparse.Namespace) -> int:
    from stock_agent.eval_harness import (
        INVARIANT_CATEGORIES,
        compare_to_baseline,
        load_deterministic_cases,
        run_eval_suite,
        write_report,
    )

    cases = load_deterministic_cases(args.cases)
    report = run_eval_suite(cases)
    output = write_report(report, args.results_dir)

    print(f"deterministic eval: {len(cases)} cases | code_version={report.code_version[:12]}")
    header = f"{'category':<22} {'passed':>7} {'total':>6} {'pass_rate':>10}"
    print(header)
    print("-" * len(header))
    for category, summary in report.category_summary.items():
        marker = "*" if category in INVARIANT_CATEGORIES else " "
        print(
            f"{marker}{category:<21} {summary.passed:>7} {summary.total:>6} "
            f"{summary.pass_rate:>9.0%}"
        )
    total_passed = sum(1 for case in report.cases if case.passed)
    print("-" * len(header))
    print(
        f"{'total':<23} {total_passed:>7} "
        f"{len(report.cases):>6} {total_passed / len(report.cases):>9.0%}"
    )

    if args.baseline is not None:
        deltas = compare_to_baseline(report, args.baseline)
        if deltas["status"] == "no_baseline":
            print("baseline: no_baseline (nothing to compare yet)")
        else:
            print(f"baseline: code_version={str(deltas['baseline_code_version'])[:12]}")
            for category, delta in deltas["categories"].items():
                if delta.get("new_category"):
                    print(f"  {category}: new category (no baseline)")
                    continue
                change = delta["pass_rate_delta"]
                sign = "+" if change > 0 else ""
                print(
                    f"  {category}: pass_rate {sign}{change:+.0%}"
                    if change
                    else f"  {category}: unchanged"
                )

    verdict = (
        "INVARIANTS PASS: citation/number/failure-recovery all 100%"
        if report.all_invariants_passed
        else "INVARIANT FAILURE: see failing cases above"
    )
    print(verdict)
    for case in report.cases:
        if not case.passed:
            print(f"  FAIL [{case.category}] {case.case_id}: {case.detail}")
    print(f"result: {output}")
    return 0 if report.all_invariants_passed else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=Path("evals/golden_cases.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("evals/results/latest.json"))
    parser.add_argument("--results-dir", type=Path, default=Path("evals/results"))
    parser.add_argument("--data-dir", type=Path, help="Optional offline OHLCV CSV directory")
    parser.add_argument("--flat-band", type=float, default=0.02)
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Run the M5.4 no-LLM deterministic suite instead of the point-in-time golden eval",
    )
    parser.add_argument(
        "--real",
        action="store_true",
        help=(
            "Run the M5.4 real-model regression suite instead (costs tokens; "
            "first run establishes the baseline)"
        ),
    )
    parser.add_argument(
        "--baseline", type=Path, help="Baseline report JSON for per-category deltas"
    )
    args = parser.parse_args(argv)

    if args.real:
        return _run_real(args)
    if args.deterministic:
        return _run_deterministic(args)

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
