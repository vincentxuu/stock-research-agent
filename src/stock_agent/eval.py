"""Point-in-time evaluation of deterministic agent decisions.

Golden cases pin the symbol, decision date, horizon, and known subsequent
direction. The decision only sees rows through ``as_of``; realized return is
measured from the next session's open through the horizon close, after the same
Taiwan costs used by the backtest.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

from stock_agent.graph.build import build_decision
from stock_agent.graph.state import ResearchState
from stock_agent.tools.backtest import WARMUP_DAYS, CostModel, backtest_score_strategy, net_return
from stock_agent.tools.indicators import score_technicals

Outcome = Literal["up", "flat", "down"]
Prediction = Literal["buy_candidate", "watch", "avoid"]


class GoldenCase(BaseModel):
    id: str
    symbol: str
    as_of: str
    horizon_sessions: int = Field(default=20, ge=1)
    expected_outcome: Outcome
    note: str = ""


class CaseResult(BaseModel):
    id: str
    symbol: str
    as_of: str
    predicted_direction: Prediction
    predicted_outcome: Outcome
    expected_outcome: Outcome
    realized_outcome: Outcome
    realized_net_return: float
    correct: bool
    label_consistent: bool
    technical_score: int
    backtest_trades: int
    backtest_expectancy: float | None


class EvalSummary(BaseModel):
    total_cases: int
    valid_cases: int
    correct_cases: int
    accuracy: float
    inconsistent_labels: list[str]
    results: list[CaseResult]


def load_cases(path: Path) -> list[GoldenCase]:
    cases = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        # M5.4 harness rows (EvalCase with a 'category') share this file;
        # they are loaded by eval_harness.load_deterministic_cases instead.
        if "category" in json.loads(raw):
            continue
        try:
            cases.append(GoldenCase.model_validate_json(raw))
        except ValueError as exc:
            raise ValueError(f"Invalid golden case at {path}:{line_no}: {exc}") from exc
    if not cases:
        raise ValueError(f"No golden cases found in {path}")
    ids = [case.id for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate golden case id in {path}")
    return cases


def classify_return(value: float, flat_band: float = 0.02) -> Outcome:
    if value > flat_band:
        return "up"
    if value < -flat_band:
        return "down"
    return "flat"


def prediction_outcome(direction: Prediction) -> Outcome:
    return {"buy_candidate": "up", "watch": "flat", "avoid": "down"}[direction]


def _date_index(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.copy()
    index = pd.DatetimeIndex(pd.to_datetime(normalized.index))
    if index.tz is not None:
        index = index.tz_localize(None)
    normalized.index = index.normalize()
    return normalized.sort_index()


def evaluate_case(case: GoldenCase, df: pd.DataFrame, flat_band: float = 0.02) -> CaseResult:
    data = _date_index(df)
    as_of = pd.Timestamp(case.as_of)
    matches = data.index.get_indexer([as_of])
    as_of_i = int(matches[0])
    if as_of_i < 0:
        raise ValueError(f"{case.id}: as_of {case.as_of} is not a trading session in the data")
    if as_of_i < WARMUP_DAYS:
        raise ValueError(f"{case.id}: needs at least {WARMUP_DAYS} prior sessions")
    exit_i = as_of_i + case.horizon_sessions
    if exit_i >= len(data):
        raise ValueError(f"{case.id}: missing {case.horizon_sessions} forward sessions")

    history = data.iloc[: as_of_i + 1]
    technical = score_technicals(case.symbol, history)
    threshold = max(15, int(technical.max_score * 0.45))
    backtest = backtest_score_strategy(case.symbol, history, score_threshold=threshold)
    decision = build_decision(
        ResearchState(symbol=case.symbol, technical=technical, backtest=backtest),
        as_of=case.as_of,
        market_data=history,
    )
    if decision is None:  # Defensive: technical is populated above.
        raise RuntimeError(f"{case.id}: decision could not be built")

    realized = net_return(
        float(data["open"].iloc[as_of_i + 1]),
        float(data["close"].iloc[exit_i]),
        CostModel(),
    )
    realized_outcome = classify_return(realized, flat_band)
    predicted = prediction_outcome(decision.direction)
    return CaseResult(
        id=case.id,
        symbol=case.symbol,
        as_of=case.as_of,
        predicted_direction=decision.direction,
        predicted_outcome=predicted,
        expected_outcome=case.expected_outcome,
        realized_outcome=realized_outcome,
        realized_net_return=realized,
        correct=predicted == case.expected_outcome,
        label_consistent=realized_outcome == case.expected_outcome,
        technical_score=technical.total_score,
        backtest_trades=backtest.n_trades,
        backtest_expectancy=backtest.avg_net_return if backtest.n_trades else None,
    )


def run_eval(
    cases: Iterable[GoldenCase],
    data_loader: Callable[[str], pd.DataFrame],
    flat_band: float = 0.02,
) -> EvalSummary:
    results = [evaluate_case(case, data_loader(case.symbol), flat_band) for case in cases]
    inconsistent = [result.id for result in results if not result.label_consistent]
    valid = [result for result in results if result.label_consistent]
    correct = sum(result.correct for result in valid)
    return EvalSummary(
        total_cases=len(results),
        valid_cases=len(valid),
        correct_cases=correct,
        accuracy=correct / len(valid) if valid else 0.0,
        inconsistent_labels=inconsistent,
        results=results,
    )


def write_summary(summary: EvalSummary, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(summary.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
