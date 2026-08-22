import json
from pathlib import Path

import pandas as pd
import pytest

from stock_agent.graph.build import _build_prompt
from stock_agent.graph.state import Decision, ResearchState
from stock_agent.tools.backtest import CostModel, net_return
from stock_agent.tools.reflection import build_reflection_report, load_decision_log


def _decision(as_of: str, direction: str = "buy_candidate") -> Decision:
    return Decision(
        symbol="2330",
        as_of=as_of,
        direction=direction,
        confidence=0.6,
        technical_score=30,
        key_reasons=["test"],
        counterpoint="test",
    )


def _prices(last_close: float, n: int = 20) -> pd.DataFrame:
    dates = pd.bdate_range("2024-08-26", periods=n)
    close = [100.0] * n
    close[-1] = last_close
    return pd.DataFrame(
        {
            "open": [100.0] * n,
            "high": [max(101.0, last_close)] * n,
            "low": [99.0] * n,
            "close": close,
            "volume": [1_000.0] * n,
        },
        index=dates,
    )


def test_mature_decision_uses_next_open_and_twentieth_future_close():
    asset = _prices(110.0)
    benchmark = _prices(105.0)
    report = build_reflection_report(
        "2330", [_decision("2024-08-24")], asset, benchmark
    )
    item = report.reflections[0]
    costs = CostModel()
    expected_stock = net_return(100, 110, costs)
    expected_benchmark = net_return(100, 105, costs)
    assert item.entry_date == "2024-08-26"
    assert item.exit_date == str(asset.index[19].date())
    assert item.realized_net_return == pytest.approx(expected_stock)
    assert item.benchmark_net_return == pytest.approx(expected_benchmark)
    assert item.alpha == pytest.approx(expected_stock - expected_benchmark)
    assert item.alpha_correct is True


def test_nineteen_future_sessions_is_not_mature():
    report = build_reflection_report(
        "2330", [_decision("2024-08-24")], _prices(110, 19), _prices(105, 19)
    )
    assert report.matured_decisions == 0
    assert report.reflections == []
    assert any("尚未滿 20" in note for note in report.notes)


@pytest.mark.parametrize(
    ("direction", "asset_close", "benchmark_close", "correct"),
    [
        ("buy_candidate", 110, 100, True),
        ("watch", 101, 100, True),
        ("avoid", 90, 100, True),
        ("buy_candidate", 90, 100, False),
    ],
)
def test_alpha_direction_correctness(direction, asset_close, benchmark_close, correct):
    report = build_reflection_report(
        "2330",
        [_decision("2024-08-24", direction)],
        _prices(asset_close),
        _prices(benchmark_close),
    )
    assert report.reflections[0].alpha_correct is correct


def test_benchmark_must_have_same_boundary_dates():
    benchmark = _prices(105).drop(pd.Timestamp("2024-08-26"))
    report = build_reflection_report(
        "2330", [_decision("2024-08-24")], _prices(110), benchmark
    )
    assert report.matured_decisions == 0


def test_corrupt_logs_are_skipped_and_same_day_uses_latest(tmp_path, monkeypatch):
    log_dir = Path(tmp_path)
    (log_dir / "2330-broken.json").write_text("{", encoding="utf-8")
    old = log_dir / "2330-old.json"
    new = log_dir / "2330-new.json"
    old.write_text(json.dumps({"decision": _decision("2024-01-02", "avoid").model_dump()}))
    new.write_text(
        json.dumps({"decision": _decision("2024-01-02", "buy_candidate").model_dump()})
    )
    monkeypatch.setattr(Path, "stat", lambda self: type("S", (), {"st_mtime_ns": 2 if self == new else 1})())
    decisions, notes = load_decision_log("2330", log_dir)
    assert len(decisions) == 1
    assert decisions[0].direction == "buy_candidate"
    assert any("無效" in note for note in notes)
    assert any("同日重跑" in note for note in notes)


def test_prompt_contains_structured_history_without_old_free_text():
    reflection = build_reflection_report(
        "2330", [_decision("2024-08-24")], _prices(110), _prices(105)
    )
    prompt = _build_prompt(ResearchState(symbol="2330", reflection=reflection))
    assert "2024-08-24" in prompt
    assert "reflection.items.0.alpha" in prompt
    assert "OLD REPORT MUST NOT LEAK" not in prompt
    assert "降低過度自信或校正理由" in prompt
