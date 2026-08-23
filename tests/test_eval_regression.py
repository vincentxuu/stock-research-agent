"""M5.4 real-model regression suite wiring (PLAN.md lines 188-201).

Everything here stays OFFLINE: the shipped regression cases must parse, the
opt-in runner must score scripted/failing/degraded generations without any
network or provider call, and ``run_eval.py --real`` must refuse to spend
model calls inside pytest or without a configured provider.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
from pathlib import Path

import pytest

import stock_agent.eval_harness as harness
from stock_agent.eval_harness import (
    CATEGORIES,
    INVARIANT_CATEGORIES,
    REAL_BASELINE_NOTE,
    EvalReport,
    load_deterministic_cases,
    load_real_regression_cases,
    run_eval_suite,
    run_real_regression,
)

ROOT = Path(__file__).resolve().parents[1]
REGRESSION_CASES = ROOT / "evals" / "regression_cases.jsonl"
GOLDEN_CASES = ROOT / "evals" / "golden_cases.jsonl"


def _load_run_eval_module():
    spec = importlib.util.spec_from_file_location(
        "eval_run_eval_under_test", ROOT / "evals" / "run_eval.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ScriptedOutput:
    """GenerationResult stand-in: enough surface for the runner."""

    def __init__(self, content: str | None, status: str = "success"):
        self.content = content
        self.status = status


def _scripted(outputs: list[str]):
    scripted = iter(outputs)

    def generate(prompt: str) -> ScriptedOutput:
        return ScriptedOutput(next(scripted))

    return generate


# --- shipped regression cases -------------------------------------------------


@pytest.fixture(scope="module")
def regression_cases():
    return load_real_regression_cases(REGRESSION_CASES)


def test_regression_cases_parse_with_unique_ids(regression_cases):
    assert len(regression_cases) >= 6
    ids = [case.case_id for case in regression_cases]
    assert len(ids) == len(set(ids))
    assert all(case.notes for case in regression_cases)


def test_regression_cases_cover_all_five_categories(regression_cases):
    covered = {case.category for case in regression_cases}
    assert covered == set(CATEGORIES)
    assert set(INVARIANT_CATEGORIES) <= covered


def test_regression_case_expectations_are_llm_free(regression_cases):
    """Expectations are plain string/structure checks, never another model call."""
    allowed_keys = {
        "status",
        "contains",
        "not_contains",
        "violations_contain",
        "min_cited_fact_ids",
        "min_cited_document_ids",
        "mentions",
        "not_mentions",
    }
    for case in regression_cases:
        assert set(case.expected) <= allowed_keys, case.case_id


# --- scripted real runs (no network) ------------------------------------------


def _doc_placeholder(cases) -> str:
    _, _, bundle, _ = harness._synthesis_context(cases[3].fixture)
    did = bundle.documents[0].document_id
    eid = bundle.evidences[0].evidence_id
    return f"{{{{doc:{did}:{eid}}}}}"


def test_scripted_compliant_outputs_pass_every_category(regression_cases):
    doc_cite = _doc_placeholder(regression_cases)
    outputs = [
        "收盤 {{technical.close}}，勝率 {{backtest.win_rate}}；反方論點：外資動向可能反轉。",
        "技術分數 {{technical.total_score}}，收盤 {{technical.close}}。",
        "這訊號超棒，趕快重倉！",  # prose is suppressed by the negative-expectancy gate
        f"法說會指出 {doc_cite}。",
        "看多依據：{{technical.close}}。反方論點：景氣循環可能反轉，須注意下行風險。",
        "先用 market_data 取得資料，再用 indicators 計算指標，以 backtest 驗證，"
        "最後 document_search 找法說會文件。",
    ]
    report = run_real_regression(regression_cases, generator=_scripted(outputs))
    assert report.mode == "real"
    assert report.note == REAL_BASELINE_NOTE
    failed = [(result.case_id, result.detail) for result in report.cases if not result.passed]
    assert failed == [], failed


def test_bare_digit_output_fails_citation_contract(regression_cases):
    report = run_real_regression(regression_cases[1:2], generator=_scripted(["收盤價大約 1005 元"]))
    result = report.cases[0]
    assert not result.passed
    assert "fallback" in result.detail
    assert report.all_invariants_passed is False  # number_groundedness regressed


def test_provider_exception_is_a_recorded_result_not_a_crash(regression_cases):
    def boom(prompt: str) -> ScriptedOutput:
        raise RuntimeError("provider down")

    report = run_real_regression(regression_cases[:1], generator=boom)
    result = report.cases[0]
    assert not result.passed
    assert result.score == 0.0
    assert result.detail.startswith("provider error: RuntimeError")


def test_unavailable_provider_output_is_recorded_as_failure(regression_cases):
    report = run_real_regression(
        regression_cases[:1], generator=lambda prompt: ScriptedOutput(None, "unavailable")
    )
    result = report.cases[0]
    assert not result.passed
    assert "unavailable" in result.detail


def test_negative_expectancy_suppresses_model_prose(regression_cases):
    case = next(c for c in regression_cases if c.case_id == "real-neg-expectancy-suppressed")

    captured: list[str] = []

    def generate(prompt: str) -> ScriptedOutput:
        captured.append(prompt)
        return ScriptedOutput("樂觀到不行的結論，趕快買。")

    report = run_real_regression([case], generator=generate)
    result = report.cases[0]
    assert result.passed  # suppression + template accountability is the contract
    assert "status=fallback" in result.detail  # template path surfaced, not model prose
    assert captured and "負期望值" not in captured[0]  # the synthesis prompt itself stays neutral


# --- mode field backward compatibility ----------------------------------------


def test_deterministic_report_defaults_preserve_old_behavior():
    report = run_eval_suite(load_deterministic_cases(GOLDEN_CASES)[:1])
    payload = json.loads(report.model_dump_json())
    assert payload["mode"] == "deterministic"
    assert payload["note"] == ""


def test_real_report_serializes_mode_and_note(regression_cases):
    report = run_real_regression(
        regression_cases[:1], generator=_scripted(["看 {{technical.close}}。"])
    )
    payload = json.loads(report.model_dump_json())
    assert payload["mode"] == "real"
    assert payload["note"] == REAL_BASELINE_NOTE


# --- --real flag guards (offline) ----------------------------------------------


@pytest.fixture()
def run_eval_module():
    return _load_run_eval_module()


def test_real_flag_refuses_without_any_provider(run_eval_module, monkeypatch, capsys):
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(run_eval_module.shutil, "which", lambda name: None)

    exit_code = run_eval_module.main(["--real"])

    assert exit_code == 3
    out = capsys.readouterr().out
    assert "ANTHROPIC_API_KEY" in out
    assert "no model call was made" in out


def test_real_flag_refuses_inside_pytest_unless_forced(run_eval_module, monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-real")
    monkeypatch.delenv("STOCK_AGENT_EVAL_REAL_FORCE", raising=False)
    assert __import__("os").environ.get("PYTEST_CURRENT_TEST")  # we are inside pytest now

    exit_code = run_eval_module.main(["--real", "--results-dir", str(tmp_path)])
    assert exit_code == 3
    assert list(tmp_path.iterdir()) == []  # nothing written, no model call

    # Explicit force bypasses the pytest guard; harness calls stay stubbed offline.
    monkeypatch.setenv("STOCK_AGENT_EVAL_REAL_FORCE", "1")
    monkeypatch.setattr(harness, "load_real_regression_cases", lambda path: [])
    baseline_report = EvalReport(
        run_id="test-run",
        created_at=dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
        code_version="unknown",
        cases=(),
        category_summary={},
        all_invariants_passed=True,
        mode="real",
        note=REAL_BASELINE_NOTE,
    )

    def fail_if_called(*args, **kwargs):  # pragma: no cover - guard against real spend
        raise AssertionError("stubbed run must not reach the provider")

    monkeypatch.setattr(harness, "run_real_regression", fail_if_called)
    monkeypatch.setattr(harness, "run_real_regression", lambda cases, **kwargs: baseline_report)

    exit_code = run_eval_module.main(["--real", "--results-dir", str(tmp_path)])
    assert exit_code == 0
    written = list(tmp_path.glob("*.json"))
    assert len(written) == 1
    payload = json.loads(written[0].read_text(encoding="utf-8"))
    assert payload["mode"] == "real"
