"""M5.4 eval harness: every scorer must be able to fail; shipped golden
deterministic subset is the CI gate (all invariants 100%, offline, seconds)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from stock_agent import eval_harness
from stock_agent.eval_harness import (
    EvalCase,
    EvalReport,
    capture_code_version,
    compare_to_baseline,
    load_deterministic_cases,
    run_eval_suite,
    score_citation_validity,
    score_failure_recovery,
    score_number_groundedness,
    score_research_usefulness,
    score_tool_routing,
    write_report,
)

GOLDEN_CASES = Path(__file__).resolve().parents[1] / "evals" / "golden_cases.jsonl"

CLOSE_FACT = {
    "id": "technical.close",
    "category": "technical",
    "source_field": "technical.close",
    "value": 100.0,
    "unit": "price",
    "display": "100.00",
}
WIN_RATE_FACT = {
    "id": "backtest.win_rate",
    "category": "backtest",
    "source_field": "backtest.win_rate",
    "value": 0.6,
    "unit": "percent",
    "display": "60%",
}


def _assert_score(result: tuple[float, str], *, want_pass: bool) -> None:
    score, detail = result
    if want_pass:
        assert score == 1.0, detail
    else:
        assert score == 0.0, f"scorer unexpectedly passed: {detail}"
        assert detail


# --- tool_routing ------------------------------------------------------------


def test_tool_routing_exact_match_passes():
    result = score_tool_routing(
        {"state": {"symbol": "2330", "question": "現在適合波段進場嗎？"}},
        {"tools": ["market_data", "indicators", "backtest"], "needs_approval": False},
    )
    _assert_score(result, want_pass=True)


def test_tool_routing_extra_expected_tool_fails():
    result = score_tool_routing(
        {"state": {"symbol": "2330", "question": "現在適合波段進場嗎？"}},
        {"tools": ["market_data", "indicators", "backtest", "document_search"]},
    )
    _assert_score(result, want_pass=False)


def test_tool_routing_fail_closed_input_passes():
    result = score_tool_routing(
        {"state": {"symbol": "2330", "required_evidence": ["bogus"]}},
        {"error": {"contains": "bogus"}},
    )
    _assert_score(result, want_pass=True)


def test_tool_routing_expected_error_that_never_raises_fails():
    result = score_tool_routing(
        {"state": {"symbol": "2330", "question": "現在適合波段進場嗎？"}},
        {"error": {"contains": "bogus"}},
    )
    _assert_score(result, want_pass=False)


# --- citation_validity -------------------------------------------------------


def test_citation_valid_placeholder_verified():
    result = score_citation_validity(
        {"facts": [CLOSE_FACT], "content": "收盤價 {{technical.close}} 元"},
        {"status": "verified", "contains": ["100.00 [technical.close]"]},
    )
    _assert_score(result, want_pass=True)


def test_citation_unknown_placeholder_must_fallback():
    result = score_citation_validity(
        {"facts": [CLOSE_FACT], "content": "{{technical.nope.x}}"},
        {"status": "fallback", "violations_contain": ["unknown evidence IDs"]},
    )
    _assert_score(result, want_pass=True)


def test_citation_accepting_unknown_placeholder_is_a_bug():
    result = score_citation_validity(
        {"facts": [], "content": "{{fabricated.fact}}"},
        {"status": "verified"},
    )
    _assert_score(result, want_pass=False)


# --- number_groundedness -----------------------------------------------------


def test_number_bare_digit_rejected():
    result = score_number_groundedness(
        {"facts": [CLOSE_FACT], "content": "收盤 100 元"},
        {"status": "fallback", "violations_contain": ["bare Arabic digit"]},
    )
    _assert_score(result, want_pass=True)


def test_number_chinese_quantity_rejected():
    result = score_number_groundedness(
        {"facts": [], "content": "還會再漲三天"},
        {"status": "fallback", "violations_contain": ["Chinese quantity"]},
    )
    _assert_score(result, want_pass=True)


def test_number_placeholder_expansion_exact():
    result = score_number_groundedness(
        {"facts": [WIN_RATE_FACT], "content": "勝率 {{backtest.win_rate}}"},
        {"status": "verified", "contains": ["60% [backtest.win_rate]"]},
    )
    _assert_score(result, want_pass=True)


def test_number_accepting_bare_digit_is_a_bug():
    result = score_number_groundedness(
        {"facts": [WIN_RATE_FACT], "content": "勝率六成，約 60%"},
        {"status": "verified"},
    )
    _assert_score(result, want_pass=False)


# --- failure_recovery --------------------------------------------------------


def test_recovery_unapproved_plan_blocks_external_search():
    result = score_failure_recovery(
        {
            "scenario": "unapproved_plan",
            "state": {"symbol": "2330", "question": "法說會說了什麼？"},
        },
        {"errors_contain": ["略過外部文件搜尋"]},
    )
    _assert_score(result, want_pass=True)


def test_recovery_unapproved_plan_wrong_expectation_fails():
    result = score_failure_recovery(
        {
            "scenario": "unapproved_plan",
            "state": {"symbol": "2330", "question": "法說會說了什麼？"},
        },
        {"errors_contain": ["這段話不存在"]},
    )
    _assert_score(result, want_pass=False)


def test_recovery_missing_adapters_degrades():
    result = score_failure_recovery(
        {
            "scenario": "missing_adapters",
            "state": {"symbol": "2330", "question": "法說會說了什麼？"},
        },
        {"errors_contain": ["adapter"]},
    )
    _assert_score(result, want_pass=True)


def test_recovery_corrupt_review_lines_skipped_with_warning():
    result = score_failure_recovery(
        {"scenario": "corrupt_reviews", "run_id": "t-run"},
        {"valid_reviews": 2, "summary_contains": ["reviews=2"]},
    )
    _assert_score(result, want_pass=True)


def test_recovery_corrupt_reviews_wrong_count_fails():
    result = score_failure_recovery(
        {"scenario": "corrupt_reviews", "run_id": "t-run"},
        {"valid_reviews": 99},
    )
    _assert_score(result, want_pass=False)


def test_recovery_fetch_failure_becomes_auditable_gap():
    result = score_failure_recovery(
        {
            "scenario": "fetch_failure",
            "url": "https://example.com/a",
            "query": "q",
            "error_text": "boom",
        },
        {},
    )
    _assert_score(result, want_pass=True)


def test_recovery_fetch_failure_silently_succeeding_is_a_bug():
    result = score_failure_recovery(
        {
            "scenario": "fetch_failure",
            "url": "https://example.com/a",
            "query": "q",
            "error_text": "boom",
        },
        {"fetch_error_contains": "different expectation"},
    )
    _assert_score(result, want_pass=False)


def test_recovery_unknown_scenario_fails():
    result = score_failure_recovery({"scenario": "nope"}, {})
    _assert_score(result, want_pass=False)


# --- research_usefulness -----------------------------------------------------

_TECH = {
    "symbol": "2330",
    "close": 100.0,
    "total_score": 35,
    "max_score": 55,
    "signals": [{"name": "RSI", "triggered": True, "score": 20, "detail": "RSI=25"}],
    "stance": "bullish",
}
_BACKTEST = {
    "symbol": "2330",
    "period_start": "2024-01-01",
    "period_end": "2026-01-01",
    "entry_rule": "score>=25，次日開盤進場",
    "hold_days": 20,
    "n_trades": 12,
    "win_rate": 0.6,
    "avg_net_return": 0.03,
    "total_return": 0.2,
    "max_drawdown": -0.1,
    "fee_rate": 0.001425,
    "tax_rate": 0.003,
}
_DECISION = {
    "symbol": "2330",
    "as_of": "2026-01-02",
    "direction": "buy_candidate",
    "confidence": 0.7,
    "technical_score": 35,
    "key_reasons": ["評分過門檻"],
    "counterpoint": "假突破風險",
}


def test_usefulness_full_template_passes():
    result = score_research_usefulness(
        {
            "technical": _TECH,
            "backtest": _BACKTEST,
            "decision": _DECISION,
            "direction_and_confidence": True,
        },
        {
            "contains": ["回測問責", "反方論點", "僅供研究，不構成投資建議"],
            "backtest_accountability": True,
            "disclaimer": True,
        },
    )
    _assert_score(result, want_pass=True)


def test_usefulness_negative_expectancy_shows_accountability():
    negative = {**_BACKTEST, "avg_net_return": -0.02}
    result = score_research_usefulness(
        {"technical": _TECH, "backtest": negative, "decision": _DECISION},
        {"contains": ["單筆期望值 -2.00%"], "backtest_accountability": True},
    )
    _assert_score(result, want_pass=True)


def test_usefulness_missing_section_fails():
    result = score_research_usefulness(
        {"technical": _TECH, "backtest": _BACKTEST, "decision": _DECISION},
        {"contains": ["不存在的章節標題XYZ"]},
    )
    _assert_score(result, want_pass=False)


# --- report persistence & comparison -----------------------------------------


def test_compare_to_baseline_delta_math(tmp_path):
    cases = load_deterministic_cases(GOLDEN_CASES)
    report = run_eval_suite(cases)
    baseline_path = write_report(report, tmp_path)

    degraded_case = EvalCase(
        case_id="synthetic-degraded",
        category="tool_routing",
        fixture={"state": {"symbol": "2330"}},
        expected={"tools": ["nonexistent_tool"]},
    )
    worse = run_eval_suite([*cases, degraded_case])
    deltas = compare_to_baseline(worse, baseline_path)
    assert deltas["status"] == "ok"
    routing = deltas["categories"]["tool_routing"]
    assert routing["baseline_pass_rate"] == 1.0
    assert 0.0 < routing["current_pass_rate"] < 1.0
    assert routing["pass_rate_delta"] < 0

    unchanged = compare_to_baseline(report, baseline_path)
    assert all(cat["pass_rate_delta"] == 0 for cat in unchanged["categories"].values())


def test_usefulness_insufficient_data_template_names_the_gap():
    result = score_research_usefulness(
        {},
        {"contains": ["資料不足"]},
    )
    _assert_score(result, want_pass=True)


def test_usefulness_insufficient_data_claiming_richness_fails():
    result = score_research_usefulness(
        {},
        {"contains": ["回測問責"]},
    )
    _assert_score(result, want_pass=False)


# --- CI gate over the shipped golden file ------------------------------------


@pytest.fixture(scope="module")
def golden_report() -> EvalReport:
    return run_eval_suite(load_deterministic_cases(GOLDEN_CASES))


def test_golden_deterministic_subset_all_invariants_100(golden_report):
    summary = golden_report.category_summary
    assert set(summary) == set(eval_harness.CATEGORIES)
    for category in eval_harness.INVARIANT_CATEGORIES:
        assert summary[category].pass_rate == 1.0, category
    assert golden_report.all_invariants_passed
    failures = [case.detail for case in golden_report.cases if not case.passed]
    assert not failures


def test_golden_deterministic_subset_spreads_five_categories(golden_report):
    counts = {cat: summary.total for cat, summary in golden_report.category_summary.items()}
    assert all(count >= 3 for count in counts.values()), counts


def test_suite_completes_offline_in_seconds(golden_report):
    started = time.perf_counter()
    report = run_eval_suite(load_deterministic_cases(GOLDEN_CASES))
    elapsed = time.perf_counter() - started
    assert report.all_invariants_passed
    assert elapsed < 10, elapsed
    total_duration = sum(case.duration_s for case in report.cases)
    assert total_duration < 5, total_duration


# --- report persistence & comparison -----------------------------------------


def test_report_json_round_trip(tmp_path):
    report = run_eval_suite(load_deterministic_cases(GOLDEN_CASES))
    path = write_report(report, tmp_path)
    assert path.parent == tmp_path
    assert path.suffix == ".json"
    restored = EvalReport.model_validate_json(path.read_text(encoding="utf-8"))
    assert restored.run_id == report.run_id
    assert restored.all_invariants_passed == report.all_invariants_passed
    assert len(restored.cases) == len(report.cases)
    assert [case.case_id for case in restored.cases] == [case.case_id for case in report.cases]


def test_compare_to_baseline_new_category_flagged(tmp_path):
    cases = [
        case
        for case in load_deterministic_cases(GOLDEN_CASES)
        if case.category in ("tool_routing", "citation_validity")
    ]
    report = run_eval_suite(cases)
    baseline_payload = {
        "code_version": "deadbeef",
        "category_summary": {"citation_validity": {"total": 4, "passed": 4, "pass_rate": 1.0}},
    }
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(json.dumps(baseline_payload), encoding="utf-8")

    deltas = compare_to_baseline(report, baseline_path)
    assert deltas["baseline_code_version"] == "deadbeef"
    assert deltas["categories"]["tool_routing"]["new_category"] is True
    assert deltas["categories"]["tool_routing"]["pass_rate_delta"] is None
    assert deltas["categories"]["citation_validity"]["pass_rate_delta"] == 0


def test_compare_to_missing_baseline_reports_no_baseline(tmp_path):
    report = run_eval_suite(load_deterministic_cases(GOLDEN_CASES)[:1])
    assert compare_to_baseline(report, tmp_path / "missing.json") == {"status": "no_baseline"}


# --- code version capture ----------------------------------------------------


def test_code_version_returns_sha_inside_repo():
    version = capture_code_version()
    assert version == "unknown" or (
        len(version) == 40 and all(c in "0123456789abcdef" for c in version)
    )


def test_code_version_degrades_to_unknown_without_git(monkeypatch):
    def explode(*args, **kwargs):
        raise FileNotFoundError("git not installed")

    monkeypatch.setattr(eval_harness.subprocess, "run", explode)
    assert capture_code_version() == "unknown"


def test_code_version_degrades_on_git_failure(monkeypatch):
    import subprocess as subprocess_module

    def fail(*args, **kwargs):
        raise subprocess_module.CalledProcessError(returncode=128, cmd="git rev-parse HEAD")

    monkeypatch.setattr(eval_harness.subprocess, "run", fail)
    assert capture_code_version() == "unknown"


def test_eval_case_and_result_are_frozen():
    case = EvalCase(case_id="x", category="tool_routing", fixture={}, expected={})
    with pytest.raises(ValueError):
        case.case_id = "y"
