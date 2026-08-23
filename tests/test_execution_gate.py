"""M7.1 execution-gate tests: hard gates, fail-closed behavior, graph
wire-in, and the secrets boundary between research state and execution."""

from __future__ import annotations

import hashlib
import typing

import pytest

from stock_agent.execution.contracts import (
    RESEARCH_AGENT_CAPABILITIES,
    ApprovalDecision,
    StrategyArtifact,
)
from stock_agent.graph import build as build_module
from stock_agent.graph.nodes.execution_gate import MIN_OOS_TRADES, evaluate_artifact
from stock_agent.graph.state import (
    BacktestReport,
    EvaluationReport,
    EvidenceFact,
    MarketDataSnapshot,
    ReportValidation,
    ResearchState,
)
from stock_agent.graph.state import (
    StrategyArtifact as StateStrategyArtifact,
)

SNAPSHOT_ID = hashlib.sha256(b"m7.1-test-snapshot").hexdigest()
OTHER_SNAPSHOT_ID = hashlib.sha256(b"other-snapshot").hexdigest()

CLEAN_CODE = 'PARAMETERS = {"entry_rule": "score>=25", "hold_days": 20}\n'
OOS_METADATA = {"point_in_time": True, "oos_n_trades": 12, "oos_max_drawdown": -0.12}


def _snapshot(snapshot_id: str = SNAPSHOT_ID) -> MarketDataSnapshot:
    fact = EvidenceFact(
        id="price.close",
        category="price",
        source_field="close",
        value=100.0,
        unit="price",
        display="100.00",
    )
    return MarketDataSnapshot(
        symbol="2330",
        as_of="2026-08-21",
        snapshot_id=snapshot_id,
        facts=[fact],
        source_hashes={"yfinance": SNAPSHOT_ID},
    )


def _backtest(**overrides) -> BacktestReport:
    fields = {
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
    fields.update(overrides)
    return BacktestReport(**fields)


def _artifact(
    snapshot_id: str = SNAPSHOT_ID, code: str = CLEAN_CODE, metadata=None
) -> StateStrategyArtifact:
    return StrategyArtifact.create(
        code=code,
        parameters={"hold_days": 20},
        universe=("2330",),
        data_snapshot_id=snapshot_id,
        metadata=dict(metadata if metadata is not None else OOS_METADATA),
    )


_UNSET = object()


def _state(artifact=None, *, backtest=_UNSET, validation=_UNSET, snapshot=_UNSET):
    return ResearchState(
        symbol="2330",
        artifact=artifact if artifact is not None else _artifact(),
        backtest=_backtest() if backtest is _UNSET else backtest,
        snapshot=_snapshot() if snapshot is _UNSET else snapshot,
        report_validation=(
            ReportValidation(status="verified") if validation is _UNSET else validation
        ),
    )


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


def test_happy_path_all_gates_pass():
    result = evaluate_artifact(_state())
    report = result["evaluation"]
    assert isinstance(report, EvaluationReport)
    assert report.passed is True
    assert report.hard_failures() == ()
    assert report.warnings == ()
    assert report.artifact_id == result["evaluation"].artifact_id
    state = _state()
    assert report.artifact_id == state.artifact.artifact_id  # type: ignore[union-attr]
    for gate in (
        "citation_valid",
        "point_in_time",
        "out_of_sample",
        "cost_realistic",
        "sample_size_adequate",
        "drawdown_within_limits",
        "reproducible",
        "code_policy_ok",
    ):
        assert getattr(report, gate) is True, gate
    assert report.metrics["oos_n_trades"] == 12.0


# ---------------------------------------------------------------------------
# Each gate fails when its input is missing or bad (fail closed)
# ---------------------------------------------------------------------------


def _gate_values(report: EvaluationReport) -> dict[str, bool]:
    return {
        name: getattr(report, name)
        for name in (
            "citation_valid",
            "point_in_time",
            "out_of_sample",
            "cost_realistic",
            "sample_size_adequate",
            "drawdown_within_limits",
            "reproducible",
            "code_policy_ok",
        )
    }


@pytest.mark.parametrize(
    ("label", "kwargs", "failing_gate"),
    [
        # citation: unverified report prose
        (
            "citation_unverified",
            {"validation": ReportValidation(status="not_applicable")},
            "citation_valid",
        ),
        (
            "citation_violations",
            {"validation": ReportValidation(status="fallback", violations=["uncited number"])},
            "citation_valid",
        ),
        # PIT: claim without backtest, and backtest without the claim
        (
            "pit_no_backtest",
            {"backtest": None},
            "point_in_time",
        ),
        (
            "pit_no_claim",
            {"artifact_metadata": {}},
            "point_in_time",
        ),
        # OOS: no walk-forward trade count at all
        (
            "oos_insufficient_evidence",
            {"artifact_metadata": {"point_in_time": True}},
            "out_of_sample",
        ),
        # cost: backtest missing / zero-cost model
        ("cost_no_backtest", {"backtest": None}, "cost_realistic"),
        (
            "cost_zero_fee_model",
            {"backtest": _backtest(fee_rate=0.0, tax_rate=0.0)},
            "cost_realistic",
        ),
        # sample size: too few OOS trades
        (
            "sample_too_few_trades",
            {"artifact_metadata": {**OOS_METADATA, "oos_n_trades": MIN_OOS_TRADES - 1}},
            "sample_size_adequate",
        ),
        (
            "sample_count_not_integer",
            {"artifact_metadata": {**OOS_METADATA, "oos_n_trades": "12"}},
            "sample_size_adequate",
        ),
        # drawdown beyond limit
        (
            "drawdown_exceeds_limit",
            {"artifact_metadata": {**OOS_METADATA, "oos_max_drawdown": -0.5}},
            "drawdown_within_limits",
        ),
        # reproducibility: hash mismatch / snapshot mismatch / no snapshot
        ("repro_tampered_hash", {"tamper_artifact": True}, "reproducible"),
        (
            "repro_snapshot_mismatch",
            {"snapshot": _snapshot(OTHER_SNAPSHOT_ID)},
            "reproducible",
        ),
        ("repro_no_snapshot", {"snapshot": None}, "reproducible"),
        # code policy: forbidden import
        (
            "code_policy_subprocess",
            {"code": "import subprocess\nsubprocess.run(['ls'])\n"},
            "code_policy_ok",
        ),
    ],
)
def test_gate_fails_closed(label, kwargs, failing_gate):
    artifact = None
    if kwargs.get("tamper_artifact"):
        artifact = StrategyArtifact.model_construct(
            artifact_id="f" * 64,
            code=CLEAN_CODE,
            parameters={"hold_days": 20},
            universe=("2330",),
            data_snapshot_id=SNAPSHOT_ID,
            dependencies=(),
            metadata=dict(kwargs.get("artifact_metadata", OOS_METADATA)),
        )
    elif "artifact_metadata" in kwargs or "code" in kwargs:
        artifact = _artifact(
            code=kwargs.get("code", CLEAN_CODE),
            metadata=kwargs.get("artifact_metadata", OOS_METADATA),
        )

    state = _state(
        artifact,
        backtest=kwargs.get("backtest", _UNSET),
        validation=kwargs.get("validation", _UNSET),
        snapshot=kwargs.get("snapshot", _UNSET),
    )
    result = evaluate_artifact(state)
    report = result["evaluation"]
    gates = _gate_values(report)
    assert gates[failing_gate] is False, label
    assert report.passed is False, label
    assert failing_gate in report.hard_failures(), label
    # Failure reasons land in warnings with the deterministic gate name.
    assert any(failing_gate in warning for warning in report.warnings), label


def test_degraded_flow_completes_with_fail_closed_evaluation(monkeypatch, tmp_path):
    monkeypatch.setattr(build_module, "fetch_ohlcv", lambda *args, **kwargs: object())
    monkeypatch.setattr(build_module, "score_technicals", lambda *args: None)
    monkeypatch.setattr(build_module, "backtest_score_strategy", lambda *args, **kwargs: None)
    monkeypatch.setattr(build_module, "fetch_fundamentals", lambda symbol: None)
    monkeypatch.setattr(build_module, "load_decision_log", lambda *args: ([], []))
    monkeypatch.setattr(build_module, "load_cached_posts", lambda symbol: [])

    def unavailable(prompt, *, role="synthesis", **kwargs):
        model = "cheap" if role == "analyst" else "deep"
        return build_module.llm.GenerationResult(None, None, model, role, status="unavailable")

    monkeypatch.setattr(build_module.llm, "generate_result", unavailable)

    result = build_module.build_graph().invoke(
        ResearchState(symbol="2330", decision_log_dir=str(tmp_path))
    )
    # The run completes; evaluation emits a fail-closed report, not an exception.
    assert isinstance(result.get("artifact"), StrategyArtifact)
    report = result.get("evaluation")
    assert isinstance(report, EvaluationReport)
    assert report.passed is False
    assert report.artifact_id == result["artifact"].artifact_id


def test_insufficient_evidence_reasons_are_explicit():
    # Strip every piece of evidence: each evidence-backed gate must say so.
    state = _state(
        _artifact(metadata={}),
        backtest=None,
        validation=ReportValidation(status="fallback"),
        snapshot=None,
    )
    report = evaluate_artifact(state)["evaluation"]
    assert report.passed is False
    for reason in (
        report.citation_reason,
        report.pit_reason,
        report.oos_reason,
        report.cost_reason,
        report.sample_reason,
        report.repro_reason,
    ):
        assert reason.startswith("insufficient evidence"), reason


def test_missing_artifact_fails_closed_without_crashing():
    state = _state()
    bare = state.model_copy(update={"artifact": None})
    result = evaluate_artifact(bare)
    assert result == {"errors": ["evaluation gate skipped: no strategy artifact in state"]}
    assert "evaluation" not in result


# ---------------------------------------------------------------------------
# Code policy specifics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "clean"),
    [
        (CLEAN_CODE, True),
        ("import requests\n", False),
        ("from urllib.request import urlopen\n", False),
        ("import socket\n", False),
        ("import subprocess\n", False),
        ("import os\nos.system('rm -rf /')\n", False),
        ('API_KEY = "super-secret-value"\n', False),
        ("x = eval('1+1')\n", False),
    ],
)
def test_code_policy_scan(code, clean):
    report = evaluate_artifact(_state(_artifact(code=code)))["evaluation"]
    assert report.code_policy_ok is clean
    if not clean:
        assert "forbidden constructs" in report.code_policy_reason or (
            "secret literal" in report.code_policy_reason
        )


# ---------------------------------------------------------------------------
# Graph-level wire-in
# ---------------------------------------------------------------------------


def test_evaluation_gate_is_wired_after_synthesis():
    graph = build_module.build_graph()
    edges = {(edge.source, edge.target) for edge in graph.get_graph().edges}
    assert ("synthesis", "evaluation_gate") in edges
    assert ("evaluation_gate", "__end__") in edges
    # The old synthesis → END shortcut must be gone: every run passes the gate.
    assert ("synthesis", "__end__") not in edges


# ---------------------------------------------------------------------------
# Secrets boundary
# ---------------------------------------------------------------------------


def test_no_approval_decision_in_any_state_field():
    for name, field in ResearchState.model_fields.items():
        annotation = field.annotation
        candidates = {annotation, *typing.get_args(annotation)}
        assert ApprovalDecision not in candidates, (
            f"ResearchState.{name} leaks ApprovalDecision into LLM-visible state"
        )


def test_approval_state_carries_the_id_only():
    field = ResearchState.model_fields["approval_decision_id"]
    assert field.annotation == str | None


def test_research_agent_capabilities_are_read_only():
    assert RESEARCH_AGENT_CAPABILITIES == frozenset({"compile", "backtest", "read"})
