"""M7.2 wire-in step 3 tests: human-approval interrupt on the graph.

Covers: sanitized interrupt payload, ApprovalDecision binding validation,
fail-closed rejections, dispatcher invocation, and graph wiring (the
research-only default must keep evaluation_gate → END with no
approval node at all).
"""

from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, datetime, timedelta

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command

from stock_agent.execution.contracts import (
    ApprovalDecision,
    EvaluationReport,
    StrategyArtifact,
)
from stock_agent.graph import build as build_module
from stock_agent.graph.nodes.approval_gate import approval_gate
from stock_agent.graph.state import ResearchState

SNAPSHOT_ID = hashlib.sha256(b"m7.2-test-snapshot").hexdigest()
CLEAN_CODE = 'PARAMETERS = {"entry_rule": "score>=25", "hold_days": 20}\n'


def _artifact(snapshot_id: str = SNAPSHOT_ID) -> StrategyArtifact:
    return StrategyArtifact.create(
        code=CLEAN_CODE,
        parameters={"hold_days": 20},
        universe=("2330",),
        data_snapshot_id=snapshot_id,
        metadata={"point_in_time": True, "oos_n_trades": 12},
    )


def _evaluation(artifact: StrategyArtifact, *, passed: bool) -> EvaluationReport:
    gates = {
        "citation_valid": "citation_reason",
        "point_in_time": "pit_reason",
        "out_of_sample": "oos_reason",
        "cost_realistic": "cost_reason",
        "sample_size_adequate": "sample_reason",
        "drawdown_within_limits": "drawdown_reason",
        "reproducible": "repro_reason",
        "code_policy_ok": "code_policy_reason",
    }
    kwargs: dict[str, object] = {}
    for gate, reason_field in gates.items():
        kwargs[gate] = passed
        kwargs[reason_field] = "ok" if passed else "insufficient evidence"
    return EvaluationReport.create(
        artifact_id=artifact.artifact_id,
        metrics={"n_trades": 12.0},
        warnings=(),
        **kwargs,
    )


def _decision(artifact: StrategyArtifact, evaluation: EvaluationReport) -> ApprovalDecision:
    now = datetime.now(UTC)
    return ApprovalDecision(
        decision_id=str(uuid.uuid4()),
        artifact_id=artifact.artifact_id,
        evaluation_id=evaluation.evaluation_id,
        reviewer="quant-owner",
        environment="paper",
        platform="quantconnect",
        account_alias="paper-account-alias",
        expires_at=now + timedelta(minutes=10),
        created_at=now - timedelta(seconds=1),
    )


class _Recorder:
    def __init__(self) -> None:
        self.calls: list[ResearchState] = []

    def __call__(self, state: ResearchState) -> dict[str, str]:
        self.calls.append(state)
        return {"dispatched": "compile"}


def _mini_graph(
    dispatcher,
    *,
    artifact: StrategyArtifact | None = None,
    evaluation: EvaluationReport | None = None,
):
    """Smallest graph that reaches the real approval_gate with seeded state."""

    def seed(_state: ResearchState) -> dict:
        updates: dict = {}
        if artifact is not None:
            updates["artifact"] = artifact
        if evaluation is not None:
            updates["evaluation"] = evaluation
        return updates

    g = StateGraph(ResearchState)
    g.add_node("seed", seed)
    g.add_node("gate", lambda state: approval_gate(state, dispatcher=dispatcher))
    g.set_entry_point("seed")
    g.add_edge("seed", "gate")
    g.add_edge("gate", END)
    return g.compile(checkpointer=MemorySaver())


CONFIG = {"configurable": {"thread_id": "t1"}}


# ---------------------------------------------------------------------------
# Graph wiring
# ---------------------------------------------------------------------------


def test_default_graph_has_no_approval_node_and_ends_at_the_gate():
    edges = {(e.source, e.target) for e in build_module.build_graph().get_graph().edges}
    assert ("evaluation_gate", "__end__") in edges
    assert all(src != "approval_gate" for src, _ in edges)


def test_dispatcher_wires_evaluation_gate_to_approval_gate():
    graph = build_module.build_graph(approval_dispatcher=_Recorder())
    edges = {(e.source, e.target) for e in graph.get_graph().edges}
    assert ("evaluation_gate", "approval_gate") in edges
    assert ("approval_gate", "__end__") in edges


# ---------------------------------------------------------------------------
# Fail-closed paths (direct calls — no interrupt is reached)
# ---------------------------------------------------------------------------


def test_failed_evaluation_never_interrupts():
    artifact = _artifact()
    state = ResearchState(
        symbol="2330", artifact=artifact, evaluation=_evaluation(artifact, passed=False)
    )
    recorder = _Recorder()
    assert approval_gate(state, dispatcher=recorder) == {}
    assert recorder.calls == []


def test_missing_artifact_or_evaluation_returns_empty():
    recorder = _Recorder()
    assert approval_gate(ResearchState(symbol="2330"), dispatcher=recorder) == {}
    assert recorder.calls == []


# ---------------------------------------------------------------------------
# Interrupt → resume flow (mini graph + checkpointer)
# ---------------------------------------------------------------------------


def test_interrupt_payload_is_sanitized_and_resume_dispatches():
    artifact = _artifact()
    evaluation = _evaluation(artifact, passed=True)
    decision = _decision(artifact, evaluation)
    recorder = _Recorder()
    graph = _mini_graph(recorder, artifact=artifact, evaluation=evaluation)

    result = graph.invoke(ResearchState(symbol="2330"), config=CONFIG)
    interrupts = result["__interrupt__"]
    assert len(interrupts) == 1
    payload = interrupts[0].value
    # Sanitized: ids/metrics/instruction only — no credentials, no prose.
    assert set(payload) == {
        "kind",
        "artifact_id",
        "evaluation_id",
        "metrics",
        "instruction",
    }
    assert payload["artifact_id"] == artifact.artifact_id
    assert payload["evaluation_id"] == evaluation.evaluation_id

    final = graph.invoke(Command(resume=decision), config=CONFIG)
    assert final["approval_decision_id"] == decision.decision_id
    assert len(recorder.calls) == 1
    # The dispatcher sees the full state but the state carries only the id.
    assert recorder.calls[0].approval_decision_id is None or isinstance(
        recorder.calls[0].approval_decision_id, str
    )


def test_mismatched_artifact_hash_rejected_without_dispatch():
    artifact = _artifact()
    evaluation = _evaluation(artifact, passed=True)
    other = _artifact(hashlib.sha256(b"other-snapshot").hexdigest())
    rogue = _decision(other, evaluation)  # bound to a different artifact hash
    recorder = _Recorder()
    graph = _mini_graph(recorder, artifact=artifact, evaluation=evaluation)

    graph.invoke(ResearchState(symbol="2330"), config=CONFIG)
    final = graph.invoke(Command(resume=rogue), config=CONFIG)
    assert any("artifact hash" in error for error in final["errors"])
    assert recorder.calls == []
    assert "approval_decision_id" not in final


def test_non_decision_resume_rejected():
    artifact = _artifact()
    evaluation = _evaluation(artifact, passed=True)
    recorder = _Recorder()
    graph = _mini_graph(recorder, artifact=artifact, evaluation=evaluation)

    graph.invoke(ResearchState(symbol="2330"), config=CONFIG)
    final = graph.invoke(Command(resume={"approve": True}), config=CONFIG)
    assert any("not an ApprovalDecision" in error for error in final["errors"])
    assert recorder.calls == []
