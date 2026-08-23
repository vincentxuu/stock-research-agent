"""M7.2 human-approval interrupt between evaluation and platform dispatch.

Flow (PLAN.md M7.2 wire-in step 3): ``evaluation passed → interrupt →
ApprovalDecision → Gateway dispatch``.

Boundary rules carried over from M7.1 (docs/m7.1-contracts.md):

- The interrupt payload contains ONLY ids and verdict metadata — never the
  prompt, report prose, credentials, or anything LLM-generated.
- The resume value MUST be an :class:`ApprovalDecision` bound to THIS run's
  artifact + evaluation ids; anything else fails closed.
- Only ``approval_decision_id`` enters :class:`ResearchState`. The reviewer
  identity, account alias and limits inside the full decision never become
  LLM-visible state.
- Platform credentials live exclusively inside the injected ``dispatcher``
  callable (an :class:`~stock_agent.execution.gateway.ExecutionGateway`
  wrapper owned by the backend). This node never sees them.
- Without a dispatcher the graph is research-only and this node is not
  even wired in; with one but a failed evaluation, the node returns
  immediately — a hard fail cannot be approved into a dispatch.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from langgraph.types import interrupt

from stock_agent.execution.contracts import ApprovalDecision
from stock_agent.graph.state import ResearchState

#: Backend-owned seam: receives the post-approval state (with
#: ``approval_decision_id`` set by the caller of this node) and performs the
#: capability-scoped Gateway dispatch / paper-grant issuance. Credentials
#: stay behind this callable.
ApprovalDispatcher = Callable[[ResearchState], Mapping[str, Any]]


def _binding_problems(decision: ApprovalDecision, state: ResearchState) -> list[str]:
    """Every way a decision can fail to bind to exactly this run."""
    problems: list[str] = []
    assert state.artifact is not None and state.evaluation is not None
    if decision.artifact_id != state.artifact.artifact_id:
        problems.append("approval rejected: decision.artifact_id != state artifact hash")
    if decision.evaluation_id != state.evaluation.evaluation_id:
        problems.append("approval rejected: decision.evaluation_id != state evaluation id")
    if decision.environment != "paper":
        problems.append("approval rejected: only paper environment is approvable (M7.1)")
    return problems


def approval_gate(
    state: ResearchState, dispatcher: ApprovalDispatcher | None = None
) -> dict[str, Any]:
    """Pause for human approval, validate the decision, then dispatch.

    Returns ``{"approval_decision_id": ...}`` on success, ``{}`` when the
    chain should simply end (failed evaluation / research-only run), and
    ``{"errors": [...]}`` on any fail-closed rejection.
    """
    artifact = state.artifact
    evaluation = state.evaluation
    if artifact is None or evaluation is None or not evaluation.passed:
        # Fail-closed upstream: nothing may be approved or dispatched.
        return {}
    if dispatcher is None:
        # Research-only deployment: the contract chain ends at the gate.
        return {}

    # Sanitized interrupt payload: ids and metrics only.
    decision = interrupt(
        {
            "kind": "approval_request",
            "artifact_id": artifact.artifact_id,
            "evaluation_id": evaluation.evaluation_id,
            "metrics": dict(evaluation.metrics),
            "instruction": (
                "核准請以綁定此 artifact_id／evaluation_id 的 ApprovalDecision resume；"
                "paper-only、短效，不可升級 live。"
            ),
        }
    )
    if not isinstance(decision, ApprovalDecision):
        return {"errors": ["approval rejected: resume payload is not an ApprovalDecision"]}
    problems = _binding_problems(decision, state)
    if problems:
        return {"errors": problems}

    try:
        dispatcher(state)
    except Exception as exc:  # noqa: BLE001 — dispatch failure is auditable, not fatal to the record
        return {
            "approval_decision_id": decision.decision_id,
            "errors": [f"gateway dispatch failed: {type(exc).__name__}"],
        }
    return {"approval_decision_id": decision.decision_id}
