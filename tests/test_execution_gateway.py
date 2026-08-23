"""M7.1 ExecutionGateway tests.

Runs the Gateway against a stub platform defined here (the real adapter
lives in platform.py, written by a parallel workstream). Focus: hash
re-validation, hard gate, approval boundary, capability matrix, expiry,
idempotency, no-blind-retry on timeout, and credential redaction.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from stock_agent.execution.contracts import (
    RESEARCH_AGENT_CAPABILITIES,
    ApprovalDecision,
    Capability,
    EvaluationReport,
    ExecutionContractError,
    ExpiredApprovalError,
    HardGateFailedError,
    HashMismatchError,
    InsufficientCapabilityError,
    PromotionForbiddenError,
    StrategyArtifact,
)
from stock_agent.execution.gateway import ExecutionGateway
from stock_agent.execution.platform import CAPABILITY_REQUIREMENTS, InMemoryPlatform

SECRET = "SUPER-SECRET-CREDENTIAL-VALUE"
SNAPSHOT_ID = hashlib.sha256(b"snapshot").hexdigest()


# ---------------------------------------------------------------------------
# Stub platform + fixtures
# ---------------------------------------------------------------------------


class StubResult:
    def __init__(self, result_id: str) -> None:
        self.result_id = result_id


class StubPlatform:
    """Records every call so tests can assert exactly-once semantics."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.raise_timeout: bool = False

    def _record(self, operation: str, artifact: StrategyArtifact) -> None:
        self.calls.append((operation, artifact.artifact_id))
        if self.raise_timeout:
            raise TimeoutError("simulated platform timeout")

    def compile(self, artifact: StrategyArtifact) -> StubResult:
        self._record("compile", artifact)
        return StubResult("compile-1")

    def backtest(self, artifact: StrategyArtifact) -> StubResult:
        self._record("backtest", artifact)
        return StubResult("backtest-1")

    def deploy_paper(self, artifact: StrategyArtifact) -> StubResult:
        self._record("deploy_paper", artifact)
        return StubResult("deploy-1")


ALL_CAPABILITIES: frozenset[Capability] = frozenset(
    {
        "compile",
        "backtest",
        "deploy_paper",
        "status",
        "events",
        "stop",
        "cancel_orders",
        "liquidate",
        "read",
    }
)


def make_artifact(code: str = "alpha = 1\n") -> StrategyArtifact:
    return StrategyArtifact.create(
        code=code,
        universe=("2330",),
        data_snapshot_id=SNAPSHOT_ID,
    )


def passing_report(artifact: StrategyArtifact) -> EvaluationReport:
    return EvaluationReport.create(
        artifact_id=artifact.artifact_id,
        citation_valid=True,
        citation_reason="ok",
        point_in_time=True,
        pit_reason="ok",
        out_of_sample=True,
        oos_reason="ok",
        cost_realistic=True,
        cost_reason="ok",
        sample_size_adequate=True,
        sample_reason="ok",
        drawdown_within_limits=True,
        drawdown_reason="ok",
        reproducible=True,
        repro_reason="ok",
        code_policy_ok=True,
        code_policy_reason="ok",
    )


def failing_report(artifact: StrategyArtifact) -> EvaluationReport:
    return EvaluationReport.create(
        artifact_id=artifact.artifact_id,
        citation_valid=False,
        citation_reason="no citation",
        point_in_time=False,
        pit_reason="lookahead",
        out_of_sample=True,
        oos_reason="ok",
        cost_realistic=True,
        cost_reason="ok",
        sample_size_adequate=True,
        sample_reason="ok",
        drawdown_within_limits=True,
        drawdown_reason="ok",
        reproducible=True,
        repro_reason="ok",
        code_policy_ok=True,
        code_policy_reason="ok",
    )


def make_decision(
    artifact: StrategyArtifact,
    evaluation: EvaluationReport,
    *,
    expires_at: datetime | None = None,
    created_at: datetime | None = None,
) -> ApprovalDecision:
    now = datetime.now(UTC)
    return ApprovalDecision(
        decision_id=str(uuid.uuid4()),
        artifact_id=artifact.artifact_id,
        evaluation_id=evaluation.evaluation_id,
        reviewer="quant-owner",
        environment="paper",
        platform="quantconnect",
        account_alias="paper-account-alias",
        expires_at=expires_at or now + timedelta(minutes=10),
        created_at=created_at or now - timedelta(seconds=1),
    )


def make_gateway(
    platform: StubPlatform | None = None,
    *,
    grants: dict[str, frozenset[Capability]] | None = None,
    clock: Any = None,
) -> tuple[ExecutionGateway, StubPlatform]:
    gw = ExecutionGateway(
        platform or StubPlatform(),
        credentials={"api_key": SECRET},
        grants=grants
        if grants is not None
        else {"research": RESEARCH_AGENT_CAPABILITIES, "ops": ALL_CAPABILITIES},
        clock=clock,
    )
    return gw, gw._platform


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestResearchOperations:
    def test_compile_and_backtest_succeed_without_decision(self) -> None:
        gw, platform = make_gateway()
        artifact = make_artifact()
        report = passing_report(artifact)

        compiled = gw.dispatch("research", "compile", artifact, report)
        backtested = gw.dispatch("research", "backtest", artifact, report)

        assert compiled.result_id == "compile-1"
        assert backtested.result_id == "backtest-1"
        assert [op for op, _ in platform.calls] == ["compile", "backtest"]


class TestApprovalBoundary:
    def test_deploy_paper_without_decision_raises(self) -> None:
        gw, platform = make_gateway()
        artifact = make_artifact()

        with pytest.raises(InsufficientCapabilityError):
            gw.dispatch("ops", "deploy_paper", artifact, passing_report(artifact))
        assert platform.calls == []

    def test_deploy_paper_actor_missing_capability(self) -> None:
        gw, platform = make_gateway()
        artifact = make_artifact()
        report = passing_report(artifact)
        decision = make_decision(artifact, report)

        with pytest.raises(InsufficientCapabilityError, match="deploy_paper"):
            gw.dispatch("research", "deploy_paper", artifact, report, decision)
        assert platform.calls == []

    @pytest.mark.parametrize("operation", ["deploy_paper", "stop", "cancel_orders", "liquidate"])
    def test_research_agent_can_never_mutate(self, operation: str) -> None:
        gw, platform = make_gateway()
        artifact = make_artifact()
        report = passing_report(artifact)
        decision = make_decision(artifact, report)

        with pytest.raises(InsufficientCapabilityError):
            gw.dispatch("research", operation, artifact, report, decision)
        assert platform.calls == []


class TestHashAndHardGate:
    def test_decision_artifact_mismatch(self) -> None:
        gw, _ = make_gateway()
        artifact = make_artifact()
        other = make_artifact(code="beta = 2\n")
        report = passing_report(artifact)
        decision = make_decision(artifact, report)

        with pytest.raises(HashMismatchError):
            gw.dispatch("ops", "deploy_paper", other, passing_report(other), decision)

    def test_failing_evaluation_hard_gate(self) -> None:
        gw, platform = make_gateway()
        artifact = make_artifact()
        report = failing_report(artifact)

        assert report.passed is False
        with pytest.raises(HardGateFailedError) as excinfo:
            gw.dispatch("research", "compile", artifact, report)
        assert "citation_valid" in excinfo.value.args[0]
        assert platform.calls == []


class TestExpiry:
    def test_expired_decision_rejected_on_gateway_clock(self) -> None:
        frozen_past = datetime.now(UTC) + timedelta(hours=2)
        gw, _ = make_gateway(clock=lambda: frozen_past)
        artifact = make_artifact()
        report = passing_report(artifact)
        decision = make_decision(artifact, report)  # expires in ~10 min

        with pytest.raises(ExpiredApprovalError):
            gw.dispatch("ops", "deploy_paper", artifact, report, decision)


class TestIdempotency:
    def test_same_key_same_payload_replays_once(self) -> None:
        gw, platform = make_gateway()
        artifact = make_artifact()
        report = passing_report(artifact)

        first = gw.dispatch("research", "compile", artifact, report, idempotency_key="job-42")
        second = gw.dispatch("research", "compile", artifact, report, idempotency_key="job-42")

        assert len(platform.calls) == 1  # platform called exactly once
        assert second is first

    def test_key_reuse_with_different_payload_raises(self) -> None:
        gw, platform = make_gateway()
        artifact_a = make_artifact()
        artifact_b = make_artifact(code="gamma = 3\n")

        gw.dispatch(
            "research", "compile", artifact_a, passing_report(artifact_a), idempotency_key="job-7"
        )
        with pytest.raises(ExecutionContractError, match="idempotency key reuse"):
            gw.dispatch(
                "research",
                "compile",
                artifact_b,
                passing_report(artifact_b),
                idempotency_key="job-7",
            )
        assert len(platform.calls) == 1


class TestTimeoutNoRetry:
    def test_timeout_maps_to_reconciliation_error_called_once(self) -> None:
        gw, platform = make_gateway()
        platform.raise_timeout = True
        artifact = make_artifact()
        report = passing_report(artifact)

        with pytest.raises(ExecutionContractError, match="reconciliation"):
            gw.dispatch("research", "backtest", artifact, report)

        assert len(platform.calls) == 1  # exactly one attempt, no blind retry


class TestLiveDecisionImpossible:
    def test_live_environment_never_constructs(self) -> None:
        artifact = make_artifact()
        with pytest.raises(PromotionForbiddenError):
            ApprovalDecision(
                decision_id=str(uuid.uuid4()),
                artifact_id=artifact.artifact_id,
                evaluation_id=passing_report(artifact).evaluation_id,
                reviewer="quant-owner",
                environment="live",
                platform="quantconnect",
                account_alias="live-account-alias",
                expires_at=datetime.now(UTC) + timedelta(minutes=10),
                created_at=datetime.now(UTC) - timedelta(seconds=1),
            )


class TestCapabilityTableSync:
    def test_gateway_table_matches_platform_table(self) -> None:
        """platform.py owns the authoritative table; the Gateway keeps a
        local copy (it must not import platform.py). This test fails the
        suite if the two ever drift apart."""
        from stock_agent.execution.gateway import CAPABILITY_REQUIREMENTS as gw_table
        from stock_agent.execution.platform import (
            CAPABILITY_REQUIREMENTS as platform_table,
        )

        assert gw_table == platform_table


class TestCredentialRedaction:
    def test_audit_log_and_exceptions_never_contain_credentials(self) -> None:
        gw, _platform = make_gateway()
        artifact = make_artifact()
        report = passing_report(artifact)

        # Exercise success, replay, and several failure paths.
        gw.dispatch("research", "compile", artifact, report, idempotency_key="k1")
        gw.dispatch("research", "compile", artifact, report, idempotency_key="k1")
        for call in (
            lambda: gw.dispatch("ops", "deploy_paper", artifact, report),
            lambda: gw.dispatch(
                "research", "stop", artifact, report, make_decision(artifact, report)
            ),
            lambda: gw.dispatch("research", "compile", artifact, failing_report(artifact)),
            lambda: gw.dispatch("research", "compile", artifact, report, idempotency_key="k2"),
            lambda: gw.dispatch("research", "compile", artifact, report, idempotency_key="k2"),
        ):
            try:
                call()
            except ExecutionContractError as exc:
                assert SECRET not in str(exc)

        assert len(gw.audit_log) >= 5
        blob = json.dumps(list(gw.audit_log))
        assert SECRET not in blob
        for record in gw.audit_log:
            assert set(record) == {
                "actor",
                "operation",
                "artifact_id",
                "decision_id",
                "outcome",
                "timestamp",
            }


class TestRealPlatformIntegration:
    """End-to-end through the Gateway into the REAL ``InMemoryPlatform``.

    Closes the signature-drift class of bug: every operation must reach
    the adapter with its own argument shape (artifact / artifact+decision
    / decision alone), which stub-only tests never exercised.
    """

    def _operator_gateway(self) -> tuple[ExecutionGateway, InMemoryPlatform]:
        platform = InMemoryPlatform()
        gw = ExecutionGateway(
            platform,
            credentials={"api_key": SECRET},
            grants={"operator": ALL_CAPABILITIES},
        )
        return gw, platform

    def test_full_mutation_lifecycle_reaches_platform(self) -> None:
        gw, platform = self._operator_gateway()
        artifact = make_artifact()
        report = passing_report(artifact)
        decision = make_decision(artifact, report)

        deployment_id = gw.dispatch("operator", "deploy_paper", artifact, report, decision)
        status = gw.dispatch("operator", "status", artifact, report, decision)
        events = gw.dispatch("operator", "events", artifact, report, decision)
        stopped = gw.dispatch("operator", "stop", artifact, report, decision)
        cancelled = gw.dispatch("operator", "cancel_orders", artifact, report, decision)
        liquidated = gw.dispatch("operator", "liquidate", artifact, report, decision)

        # Every operation reached the platform exactly once, in order.
        assert [op for op, _ in platform.calls] == [
            "deploy_paper",
            "status",
            "events",
            "stop",
            "cancel_orders",
            "liquidate",
        ]
        # Argument routing: deploy carries the artifact id; the rest the
        # bound decision id (the adapter's calls log records whichever
        # reference it received).
        assert platform.calls[0] == ("deploy_paper", artifact.artifact_id)
        assert all(ref == decision.decision_id for _, ref in platform.calls[1:])

        assert isinstance(deployment_id, str) and deployment_id
        assert status.state == "running"
        assert any(evt["type"] == "heartbeat" for evt in events)
        assert stopped is None and cancelled is None and liquidated is None

    def test_research_ops_against_real_platform(self) -> None:
        gw, platform = self._operator_gateway()
        artifact = make_artifact()
        report = passing_report(artifact)

        compiled = gw.dispatch("operator", "compile", artifact, report)
        backtested = gw.dispatch("operator", "backtest", artifact, report)

        assert [op for op, _ in platform.calls] == ["compile", "backtest"]
        assert all(ref == artifact.artifact_id for _, ref in platform.calls)
        assert compiled.ok and backtested.ok

    def test_capability_requirements_tables_are_identical_per_key(self) -> None:
        """Drift guard: key sets AND per-key frozenset equality."""
        from stock_agent.execution.gateway import (
            CAPABILITY_REQUIREMENTS as gw_table,
        )

        assert set(gw_table) == set(CAPABILITY_REQUIREMENTS)
        for operation, required in CAPABILITY_REQUIREMENTS.items():
            assert gw_table[operation] == required, operation
            assert isinstance(gw_table[operation], frozenset)
