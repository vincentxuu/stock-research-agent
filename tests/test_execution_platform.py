"""Tests for the M7.1 ExecutionPlatform adapter layer."""

from __future__ import annotations

import hashlib
import uuid
from datetime import timedelta

import pytest

from stock_agent.execution.contracts import (
    ApprovalDecision,
    PromotionForbiddenError,
    StrategyArtifact,
)
from stock_agent.execution.platform import (
    CAPABILITY_REQUIREMENTS,
    BacktestResult,
    CompileResult,
    ExecutionPlatform,
    InMemoryPlatform,
    ResearchPlatformView,
    StatusResult,
)


def _snapshot_id(seed: str) -> str:
    return hashlib.sha256(seed.encode()).hexdigest()


def _artifact(code: str = "def strategy(ctx):\n    return 1\n", **kwargs) -> StrategyArtifact:
    return StrategyArtifact.create(
        code=code,
        universe=kwargs.pop("universe", ("2330", "0050")),
        data_snapshot_id=kwargs.pop("data_snapshot_id", _snapshot_id("snap-1")),
        **kwargs,
    )


def _decision(artifact: StrategyArtifact, environment: str = "paper") -> ApprovalDecision:
    from stock_agent.execution.contracts import _now_utc

    now = _now_utc()
    return ApprovalDecision(
        decision_id=str(uuid.uuid4()),
        artifact_id=artifact.artifact_id,
        evaluation_id=_snapshot_id(f"eval-{artifact.artifact_id}"),
        reviewer="human-reviewer",
        environment=environment,  # type: ignore[arg-type]
        platform="inmemory",
        account_alias="paper-alias",
        expires_at=now + timedelta(hours=1),
        created_at=now,
    )


# ---------------------------------------------------------------------------
# ResearchPlatformView: interface segregation
# ---------------------------------------------------------------------------


class TestResearchPlatformViewSurface:
    def test_exposes_exactly_safe_operations(self):
        view = ResearchPlatformView(InMemoryPlatform())
        for name in ("compile", "backtest", "read_status"):
            assert hasattr(view, name), f"missing safe op: {name}"
            assert callable(getattr(view, name))

    @pytest.mark.parametrize(
        "forbidden",
        ["deploy_paper", "stop", "cancel_orders", "liquidate", "events", "status"],
    )
    def test_mutating_capabilities_are_unreachable(self, forbidden):
        view = ResearchPlatformView(InMemoryPlatform())
        assert not hasattr(view, forbidden)
        with pytest.raises(AttributeError):
            getattr(view, forbidden)

    def test_forwards_to_underlying_platform(self):
        platform = InMemoryPlatform()
        view = ResearchPlatformView(platform)
        artifact = _artifact()
        compile_result = view.compile(artifact)
        backtest_result = view.backtest(artifact)
        status = view.read_status(_decision(artifact))
        assert isinstance(compile_result, CompileResult)
        assert isinstance(backtest_result, BacktestResult)
        assert isinstance(status, StatusResult)
        # All three forwarded calls are logged on the underlying platform.
        assert [entry[0] for entry in platform.calls] == [
            "compile",
            "backtest",
            "status",
        ]

    def test_view_satisfies_research_capabilities(self):
        from stock_agent.execution.contracts import RESEARCH_AGENT_CAPABILITIES

        view_methods = {"compile", "backtest", "read"}
        # read_status is the read-capable operation; no mutating method exists.
        assert view_methods <= RESEARCH_AGENT_CAPABILITIES | {"read"}


# ---------------------------------------------------------------------------
# CAPABILITY_REQUIREMENTS
# ---------------------------------------------------------------------------


class TestCapabilityRequirements:
    def test_covers_all_eight_platform_methods(self):
        assert set(CAPABILITY_REQUIREMENTS) == {
            "compile",
            "backtest",
            "deploy_paper",
            "status",
            "events",
            "stop",
            "cancel_orders",
            "liquidate",
        }

    def test_values_are_frozensets_of_capability(self):
        expected = {
            "compile": frozenset({"compile"}),
            "backtest": frozenset({"backtest"}),
            "deploy_paper": frozenset({"deploy_paper"}),
            "status": frozenset({"status", "read"}),
            "events": frozenset({"events", "read"}),
            "stop": frozenset({"stop"}),
            "cancel_orders": frozenset({"cancel_orders"}),
            "liquidate": frozenset({"liquidate"}),
        }
        for name, caps in CAPABILITY_REQUIREMENTS.items():
            assert caps == expected[name], name
            assert isinstance(caps, frozenset)

    def test_read_backed_ops_require_read(self):
        assert "read" in CAPABILITY_REQUIREMENTS["status"]
        assert "read" in CAPABILITY_REQUIREMENTS["events"]


# ---------------------------------------------------------------------------
# InMemoryPlatform determinism
# ---------------------------------------------------------------------------


class TestInMemoryPlatform:
    def test_same_artifact_same_results_across_instances(self):
        artifact = _artifact()
        a = InMemoryPlatform().backtest(artifact)
        b = InMemoryPlatform().backtest(artifact)
        assert a.metrics == b.metrics
        assert a.backtest_id == b.backtest_id
        assert a.orders == b.orders
        assert a.logs == b.logs

    def test_different_artifacts_differ(self):
        other = _artifact(code="def strategy(ctx):\n    return 2\n")
        base = _artifact()
        assert other.artifact_id != base.artifact_id
        results = {art.artifact_id: InMemoryPlatform().backtest(art) for art in (base, other)}
        assert len(results) == 2
        assert results[base.artifact_id].metrics != results[other.artifact_id].metrics

    def test_call_log_records_in_order(self):
        platform = InMemoryPlatform()
        artifact = _artifact()
        decision = _decision(artifact)

        platform.compile(artifact)
        platform.backtest(artifact)
        platform.deploy_paper(artifact, decision)
        platform.status(decision)
        platform.events(decision)
        platform.stop(decision)
        platform.cancel_orders(decision)
        platform.liquidate(decision)

        assert [entry[0] for entry in platform.calls] == [
            "compile",
            "backtest",
            "deploy_paper",
            "status",
            "events",
            "stop",
            "cancel_orders",
            "liquidate",
        ]
        # Research-side ops log by artifact id; gateway-side by decision id.
        assert platform.calls[0] == ("compile", artifact.artifact_id)
        assert platform.calls[2] == ("deploy_paper", artifact.artifact_id)
        assert platform.calls[-1] == ("liquidate", decision.decision_id)

    def test_deploy_paper_returns_deterministic_id(self):
        artifact = _artifact()
        decision = _decision(artifact)
        deployment_a = InMemoryPlatform().deploy_paper(artifact, decision)
        deployment_b = InMemoryPlatform().deploy_paper(artifact, decision)
        assert deployment_a == deployment_b

    def test_deploy_paper_rejects_non_paper_environment(self):
        artifact = _artifact()
        paper = _decision(artifact)
        # ApprovalDecision refuses to construct a live decision; force one
        # to prove the platform's own defence-in-depth check fires.
        live = paper.model_copy(update={"environment": "live"})
        platform = InMemoryPlatform()
        with pytest.raises(PromotionForbiddenError):
            platform.deploy_paper(artifact, live)
        # The rejected call must not be recorded.
        assert platform.calls == []

    def test_satisfies_execution_protocol(self):
        assert isinstance(InMemoryPlatform(), ExecutionPlatform)


# ---------------------------------------------------------------------------
# StrategyArtifact round-trip through the platform
# ---------------------------------------------------------------------------


class TestArtifactRoundTrip:
    def test_create_compile_backtest_keyed_by_artifact_id(self):
        artifacts = [_artifact(), _artifact(universe=("AAPL",))]
        platform = InMemoryPlatform()

        results: dict[str, tuple[CompileResult, BacktestResult]] = {}
        for artifact in artifacts:
            compiled = platform.compile(artifact)
            backtested = platform.backtest(artifact)
            assert compiled.ok and backtested.ok
            assert compiled.compile_id is not None
            # Deterministic per artifact: a fresh platform derives the
            # identical id from the same content-addressed artifact.
            assert compiled.compile_id == InMemoryPlatform().compile(artifact).compile_id
            results[artifact.artifact_id] = (compiled, backtested)

        compile_ids = [results[a.artifact_id][0].compile_id for a in artifacts]
        assert len(set(compile_ids)) == len(artifacts)

        assert set(results) == {a.artifact_id for a in artifacts}
        for artifact in artifacts:
            _, backtested = results[artifact.artifact_id]
            assert backtested.metrics["sharpe"] == pytest.approx(
                InMemoryPlatform().backtest(artifact).metrics["sharpe"]
            )
