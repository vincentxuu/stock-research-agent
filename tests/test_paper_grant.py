"""M7.2 paper-trading flow tests: grants, deployment, monitoring, envelope.

All tests are offline: QuantConnect I/O goes through a scripted stub
transport, and time is injected so expiry/staleness branches are
deterministic.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from typing import Any

import pytest
from pydantic import ValidationError

from stock_agent.execution.contracts import (
    ApprovalDecision,
    EvaluationReport,
    ExecutionContractError,
    ExpiredApprovalError,
    HardGateFailedError,
    HashMismatchError,
    InsufficientCapabilityError,
    PromotionForbiddenError,
    StrategyArtifact,
)
from stock_agent.execution.paper import (
    HEARTBEAT_STALE_THRESHOLD,
    PaperGrant,
    PaperMonitor,
    PaperSnapshot,
    compare_envelope,
    deploy_paper,
    issue_paper_grant,
)
from stock_agent.execution.platform import BacktestResult
from stock_agent.execution.quantconnect import QCBacktestRecord

SECRET = "SUPER-SECRET-CREDENTIAL-VALUE"
SNAPSHOT_ID = sha256(b"snapshot").hexdigest()
DEPLOY_ID = "L-12345678"
NODE_ID = "L-NODE-1"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class FixedClock:
    """Deterministic clock the code under test can be pointed at."""

    def __init__(self, start: datetime) -> None:
        self._now = start

    def __call__(self) -> datetime:
        return self._now

    def advance(self, **kwargs: Any) -> None:
        self._now += timedelta(**kwargs)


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


class StubTransport:
    """Records (path, payload) calls; pops canned responses per path."""

    def __init__(self, responses: Mapping[str, list[Mapping[str, Any]]]) -> None:
        self._responses = {path: list(items) for path, items in responses.items()}
        self.calls: list[tuple[str, Mapping[str, Any]]] = []

    def __call__(self, path: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        self.calls.append((path, dict(payload)))
        queue = self._responses[path]
        if len(queue) > 1:
            return queue.pop(0)
        return queue[0]


class ExplodingTransport:
    """Raises with attacker-controlled text — must never leak through."""

    def __call__(self, path: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        raise RuntimeError(f"connection dropped near {SECRET}")


def make_decision(
    artifact: StrategyArtifact,
    evaluation: EvaluationReport,
    *,
    now: datetime | None = None,
    expires_at: datetime | None = None,
    environment: str = "paper",
) -> ApprovalDecision:
    base = now or datetime.now(UTC)
    kwargs: dict[str, Any] = {
        "decision_id": str(uuid.uuid4()),
        "artifact_id": artifact.artifact_id,
        "evaluation_id": evaluation.evaluation_id,
        "reviewer": "quant-owner",
        "platform": "quantconnect",
        "account_alias": "paper-account-alias",
        "created_at": base - timedelta(seconds=1),
        "expires_at": expires_at or base + timedelta(minutes=30),
    }
    if environment != "paper":
        # ``environment='live'`` is unconstructable through validation;
        # bypass it to exercise issue_paper_grant's defensive branch.
        kwargs["environment"] = environment
        return ApprovalDecision.model_construct(**kwargs)
    kwargs["environment"] = environment
    return ApprovalDecision(**kwargs)


def _grant_bundle(now: datetime):
    artifact = make_artifact()
    evaluation = passing_report(artifact)
    decision = make_decision(artifact, evaluation, now=now, expires_at=now + timedelta(hours=3))
    grant = issue_paper_grant(
        artifact,
        evaluation,
        decision,
        node_id=NODE_ID,
        account_alias="paper-account-alias",
        clock=FixedClock(now),
    )
    return artifact, evaluation, decision, grant


# ---------------------------------------------------------------------------
# Grant issuance
# ---------------------------------------------------------------------------


class TestGrantIssuance:
    def test_happy_path_binds_ids_and_default_capabilities(self) -> None:
        now = datetime.now(UTC)
        artifact, evaluation, decision, grant = _grant_bundle(now)

        assert uuid.UUID(grant.grant_id).version == 4
        assert grant.artifact_id == artifact.artifact_id
        assert grant.decision_id == decision.decision_id
        assert grant.evaluation_id == evaluation.evaluation_id
        assert grant.platform == "quantconnect"
        assert grant.node_id == NODE_ID
        assert grant.account_alias == "paper-account-alias"
        assert grant.issued_at == now
        assert grant.capabilities == frozenset({"deploy_paper", "status", "events", "read"})

    def test_default_expiry_is_one_hour_but_capped_by_decision(self) -> None:
        now = datetime.now(UTC)
        # Decision lives 3 h → grant default 1 h applies.
        _, _, _, grant = _grant_bundle(now)
        assert grant.expires_at == grant.issued_at + timedelta(hours=1)
        # Decision lives only 30 min → grant must not outlive it.
        artifact = make_artifact(code="beta = 2\n")
        evaluation = passing_report(artifact)
        decision = make_decision(
            artifact, evaluation, now=now, expires_at=now + timedelta(minutes=30)
        )
        short = issue_paper_grant(
            artifact,
            evaluation,
            decision,
            node_id=NODE_ID,
            account_alias="a",
            clock=FixedClock(now),
        )
        assert short.expires_at == decision.expires_at

    def test_failing_evaluation_raises_hard_gate_error(self) -> None:
        now = datetime.now(UTC)
        artifact = make_artifact()
        evaluation = failing_report(artifact)
        decision = make_decision(artifact, evaluation, now=now)
        with pytest.raises(HardGateFailedError):
            issue_paper_grant(
                artifact,
                evaluation,
                decision,
                node_id=NODE_ID,
                account_alias="a",
                clock=FixedClock(now),
            )

    def test_evaluation_for_other_artifact_raises_hard_gate_error(self) -> None:
        now = datetime.now(UTC)
        artifact = make_artifact()
        other = make_artifact(code="other = True\n")
        wrong_evaluation = passing_report(other)
        decision = make_decision(artifact, passing_report(artifact), now=now)
        with pytest.raises(HardGateFailedError):
            issue_paper_grant(
                artifact,
                wrong_evaluation,
                decision,
                node_id=NODE_ID,
                account_alias="a",
                clock=FixedClock(now),
            )

    def test_decision_bound_to_other_artifact_raises_hash_mismatch(self) -> None:
        now = datetime.now(UTC)
        artifact = make_artifact()
        evaluation = passing_report(artifact)
        other = make_artifact(code="other = True\n")
        foreign_decision = make_decision(other, passing_report(other), now=now)
        with pytest.raises(HashMismatchError):
            issue_paper_grant(
                artifact,
                evaluation,
                foreign_decision,
                node_id=NODE_ID,
                account_alias="a",
                clock=FixedClock(now),
            )

    def test_expired_decision_raises(self) -> None:
        now = datetime.now(UTC)
        artifact = make_artifact()
        evaluation = passing_report(artifact)
        decision = make_decision(
            artifact, evaluation, now=now, expires_at=now + timedelta(minutes=5)
        )
        late_clock = FixedClock(now + timedelta(hours=1))
        with pytest.raises(ExpiredApprovalError):
            issue_paper_grant(
                artifact,
                evaluation,
                decision,
                node_id=NODE_ID,
                account_alias="a",
                clock=late_clock,
            )

    def test_live_environment_never_receives_a_grant(self) -> None:
        now = datetime.now(UTC)
        artifact = make_artifact()
        evaluation = passing_report(artifact)
        live_decision = make_decision(artifact, evaluation, now=now, environment="live")
        with pytest.raises(PromotionForbiddenError):
            issue_paper_grant(
                artifact,
                evaluation,
                live_decision,
                node_id=NODE_ID,
                account_alias="a",
                clock=FixedClock(now),
            )


# ---------------------------------------------------------------------------
# Grant validators
# ---------------------------------------------------------------------------


class TestGrantValidators:
    @pytest.mark.parametrize(
        "bad_capabilities",
        [
            frozenset({"deploy_paper", "status", "events", "read", "stop"}),
            frozenset({"deploy_paper", "status", "events", "read", "liquidate"}),
            frozenset({"deploy_paper", "status", "events", "cancel_orders"}),
            frozenset({"read"}),
        ],
    )
    def test_capability_set_must_be_exactly_the_four(self, bad_capabilities) -> None:
        now = datetime.now(UTC)
        with pytest.raises(ValidationError, match="never grantable"):
            PaperGrant(
                artifact_id="a" * 64,
                decision_id=str(uuid.uuid4()),
                evaluation_id="b" * 64,
                platform="quantconnect",
                capabilities=bad_capabilities,
                node_id=NODE_ID,
                account_alias="a",
                issued_at=now,
                expires_at=now + timedelta(minutes=30),
            )

    def test_past_expiry_rejected(self) -> None:
        now = datetime.now(UTC)
        with pytest.raises(ValidationError, match="strictly in the future"):
            PaperGrant(
                artifact_id="a" * 64,
                decision_id=str(uuid.uuid4()),
                evaluation_id="b" * 64,
                platform="quantconnect",
                capabilities=frozenset({"deploy_paper", "status", "events", "read"}),
                node_id=NODE_ID,
                account_alias="a",
                issued_at=now - timedelta(hours=2),
                expires_at=now - timedelta(minutes=1),
            )

    def test_max_lifetime_enforced(self) -> None:
        now = datetime.now(UTC)
        caps = frozenset({"deploy_paper", "status", "events", "read"})
        with pytest.raises(ValidationError, match="maximum"):
            PaperGrant(
                artifact_id="a" * 64,
                decision_id=str(uuid.uuid4()),
                evaluation_id="b" * 64,
                platform="quantconnect",
                capabilities=caps,
                node_id=NODE_ID,
                account_alias="a",
                issued_at=now,
                expires_at=now + timedelta(hours=25),
            )
        # Exactly 24 h is allowed.
        grant = PaperGrant(
            artifact_id="a" * 64,
            decision_id=str(uuid.uuid4()),
            evaluation_id="b" * 64,
            platform="quantconnect",
            capabilities=caps,
            node_id=NODE_ID,
            account_alias="a",
            issued_at=now,
            expires_at=now + timedelta(hours=24),
        )
        assert grant.expires_at - grant.issued_at == timedelta(hours=24)


# ---------------------------------------------------------------------------
# deploy_paper (/live/create)
# ---------------------------------------------------------------------------


class TestDeployPaper:
    def _responses(self) -> dict[str, list[Mapping[str, Any]]]:
        return {"/live/create": [{"success": True, "deployId": DEPLOY_ID}]}

    def test_payload_shape_and_returned_deployment_id(self) -> None:
        now = datetime.now(UTC)
        _, _, _, grant = _grant_bundle(now)
        transport = StubTransport(self._responses())

        result = deploy_paper(grant, transport, project_id=42, compile_id="c-1")

        assert result == DEPLOY_ID
        path, payload = transport.calls[0]
        assert path == "/live/create"
        assert payload["versionId"] == "-1"
        assert payload["projectId"] == 42
        assert payload["compileId"] == "c-1"
        assert payload["nodeId"] == NODE_ID
        assert payload["brokerage"]["id"] == "QuantConnectBrokerage"
        assert payload["dataProviders"] == {}

    def test_expired_grant_rejected_before_transport_call(self) -> None:
        now = datetime.now(UTC)
        _, _, _, grant = _grant_bundle(now)
        expired = grant.model_copy(update={"expires_at": now - timedelta(seconds=1)})
        transport = StubTransport({})
        with pytest.raises(ExpiredApprovalError):
            deploy_paper(expired, transport, project_id=42, compile_id="c-1")
        assert transport.calls == []

    def test_missing_deploy_capability_rejected(self) -> None:
        now = datetime.now(UTC)
        _, _, _, grant = _grant_bundle(now)
        readonly = grant.model_copy(update={"capabilities": frozenset({"read"})})
        transport = StubTransport({})
        with pytest.raises(InsufficientCapabilityError):
            deploy_paper(readonly, transport, project_id=42, compile_id="c-1")

    def test_unsuccessful_response_is_contract_error(self) -> None:
        now = datetime.now(UTC)
        _, _, _, grant = _grant_bundle(now)
        transport = StubTransport({"/live/create": [{"success": False, "errors": ["boom"]}]})
        with pytest.raises(ExecutionContractError):
            deploy_paper(grant, transport, project_id=42, compile_id="c-1")

    def test_response_without_deployment_id_is_contract_error(self) -> None:
        now = datetime.now(UTC)
        _, _, _, grant = _grant_bundle(now)
        transport = StubTransport({"/live/create": [{"success": True}]})
        with pytest.raises(ExecutionContractError):
            deploy_paper(grant, transport, project_id=42, compile_id="c-1")


# ---------------------------------------------------------------------------
# Monitoring
# ---------------------------------------------------------------------------


def _live_read() -> Mapping[str, Any]:
    return {
        "success": True,
        "live": {
            "runtimeStatistics": {
                "Equity": "$101,500.00",
                "Net Profit": "$1,500.00",
                "Drawdown": "-2.5%",
            },
            "orders": [
                {
                    "id": 7,
                    "symbol": {"value": "SPY"},
                    "status": "Filled",
                    "quantity": 10,
                    "price": 450.0,
                    "events": [
                        {"fillQuantity": 10, "orderFeeAmount": 1.0},
                        {"fillQuantity": 0, "orderFeeAmount": 0.5},
                    ],
                }
            ],
            "errors": [{"message": "runtime boom"}],
            "errorMessage": "runtime boom",
        },
    }


def _logs_read() -> Mapping[str, Any]:
    return {"success": True, "logs": ["line one", "line two"], "length": 2}


def _live_list(launched_age_s: int, *, include_entry: bool = True) -> Mapping[str, Any]:
    entry: dict[str, Any] | None = None
    if include_entry:
        launched = datetime.now(UTC) - timedelta(seconds=launched_age_s)
        entry = {
            "deployId": DEPLOY_ID,
            "launched": str(int(launched.timestamp())),
            "stopped": None,
            "status": "Running",
        }
    return {"success": True, "live": [entry] if entry else []}


def _make_monitor(clock: FixedClock) -> PaperMonitor:
    return PaperMonitor(project_id=42, clock=clock)


def _transport_for(read: Mapping, logs: Mapping, listing: Mapping) -> StubTransport:
    return StubTransport(
        {
            "/live/read": [read],
            "/live/logs/read": [logs],
            "/live/list": [listing],
        }
    )


class TestPaperMonitor:
    def test_parses_stats_orders_errors_and_logs(self) -> None:
        now = datetime.now(UTC)
        clock = FixedClock(now)
        monitor = _make_monitor(clock)
        transport = _transport_for(_live_read(), _logs_read(), _live_list(60))

        snapshot = monitor.poll(DEPLOY_ID, transport)

        assert snapshot.snapshot_at == now
        assert snapshot.deployment_id == DEPLOY_ID
        assert snapshot.equity == 101500.0
        assert snapshot.net_profit == 1500.0
        assert snapshot.max_drawdown == -2.5
        assert len(snapshot.orders) == 1
        order = snapshot.orders[0]
        assert order.order_id == "7"
        assert order.symbol == "SPY"
        assert order.fee == pytest.approx(1.5)
        assert snapshot.runtime_errors == ("runtime boom",)
        assert snapshot.logs_tail == ("line one", "line two")
        assert snapshot.heartbeat_stale is False
        # All three endpoints consulted exactly once per poll.
        assert [path for path, _ in transport.calls] == [
            "/live/read",
            "/live/logs/read",
            "/live/list",
        ]

    def test_heartbeat_stale_when_last_activity_exceeds_threshold(self) -> None:
        clock = FixedClock(datetime.now(UTC))
        monitor = _make_monitor(clock)
        stale_after = int(HEARTBEAT_STALE_THRESHOLD.total_seconds()) + 60
        transport = _transport_for(_live_read(), _logs_read(), _live_list(stale_after))

        snapshot = monitor.poll(DEPLOY_ID, transport)
        assert snapshot.heartbeat_stale is True

    def test_heartbeat_stale_when_no_list_entry_or_stopped(self) -> None:
        clock = FixedClock(datetime.now(UTC))
        monitor = _make_monitor(clock)
        missing = _transport_for(_live_read(), _logs_read(), _live_list(0, include_entry=False))
        assert monitor.poll(DEPLOY_ID, missing).heartbeat_stale is True

        stopped_listing = _live_list(0)
        stopped_listing = {
            **stopped_listing,
            "live": [{**stopped_listing["live"][0], "stopped": "1700000000"}],
        }
        stopped = _transport_for(_live_read(), _logs_read(), stopped_listing)
        assert monitor.poll(DEPLOY_ID, stopped).heartbeat_stale is True

    def test_history_appends_per_poll(self) -> None:
        clock = FixedClock(datetime.now(UTC))
        monitor = _make_monitor(clock)
        fresh = _live_list(10)

        first = monitor.poll(
            DEPLOY_ID,
            StubTransport(
                {
                    "/live/read": [_live_read()],
                    "/live/logs/read": [_logs_read()],
                    "/live/list": [fresh],
                }
            ),
        )
        clock.advance(minutes=1)
        second = monitor.poll(
            DEPLOY_ID,
            StubTransport(
                {
                    "/live/read": [_live_read()],
                    "/live/logs/read": [_logs_read()],
                    "/live/list": [fresh],
                }
            ),
        )

        assert monitor.history == (first, second)
        assert second.snapshot_at - first.snapshot_at == timedelta(minutes=1)


# ---------------------------------------------------------------------------
# Envelope comparison
# ---------------------------------------------------------------------------


def _snapshot_with_trades() -> PaperSnapshot:
    from stock_agent.execution.paper import PaperOrder

    orders = (
        PaperOrder(order_id="1", symbol="SPY", status="Filled", fee=1.0),
        PaperOrder(order_id="2", symbol="QQQ", status="Filled", fee=1.0),
    )
    return PaperSnapshot(
        snapshot_at=datetime.now(UTC),
        deployment_id=DEPLOY_ID,
        equity=110000.0,
        net_profit=10000.0,  # starting equity 100k → return 10.0%
        max_drawdown=-5.0,
        orders=orders,
    )


def _record(statistics: Mapping[str, str], n_orders: int) -> QCBacktestRecord:
    return QCBacktestRecord(
        artifact_id="a" * 64,
        code_sha256="c" * 64,
        project_id=42,
        compile_id="compile-1",
        backtest_id="backtest-1",
        statistics=dict(statistics),
        orders=tuple({"id": str(i)} for i in range(n_orders)),
        created_at=datetime.now(UTC),
        status="Completed.",
    )


class TestCompareEnvelope:
    def test_within_envelope_with_exact_delta_math(self) -> None:
        report = compare_envelope(
            _snapshot_with_trades(),
            _record({"Net Profit": "8%", "Drawdown": "-6%", "Total Fees": "$3.00"}, 2),
        )

        assert report.verdict == "within"
        assert set(report.comparisons) == {
            "return",
            "max_drawdown",
            "trade_count",
            "fee_total",
        }
        ret = report.comparisons["return"]
        assert (ret.paper_value, ret.backtest_value, ret.delta) == (10.0, 8.0, 2.0)
        assert ret.within_envelope is True  # |2| <= 0.5 * 8
        dd = report.comparisons["max_drawdown"]
        assert dd.delta == pytest.approx(1.0)  # -5 vs -6
        assert dd.within_envelope is True  # |1| <= 20 pp
        fees = report.comparisons["fee_total"]
        assert fees.delta == pytest.approx(-1.0)
        assert fees.within_envelope is True  # |−1| <= 1.0 * 3

    def test_out_of_envelope_on_return_divergence(self) -> None:
        report = compare_envelope(
            _snapshot_with_trades(),
            _record({"Net Profit": "2%", "Drawdown": "-6%"}, 2),
        )
        assert report.verdict == "out_of_envelope"
        assert report.comparisons["return"].within_envelope is False
        assert report.comparisons["return"].delta == pytest.approx(8.0)

    def test_custom_tolerance_overrides_default(self) -> None:
        snapshot = _snapshot_with_trades()
        record = _record({"Net Profit": "8%"}, 2)
        tight = compare_envelope(snapshot, record, tolerance={"return": 0.1})
        assert tight.comparisons["return"].within_envelope is False
        loose = compare_envelope(
            _snapshot_with_trades(),
            _record({"Net Profit": "2%"}, 2),
            tolerance={"return": 5.0},
        )
        assert loose.comparisons["return"].within_envelope is True

    def test_insufficient_data_when_metrics_missing(self) -> None:
        empty = PaperSnapshot(snapshot_at=datetime.now(UTC), deployment_id=DEPLOY_ID)
        report = compare_envelope(empty, _record({}, 3))
        assert report.verdict == "insufficient_data"
        assert report.comparisons == {}

    def test_partial_data_skips_missing_metrics_only(self) -> None:
        traded = _snapshot_with_trades()
        record = _record({"Drawdown": "-50%"}, 2)  # no Net Profit statistic
        report = compare_envelope(traded, record)
        assert "return" not in report.comparisons
        assert report.verdict == "out_of_envelope"  # drawdown delta 45 pp > 20

    def test_backtest_result_input_supported(self) -> None:
        backtest = BacktestResult(
            ok=True,
            backtest_id="bt-1",
            metrics={"net_profit": 4.0, "max_drawdown": -5.0},
        )
        report = compare_envelope(_snapshot_with_trades(), backtest)
        # Paper return 10.0 vs backtest 4.0 → delta 6 > 0.5 * 4.
        assert report.comparisons["return"].delta == pytest.approx(6.0)
        assert report.comparisons["return"].within_envelope is False

        # Fee metric is absent on this BacktestResult (its orders carry
        # no fee), trade counts equal; return drives the verdict.
        assert "fee_total" not in report.comparisons
        assert report.verdict == "out_of_envelope"


# ---------------------------------------------------------------------------
# Credential hygiene
# ---------------------------------------------------------------------------


class TestCredentialHygiene:
    def test_no_credential_material_in_records_reprs_or_exceptions(self) -> None:
        now = datetime.now(UTC)
        _, _, _, grant = _grant_bundle(now)
        monitor = PaperMonitor(project_id=42, clock=FixedClock(now))
        snapshot = monitor.poll(
            DEPLOY_ID, _transport_for(_live_read(), _logs_read(), _live_list(60))
        )
        report = compare_envelope(snapshot, _record({"Net Profit": "8%"}, 1))

        surfaces: list[str] = [
            repr(grant),
            grant.model_dump_json(),
            repr(snapshot),
            snapshot.model_dump_json(),
            repr(report),
            report.model_dump_json(),
            repr(monitor.history),
        ]
        try:
            deploy_paper(grant, ExplodingTransport(), project_id=1, compile_id="c")
        except ExecutionContractError as exc:
            surfaces.append(str(exc))
            surfaces.append(repr(exc))
        for surface in surfaces:
            assert SECRET not in surface
