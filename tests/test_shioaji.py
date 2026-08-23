"""Tests for the M7.3 Shioaji simulation adapter (SDK seam, ledger, secrets)."""

from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, datetime, timedelta

import pytest

from stock_agent.execution.contracts import (
    ApprovalDecision,
    ExecutionContractError,
    ExpiredApprovalError,
    HashMismatchError,
    InsufficientCapabilityError,
    PromotionForbiddenError,
    StrategyArtifact,
    _now_utc,
)
from stock_agent.execution.platform import (
    CompileResult,
    ExecutionPlatform,
    StatusResult,
)
from stock_agent.execution.shioaji import (
    DealEvent,
    OrderState,
    PaperLedger,
    Position,
    ScriptedShioajiSDK,
    ShioajiCredentials,
    ShioajiSimulationAdapter,
    jsonl_sink,
)

_SECRET_KEY = "sim-secret-key-DO-NOT-LOG"
_API_KEY = "sim-api-key-DO-NOT-LOG"


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _snapshot_id(seed: str) -> str:
    return hashlib.sha256(seed.encode()).hexdigest()


def _artifact(code: str = "def strategy(ctx):\n    return 1\n", **kwargs) -> StrategyArtifact:
    return StrategyArtifact.create(
        code=code,
        universe=kwargs.pop("universe", ("2330",)),
        data_snapshot_id=kwargs.pop("data_snapshot_id", _snapshot_id("snap-shioaji")),
        **kwargs,
    )


def _decision(artifact: StrategyArtifact) -> ApprovalDecision:
    now = _now_utc()
    return ApprovalDecision(
        decision_id=str(uuid.uuid4()),
        artifact_id=artifact.artifact_id,
        evaluation_id=_snapshot_id(f"eval-{artifact.artifact_id}"),
        reviewer="human-reviewer",
        environment="paper",
        platform="shioaji-simulation",
        account_alias="sim-account",
        expires_at=now + timedelta(hours=1),
        created_at=now,
    )


_FIXED_NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _clock() -> datetime:
    return _FIXED_NOW


_CREDENTIALS = ShioajiCredentials(api_key=_API_KEY, secret_key=_SECRET_KEY, person_id="A123456789")


def _adapter(
    sdk: ScriptedShioajiSDK | None = None,
) -> tuple[ShioajiSimulationAdapter, ScriptedShioajiSDK]:
    sdk = sdk if sdk is not None else ScriptedShioajiSDK()
    adapter = ShioajiSimulationAdapter(sdk, _CREDENTIALS, clock=_clock)
    return adapter, sdk


def _deployed_adapter(**sdk_kwargs):
    """Adapter with a logged-in deployment and its matching decision."""
    artifact = _artifact()
    sdk = ScriptedShioajiSDK(**sdk_kwargs)
    adapter, sdk = _adapter(sdk)
    decision = _decision(artifact)
    deployment_id = adapter.deploy_paper(artifact, decision)
    return adapter, sdk, artifact, decision, deployment_id


# ---------------------------------------------------------------------------
# Callback wiring
# ---------------------------------------------------------------------------


class TestCallbackWiring:
    def test_scripted_events_reach_handlers_in_order(self):
        ts0 = datetime(2026, 1, 1, 9, 1, tzinfo=UTC)
        script = [
            OrderState(order_id="SIMO-0001", status="submitted"),
            DealEvent(order_id="SIMO-0001", qty=40, price=610.0, ts=ts0),
            DealEvent(order_id="SIMO-0001", qty=60, price=611.0, ts=ts0),
            OrderState(order_id="SIMO-0001", status="filled", filled_qty=100),
        ]
        sdk = ScriptedShioajiSDK(script=script)
        seen_orders: list[OrderState] = []
        seen_deals: list[DealEvent] = []
        sdk.on_order(seen_orders.append)
        sdk.on_deal(seen_deals.append)
        sdk.pump()
        assert [s.status for s in seen_orders] == ["submitted", "filled"]
        assert [d.qty for d in seen_deals] == [40, 60]
        assert [d.price for d in seen_deals] == [610.0, 611.0]

    def test_pump_partial_delivers_prefix_then_rest(self):
        ts = datetime(2026, 1, 1, 9, 2, tzinfo=UTC)
        sdk = ScriptedShioajiSDK(script=[DealEvent("A", 1, 10.0, ts), DealEvent("B", 2, 20.0, ts)])
        deals: list[DealEvent] = []
        sdk.on_deal(deals.append)
        assert len(sdk.pump(1)) == 1
        assert [d.order_id for d in deals] == ["A"]
        sdk.pump()
        assert [d.order_id for d in deals] == ["A", "B"]


# ---------------------------------------------------------------------------
# Order lifecycle through the adapter
# ---------------------------------------------------------------------------


class TestOrderLifecycle:
    def test_place_submitted_filled_via_callbacks(self):
        ts = datetime(2026, 1, 2, 9, 0, tzinfo=UTC)
        adapter, sdk, _artifact_unused, decision, _ = _deployed_adapter(
            script=[
                DealEvent("SIMO-0001", 100, 612.0, ts),
                OrderState("SIMO-0001", "filled", filled_qty=100, price=612.0),
            ]
        )
        result = adapter.submit_order(decision, code="2330", action="buy", qty=100, price=612.0)
        assert result.order_id == "SIMO-0001"

        status = adapter.status(decision)
        assert isinstance(status, StatusResult)
        assert status.state == "running"
        assert status.open_orders[0]["order_id"] == "SIMO-0001"

        sdk.pump()
        report = adapter.reconcile(decision)
        assert report.ok
        assert report.matched == 1

    def test_cancel_path(self):
        adapter, sdk, _, decision, _ = _deployed_adapter()
        result = adapter.submit_order(decision, code="2330", action="sell", qty=50, price=None)
        adapter.cancel_orders(decision)
        states = {s.order_id: s for s in sdk.update_status()}
        assert states[result.order_id].status == "cancelled"

    def test_failed_place_surfaces_truncated_error(self):
        adapter, _sdk, _, decision, _ = _deployed_adapter(
            fail_place_with=RuntimeError(
                "order rejected\naccount A123456789 token=sim-secret-key-DO-NOT-LOG detail line 3"
            )
        )
        with pytest.raises(ExecutionContractError) as excinfo:
            adapter.submit_order(decision, code="2330", action="buy", qty=100)
        message = str(excinfo.value)
        # First line kept, class name kept...
        assert "RuntimeError" in message
        assert "order rejected" in message
        # ...full contents (later lines with account/secret) dropped.
        assert "A123456789" not in message
        assert _SECRET_KEY not in message

    def test_compile_is_noop_ok_and_backtest_unsupported(self):
        adapter, _ = _adapter()
        artifact = _artifact()
        result = adapter.compile(artifact)
        assert isinstance(result, CompileResult)
        assert result.ok
        with pytest.raises(InsufficientCapabilityError):
            adapter.backtest(artifact)


# ---------------------------------------------------------------------------
# stop vs cancel_orders vs liquidate are three different operations
# ---------------------------------------------------------------------------


class TestThreeDistinctRiskOperations:
    def _scenario(self):
        ts = datetime(2026, 1, 3, 9, 0, tzinfo=UTC)
        initial_open = [OrderState("OPEN-1", "submitted", filled_qty=0)]
        positions = (Position(code="2330", qty=100, avg_price=600.0),)
        return _deployed_adapter(initial_open=initial_open, positions=positions) + (ts,)

    def test_stop_halts_signals_but_leaves_orders_and_positions(self):
        adapter, sdk, _, decision, _, _ = self._scenario()
        adapter.stop(decision)
        assert adapter.status(decision).state == "stopped"
        # Open order NOT cancelled, position NOT flattened.
        assert ("cancel_order", "OPEN-1") not in sdk.calls
        assert not any(call[0] == "place_order" for call in sdk.calls)
        assert adapter.status(decision).positions[0]["qty"] == "100"
        with pytest.raises(ExecutionContractError, match="halted"):
            adapter.submit_order(decision, code="2330", action="buy", qty=10)

    def test_cancel_orders_cancels_open_only_keeps_positions(self):
        adapter, sdk, _, decision, _, _ = self._scenario()
        adapter.cancel_orders(decision)
        assert ("cancel_order", "OPEN-1") in sdk.calls
        assert not any(call[0] == "place_order" for call in sdk.calls)
        assert adapter.status(decision).state == "running"
        assert adapter.status(decision).positions[0]["qty"] == "100"
        # Signals still flow after a plain cancel.
        adapter.submit_order(decision, code="0050", action="buy", qty=10)

    def test_liquidate_cancels_and_flattens(self):
        adapter, sdk, _, decision, _, _ = self._scenario()
        adapter.liquidate(decision)
        assert ("cancel_order", "OPEN-1") in sdk.calls
        flatten_calls = [call for call in sdk.calls if call[0] == "place_order"]
        assert flatten_calls == [("place_order", "2330", "sell", "100")]
        # The flattening order is recorded as intended in the ledger.
        intended = adapter._ledger.intended()
        assert list(intended.values())[-1]["action"] == "sell"


# ---------------------------------------------------------------------------
# PaperLedger reconciliation
# ---------------------------------------------------------------------------


class TestLedgerReconciliation:
    def _ledger_with_intended(self, order_id="SIMO-0001", qty=100):
        ledger = PaperLedger(clock=lambda: _FIXED_NOW)
        ledger.record_intended(order_id=order_id, code="2330", action="buy", qty=qty, price=600.0)
        return ledger

    def test_perfect_match(self):
        ledger = self._ledger_with_intended()
        report = ledger.reconcile([OrderState("SIMO-0001", "filled", filled_qty=100)])
        assert report.ok
        assert report.matched == 1
        assert not report.intended_not_filled
        assert not report.unexpected_fills
        assert not report.partial_fills

    def test_missing_fill(self):
        ledger = self._ledger_with_intended()
        report = ledger.reconcile([OrderState("SIMO-0001", "submitted", filled_qty=0)])
        assert not report.ok
        assert report.intended_not_filled == ("SIMO-0001",)

    def test_unexpected_fill(self):
        ledger = self._ledger_with_intended()
        ledger.entries.clear()
        report = ledger.reconcile([OrderState("GHOST-9", "filled", filled_qty=25)])
        assert not report.ok
        assert report.unexpected_fills == ("GHOST-9",)

    def test_partial_fill_flagged(self):
        ledger = self._ledger_with_intended(qty=100)
        report = ledger.reconcile([OrderState("SIMO-0001", "submitted", filled_qty=40)])
        assert not report.ok
        assert report.partial_fills == ("SIMO-0001",)
        assert report.intended_not_filled == ()

    def test_ledger_realized_pnl_from_fills(self):
        ts = _FIXED_NOW
        ledger = PaperLedger(clock=lambda: _FIXED_NOW)
        ledger.record_intended(order_id="B1", code="2330", action="buy", qty=100, price=600.0)
        ledger.record_fill(DealEvent("B1", 100, 600.0, ts), action="buy")
        ledger.record_intended(order_id="S1", code="2330", action="sell", qty=100, price=610.0)
        ledger.record_fill(DealEvent("S1", 100, 610.0, ts), action="sell")
        assert ledger.realized_pnl() == pytest.approx(1000.0)

    def test_jsonl_sink_writes_entries_without_secrets(self, tmp_path):
        path = tmp_path / "ledger.jsonl"
        sink = jsonl_sink(str(path))
        ledger = PaperLedger(sink=sink, clock=lambda: _FIXED_NOW)
        ledger.record_intended(order_id="X1", code="2330", action="buy", qty=1, price=1.0)
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        assert "kind" in lines[0]
        assert _SECRET_KEY not in path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Secrets boundary
# ---------------------------------------------------------------------------


class TestSecretsRedaction:
    def test_credentials_repr_str_redacted(self):
        text_repr = repr(_CREDENTIALS)
        text_str = str(_CREDENTIALS)
        for surface in (text_repr, text_str):
            assert _SECRET_KEY not in surface
            assert _API_KEY not in surface
            assert "A123456789" not in surface
            assert "<redacted>" in surface

    def test_sdk_call_log_carries_no_credentials(self):
        sdk = ScriptedShioajiSDK()
        sdk.login(_API_KEY, _SECRET_KEY)
        flat = repr(sdk.calls)
        assert _SECRET_KEY not in flat
        assert _API_KEY not in flat

    def test_login_failure_message_redacted(self):
        class ExplodingSDK(ScriptedShioajiSDK):
            def login(self, api_key: str, secret_key: str):
                raise ValueError(
                    f"auth failed for key {_API_KEY} secret {_SECRET_KEY}\nsecond line"
                )

        exploding = ExplodingSDK()
        adapter = ShioajiSimulationAdapter(exploding, _CREDENTIALS, clock=_clock)
        artifact = _artifact()
        decision = _decision(artifact)
        with pytest.raises(ExecutionContractError) as excinfo:
            adapter.deploy_paper(artifact, decision)
        message = str(excinfo.value)
        assert _API_KEY not in message
        assert _SECRET_KEY not in message
        assert "ValueError" in message
        assert "second line" not in message

    def test_events_and_status_records_free_of_secrets(self):
        ts = _FIXED_NOW
        adapter, sdk, _artifact_unused, decision, deployment_id = _deployed_adapter(
            script=[DealEvent("SIMO-0001", 10, 600.0, ts)]
        )
        adapter.submit_order(decision, code="2330", action="buy", qty=10, price=600.0)
        sdk.pump()
        blob = repr(adapter.events(decision)) + repr(adapter.status(decision))
        blob += repr(adapter.reconcile(decision))
        assert _SECRET_KEY not in blob
        assert _API_KEY not in blob
        assert deployment_id.startswith("saj-sim-")


# ---------------------------------------------------------------------------
# Decision validation on mutating ops
# ---------------------------------------------------------------------------


class TestDecisionValidation:
    @pytest.mark.parametrize("operation", ["deploy_paper", "stop", "cancel_orders", "liquidate"])
    def test_missing_or_mismatched_decision_rejected(self, operation):
        adapter, _, _artifact_unused, decision, _ = _deployed_adapter()
        other_artifact = _artifact(code="def strategy(ctx):\n    return 2\n")
        if operation == "deploy_paper":
            with pytest.raises(HashMismatchError):
                getattr(adapter, operation)(other_artifact, decision)
        else:
            wrong = ApprovalDecision(
                decision_id=str(uuid.uuid4()),
                artifact_id=other_artifact.artifact_id,
                evaluation_id=_snapshot_id(f"eval-{other_artifact.artifact_id}"),
                reviewer="human-reviewer",
                environment="paper",
                platform="shioaji-simulation",
                account_alias="sim-account",
                expires_at=_now_utc() + timedelta(hours=1),
                created_at=_now_utc() - timedelta(minutes=1),
            )
            with pytest.raises((HashMismatchError, ExecutionContractError)):
                getattr(adapter, operation)(wrong)

    def test_expired_clock_rejected_on_mutating_ops(self):
        artifact = _artifact()
        sdk = ScriptedShioajiSDK()
        offset = [timedelta(0)]

        def advancing_clock():
            return _now_utc() + offset[0]

        adapter = ShioajiSimulationAdapter(sdk, _CREDENTIALS, clock=advancing_clock)
        decision = ApprovalDecision(
            decision_id=str(uuid.uuid4()),
            artifact_id=artifact.artifact_id,
            evaluation_id=_snapshot_id(f"eval-{artifact.artifact_id}"),
            reviewer="human-reviewer",
            environment="paper",
            platform="shioaji-simulation",
            account_alias="sim-account",
            expires_at=_now_utc() + timedelta(hours=1),
            created_at=_now_utc(),
        )
        adapter.deploy_paper(artifact, decision)  # valid at deploy time
        offset[0] = timedelta(hours=2)  # the approval is now expired on our clock
        with pytest.raises(ExpiredApprovalError):
            adapter.stop(decision)
        with pytest.raises(ExpiredApprovalError):
            adapter.cancel_orders(decision)
        with pytest.raises(ExpiredApprovalError):
            adapter.liquidate(decision)
        with pytest.raises(ExpiredApprovalError):
            adapter.submit_order(decision, code="2330", action="buy", qty=1)

    def test_live_environment_is_unconstructible_and_rejected(self):
        # Contracts refuse live decisions outright (M7.4 reservation).
        artifact = _artifact()
        now = _now_utc()
        with pytest.raises(PromotionForbiddenError):
            ApprovalDecision(
                decision_id=str(uuid.uuid4()),
                artifact_id=artifact.artifact_id,
                evaluation_id=_snapshot_id(f"eval-{artifact.artifact_id}"),
                reviewer="human-reviewer",
                environment="live",
                platform="shioaji-simulation",
                account_alias="sim-account",
                expires_at=now + timedelta(hours=1),
                created_at=now,
            )


# ---------------------------------------------------------------------------
# Structural no-polling invariant
# ---------------------------------------------------------------------------


class TestNoPollingSurface:
    def test_no_market_data_polling_api_exists(self):
        adapter, _ = _adapter()
        public_names = {name for name in dir(adapter) if not name.startswith("_")}
        forbidden = ("poll", "quote", "tick", "snapshot", "subscribe_quotes_poll")
        offenders = {
            name for name in public_names if any(word in name.lower() for word in forbidden)
        }
        assert not offenders, f"polling-shaped API leaked onto the adapter: {offenders}"

    def test_public_surface_is_exactly_expected(self):
        adapter, _ = _adapter()
        assert set(dir(adapter)) - {n for n in dir(adapter) if n.startswith("_")} == {
            "backtest",
            "cancel_orders",
            "compile",
            "deploy_paper",
            "events",
            "liquidate",
            "pnl",
            "reconcile",
            "status",
            "stop",
            "submit_order",
        }

    def test_satisfies_execution_platform_protocol(self):
        adapter, _ = _adapter()
        assert isinstance(adapter, ExecutionPlatform)


# ---------------------------------------------------------------------------
# P&L view
# ---------------------------------------------------------------------------


class TestPnl:
    def test_realized_plus_unrealized_with_marks(self):
        ts = _FIXED_NOW
        script = [
            DealEvent("SIMO-0001", 100, 600.0, ts),
            OrderState("SIMO-0001", "filled", filled_qty=100, price=600.0),
        ]
        adapter, sdk, _artifact_unused, decision, _ = _deployed_adapter(
            script=script, positions=(Position(code="2330", qty=100, avg_price=600.0),)
        )
        adapter.submit_order(decision, code="2330", action="buy", qty=100, price=600.0)
        sdk.pump()

        # The buy fill is a cash outflow: realized -60_000. Mark at
        # 615 over the 600 avg price → unrealized +1_500.
        pnl = adapter.pnl(decision, marks={"2330": 615.0})
        assert pnl.realized == pytest.approx(-60_000.0)
        assert pnl.unrealized == pytest.approx(1500.0)
        assert pnl.unmarked == ()

        # A later sell fill books the offsetting inflow.
        sell_ledger = PaperLedger(clock=lambda: _FIXED_NOW)
        sell_ledger.record_fill(DealEvent("S", 100, 610.0, ts), action="sell")
        assert sell_ledger.realized_pnl() == pytest.approx(61_000.0)

    def test_unmarked_positions_reported_not_polled(self):
        adapter, _, _, decision, _ = _deployed_adapter(
            positions=(Position(code="0050", qty=10, avg_price=50.0),)
        )
        pnl = adapter.pnl(decision)
        assert pnl.unmarked == ("0050",)
        assert pnl.unrealized == 0.0
