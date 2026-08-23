"""Tests for the M7.2 QuantConnect Cloud adapter (compile + backtest only)."""

from __future__ import annotations

import base64
import json
import urllib.error
from collections.abc import Mapping
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from stock_agent.execution.contracts import (
    ExecutionContractError,
    InsufficientCapabilityError,
    StrategyArtifact,
)
from stock_agent.execution.quantconnect import (
    QCBacktestRecord,
    QuantConnectAdapter,
    QuantConnectCredentials,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_USER_ID = "424242"
_API_TOKEN = "secret-token-do-not-leak"


def _credentials() -> QuantConnectCredentials:
    return QuantConnectCredentials(user_id=_USER_ID, api_token=_API_TOKEN)


def _snapshot_id(seed: str) -> str:
    return sha256(seed.encode()).hexdigest()


def _artifact(**kwargs) -> StrategyArtifact:
    return StrategyArtifact.create(
        code=kwargs.pop("code", "def strategy(ctx):\n    return 1\n"),
        universe=kwargs.pop("universe", ("2330",)),
        data_snapshot_id=kwargs.pop("data_snapshot_id", _snapshot_id("snap-qc")),
        **kwargs,
    )


class StubTransport:
    """Records every (path, payload) call; replays canned responses."""

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, Mapping[str, Any]]] = []

    def __call__(self, path: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        self.calls.append((path, dict(payload)))
        if not self._responses:
            raise AssertionError(f"unexpected extra call: {path}")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def paths(self) -> list[str]:
        return [path for path, _ in self.calls]


class SleepSpy:
    def __init__(self) -> None:
        self.intervals: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.intervals.append(seconds)


def _project_created() -> Mapping[str, Any]:
    return {
        "success": True,
        "projects": [{"projectId": 123, "language": "Py", "leanVersionId": 7}],
        "versions": [],
    }


def _order(order_id: int, symbol: str = "2330") -> Mapping[str, Any]:
    return {
        "id": order_id,
        "symbol": {"value": symbol, "id": f"TW {symbol} X"},
        "type": 0,
        "status": 3,
        "quantity": 100 * order_id,
        "price": 600.0 + order_id,
        "direction": 0,
        "time": "2026-08-23T00:00:00Z",
    }


def _backtest_read(
    *,
    completed: bool,
    statistics: Mapping[str, str] | None = None,
    error: str = "",
    stacktrace: str = "",
) -> Mapping[str, Any]:
    summary: dict[str, Any] = {
        "backtestId": "bt-1",
        "completed": completed,
        "progress": 1.0 if completed else 0.5,
        "status": "Completed." if completed else "In Progress...",
        "error": error,
        "stacktrace": stacktrace,
        "statistics": dict(statistics or {}),
    }
    return {"success": True, "backtest": summary}


# ---------------------------------------------------------------------------
# Auth header math
# ---------------------------------------------------------------------------


class TestAuthHeader:
    def test_known_token_and_timestamp_produce_exact_headers(self) -> None:
        credentials = _credentials()
        timestamp = "1700000000"
        expected_hash = sha256(b"secret-token-do-not-leak:1700000000").hexdigest()
        expected_auth = base64.b64encode(f"{_USER_ID}:{expected_hash}".encode()).decode()
        headers = QuantConnectAdapter._auth_header(credentials, timestamp)
        assert headers == {"Authorization": f"Basic {expected_auth}", "Timestamp": timestamp}

    def test_integer_timestamp_matches_string_timestamp(self) -> None:
        credentials = _credentials()
        assert QuantConnectAdapter._auth_header(credentials, 1700000000) == (
            QuantConnectAdapter._auth_header(credentials, "1700000000")
        )


# ---------------------------------------------------------------------------
# Compile
# ---------------------------------------------------------------------------


class TestCompile:
    def test_happy_path_call_order_and_result(self) -> None:
        transport = StubTransport(
            [
                _project_created(),  # /projects/create
                {"success": True},  # /files/create
                {"success": True, "compileId": "c-1", "state": "InQueue"},  # /compile/create
                {"success": True, "compileId": "c-1", "state": "InQueue"},  # poll 1
                {"success": True, "compileId": "c-1", "state": "BuildSuccess"},  # poll 2
            ]
        )
        sleep = SleepSpy()
        adapter = QuantConnectAdapter(transport, sleep=sleep)
        artifact = _artifact()

        result = adapter.compile(artifact)

        assert result.ok is True
        assert result.compile_id == "c-1"
        assert result.errors == ()
        assert transport.paths() == [
            "/projects/create",
            "/files/create",
            "/compile/create",
            "/compile/read",
            "/compile/read",
        ]
        # Project created as Python under the derived name.
        project_payload = transport.calls[0][1]
        assert project_payload["language"] == "Py"
        assert project_payload["name"] == f"stock-agent-{artifact.artifact_id[:16]}"
        # Code pushed before compiling.
        files_payload = transport.calls[1][1]
        assert files_payload == {"projectId": 123, "name": "main.py", "content": artifact.code}
        # Polled with the fresh compile id at the documented interval.
        assert sleep.intervals == [5.0]
        poll_payload = transport.calls[3][1]
        assert poll_payload == {"projectId": 123, "compileId": "c-1"}
        # Engine version captured from the project.
        assert adapter._engine_version == "7"

    def test_build_error_surfaces_logs_as_errors(self) -> None:
        transport = StubTransport(
            [
                _project_created(),
                {"success": True},
                {"success": True, "compileId": "c-2", "state": "InQueue"},
                {
                    "success": True,
                    "compileId": "c-2",
                    "state": "BuildError",
                    "logs": ["SyntaxError on line 3", "boom"],
                },
            ]
        )
        adapter = QuantConnectAdapter(transport, sleep=SleepSpy())

        result = adapter.compile(_artifact())

        assert result.ok is False
        assert result.compile_id == "c-2"
        assert result.errors == ("SyntaxError on line 3", "boom")

    def test_project_created_only_once_across_operations(self) -> None:
        transport = StubTransport(
            [
                # Compile 1: create project, push code, compile.
                _project_created(),
                {"success": True},
                {"success": True, "compileId": "c-1", "state": "BuildSuccess"},
                # Compile 2: same project (cached), push code again, compile.
                {"success": True},
                {"success": True, "compileId": "c-1", "state": "BuildSuccess"},
            ]
        )
        adapter = QuantConnectAdapter(transport, sleep=SleepSpy())
        artifact = _artifact()
        adapter.compile(artifact)
        adapter.compile(artifact)
        assert transport.paths().count("/projects/create") == 1


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------


class TestBacktest:
    def test_happy_path_parameters_orders_statistics_and_record(self, tmp_path: Path) -> None:
        sink_file = tmp_path / "record.json"
        recorded: list[QCBacktestRecord] = []

        def sink(record: QCBacktestRecord) -> None:
            recorded.append(record)
            sink_file.write_text(json.dumps(record.model_dump(mode="json"), default=str))

        transport = StubTransport(
            [
                _project_created(),  # /projects/create
                {"success": True},  # /files/create
                {"success": True, "compileId": "c-9", "state": "BuildSuccess"},
                {  # /backtests/create
                    "success": True,
                    "backtest": {"backtestId": "bt-9", "name": "stock-agent-x"},
                },
                _backtest_read(completed=False),  # /backtests/read (in progress)
                _backtest_read(  # /backtests/read (done)
                    completed=True,
                    statistics={
                        "Sharpe Ratio": "1.25",
                        "Compounding Annual Return": "18.5%",
                        "Drawdown": "-$4,200.50",
                        "Net Profit": "33.3%",
                    },
                ),
                {"orders": [_order(1), _order(2)], "length": 3},  # page 1
                {"orders": [_order(3)], "length": 3},  # page 2
            ]
        )
        sleep = SleepSpy()
        adapter = QuantConnectAdapter(transport, sleep=sleep, record_sink=sink)
        artifact = _artifact(parameters={"threshold": 0.7})

        result = adapter.backtest(artifact)
        # Compile was reused implicitly (no second compile/create).
        assert transport.paths().count("/compile/create") == 1
        assert transport.calls[3][0] == "/backtests/create"
        create_payload = transport.calls[3][1]
        assert create_payload["projectId"] == 123
        assert create_payload["compileId"] == "c-9"

        assert result.ok is True
        assert result.backtest_id == "bt-9"
        assert result.metrics == {
            "sharpe": 1.25,
            "annual_return": 18.5,
            "max_drawdown": -4200.5,
            "net_profit": 33.3,
        }
        assert [dict(o) for o in result.orders] == [
            {
                "id": "1",
                "symbol": "2330",
                "type": "0",
                "status": "3",
                "quantity": "100",
                "price": "601.0",
                "direction": "0",
                "time": "2026-08-23T00:00:00Z",
            },
            {
                "id": "2",
                "symbol": "2330",
                "type": "0",
                "status": "3",
                "quantity": "200",
                "price": "602.0",
                "direction": "0",
                "time": "2026-08-23T00:00:00Z",
            },
            {
                "id": "3",
                "symbol": "2330",
                "type": "0",
                "status": "3",
                "quantity": "300",
                "price": "603.0",
                "direction": "0",
                "time": "2026-08-23T00:00:00Z",
            },
        ]
        # Orders were paged: first window 0..100, second 2..102.
        order_calls = [
            (p, payload) for p, payload in transport.calls if p == "/backtests/orders/read"
        ]
        assert order_calls[0][1]["start"] == 0 and order_calls[0][1]["end"] == 100
        assert order_calls[1][1]["start"] == 2

        # Run record persisted with provenance — and no credential material.
        record = recorded[0]
        assert record.artifact_id == artifact.artifact_id
        assert record.code_sha256 == sha256(artifact.code.encode()).hexdigest()
        assert record.project_id == 123
        assert record.compile_id == "c-9"
        assert record.backtest_id == "bt-9"
        assert record.engine_version == "7"
        assert record.parameters == {"threshold": 0.7}
        assert record.statistics["Sharpe Ratio"] == "1.25"
        assert len(record.orders) == 3
        raw = sink_file.read_text()
        assert record.artifact_id in raw
        assert record.code_sha256 in raw
        assert "sharpe" not in raw  # metrics live in the result; stats are verbatim
        assert _API_TOKEN not in raw and _USER_ID not in raw
        assert "api_token" not in raw and "user_id" not in raw

    def test_runtime_error_maps_to_failed_result(self) -> None:
        transport = StubTransport(
            [
                _project_created(),
                {"success": True},
                {"success": True, "compileId": "c-8", "state": "BuildSuccess"},
                {"success": True, "backtest": {"backtestId": "bt-8"}},
                _backtest_read(
                    completed=False,
                    error="Index out of range",
                    stacktrace="Traceback ...",
                ),
                {"orders": [], "length": 0},
            ]
        )
        adapter = QuantConnectAdapter(transport, sleep=SleepSpy(), record_sink=lambda r: None)

        result = adapter.backtest(_artifact())

        assert result.ok is False
        assert result.errors == ("Index out of range", "Traceback ...")
        assert result.orders == ()

    def test_recompiles_when_no_cached_success(self) -> None:
        transport = StubTransport(
            [
                _project_created(),
                {"success": True},
                {"success": True, "compileId": "c-1", "state": "BuildSuccess"},
                {"success": True, "backtest": {"backtestId": "bt-1"}},
                _backtest_read(completed=True),
                {"orders": [], "length": 0},
            ]
        )
        adapter = QuantConnectAdapter(transport, sleep=SleepSpy(), record_sink=lambda r: None)

        result = adapter.backtest(_artifact())

        assert result.ok is True
        # projects/create -> files/create -> compile/create -> read...
        assert transport.paths()[2] == "/compile/create"

    def test_backtest_without_prior_compile_reuses_compile_flow(self) -> None:
        # A failed compile must trigger a re-compile inside backtest().
        transport = StubTransport(
            [
                _project_created(),
                {"success": True},
                {"success": True, "compileId": "bad", "state": "BuildError", "logs": ["nope"]},
            ]
        )
        adapter = QuantConnectAdapter(transport, sleep=SleepSpy(), record_sink=lambda r: None)
        artifact = _artifact()
        failed = adapter.compile(artifact)
        assert failed.ok is False

        transport._responses.extend(
            [
                {"success": True},
                {"success": True, "compileId": "good", "state": "BuildSuccess"},
                {"success": True, "backtest": {"backtestId": "bt-ok"}},
                _backtest_read(completed=True),
                {"orders": [], "length": 0},
            ]
        )
        result = adapter.backtest(artifact)

        assert result.ok is True
        assert transport.paths()[-5:] == [
            "/files/create",
            "/compile/create",
            "/backtests/create",
            "/backtests/read",
            "/backtests/orders/read",
        ]


# ---------------------------------------------------------------------------
# Unsupported operations (M7.2 scope)
# ---------------------------------------------------------------------------


class TestUnsupportedOperations:
    @pytest.mark.parametrize(
        "operation",
        ["deploy_paper", "status", "events", "stop", "cancel_orders", "liquidate"],
    )
    def test_everything_else_raises_insufficient_capability(self, operation: str) -> None:
        adapter = QuantConnectAdapter(StubTransport([]), sleep=SleepSpy())
        with pytest.raises(InsufficientCapabilityError, match="M7.2 scope"):
            if operation == "deploy_paper":
                getattr(adapter, operation)(None, None)
            else:
                getattr(adapter, operation)(None)


# ---------------------------------------------------------------------------
# Transport failure handling & credential redaction
# ---------------------------------------------------------------------------


class TestTransportFailuresAndRedaction:
    def test_http_401_becomes_contract_error_mentioning_reauth(self) -> None:
        def failing_transport(path: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
            raise urllib.error.HTTPError("https://qc", 401, "Unauthorized", None, None)  # type: ignore[arg-type]

        adapter = QuantConnectAdapter(failing_transport, sleep=SleepSpy())
        with pytest.raises(ExecutionContractError) as excinfo:
            adapter.compile(_artifact())
        message = str(excinfo.value)
        assert "re-authenticate" in message
        assert "clock skew" in message
        # The exception never leaks credential material.
        assert _USER_ID not in message and _API_TOKEN not in message

    def test_credentials_repr_and_str_are_redacted(self) -> None:
        credentials = _credentials()
        for rendered in (repr(credentials), str(credentials)):
            assert _USER_ID not in rendered
            assert _API_TOKEN not in rendered
            assert "<redacted>" in rendered

    def test_frozen_dataclass_equality_uses_real_values(self) -> None:
        assert _credentials() == _credentials()

    def test_default_record_sink_writes_json_without_credentials(self, tmp_path: Path) -> None:
        from stock_agent.execution.quantconnect import _default_record_sink

        record = QCBacktestRecord(
            artifact_id="a" * 64,
            code_sha256="b" * 64,
            project_id=1,
            compile_id="c",
            backtest_id="bt-x",
            engine_version="unknown",
            parameters={},
            statistics={},
            orders=(),
            logs=("hello",),
            created_at=datetime(2026, 8, 23, tzinfo=UTC),
            status="Completed.",
        )
        import stock_agent.execution.quantconnect as qc_module

        original_root = qc_module.__file__
        try:
            # Point the module at tmp_path/<repo>/runs/qc by faking depth.
            fake_repo = tmp_path / "src" / "stock_agent" / "execution"
            fake_repo.mkdir(parents=True)
            qc_module.__file__ = str(fake_repo / "quantconnect.py")
            _default_record_sink(record)
        finally:
            qc_module.__file__ = original_root

        written = tmp_path / "runs" / "qc" / "bt-x.json"
        assert written.exists()
        payload = json.loads(written.read_text())
        assert payload["backtest_id"] == "bt-x"
        assert payload["logs"] == ["hello"]
