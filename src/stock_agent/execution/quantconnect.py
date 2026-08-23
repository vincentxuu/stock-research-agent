"""QuantConnect Cloud API v2 adapter (M7.2 — first ExecutionPlatform).

Implements the :class:`ExecutionPlatform` Protocol against the
QuantConnect Cloud REST API (``https://www.quantconnect.com/api/v2/``),
covering **exactly two operations**: ``compile`` and ``backtest``.
Endpoint semantics follow ``docs/quantconnect-api-notes.md``, which was
verified against QuantConnect's official API Reference (2026-08).

**M7.2 limitations (verbatim from PLAN.md):**

- 明示 QuantConnect paper 預設無 slippage、market order 立即全成，
  不能用它證明真實 execution quality。
- 此路線先用 QuantConnect 已支援的商品學流程；目前無官方證據顯示可
  直接串台灣本地券商，不宣稱可拿 2330 直接 live。

In English: QC paper trading applies no slippage by default and fills
market orders immediately — paper results cannot prove real execution
quality; no Taiwan local broker connectivity exists via QuantConnect
(adapter is for learning/paper flow only, never claimed as 2330-live
capable).

Design invariants:

- Credentials are constructed by the caller and never logged, repr'd,
  or persisted; this module performs **no environment reads**.
- All I/O goes through an injected transport callable, so tests run
  fully offline; the default transport is stdlib-only ``urllib``.
- Every request carries a freshly computed timestamped auth hash (the
  timestamp acts as a nonce; stale timestamps are rejected server-side).
- Run records (:class:`QCBacktestRecord`) persist project/backtest ids,
  code hash, parameters, engine version, metrics, orders, and logs —
  never credential material.
"""

from __future__ import annotations

import base64
import json
import time as _time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field

from stock_agent.execution.contracts import (
    ExecutionContractError,
    InsufficientCapabilityError,
    JSONScalar,
    StrategyArtifact,
)
from stock_agent.execution.platform import BacktestResult, CompileResult, StatusResult

__all__ = [
    "QCBacktestRecord",
    "QCTransport",
    "QuantConnectAdapter",
    "QuantConnectCredentials",
    "default_transport",
]

_BASE_URL: Final[str] = "https://www.quantconnect.com/api/v2/"
_POLL_INTERVAL_S: Final[float] = 5.0
_COMPILE_MAX_POLLS: Final[int] = 60
_BACKTEST_MAX_POLLS: Final[int] = 720  # one hour at the 5 s interval
_ORDERS_PAGE_SIZE: Final[int] = 100
_PROJECT_PREFIX: Final[str] = "stock-agent"

_UNSUPPORTED_MSG: Final[str] = (
    "QuantConnectAdapter v1 supports only compile and backtest (M7.2 scope)"
)

# statistics key -> BacktestResult.metrics key (values parsed to float).
_METRIC_KEYS: Final[tuple[tuple[str, str], ...]] = (
    ("Sharpe Ratio", "sharpe"),
    ("Sortino Ratio", "sortino"),
    ("Compounding Annual Return", "annual_return"),
    ("Drawdown", "max_drawdown"),
    ("Net Profit", "net_profit"),
    ("Win Rate", "win_rate"),
    ("Loss Rate", "loss_rate"),
)


# ---------------------------------------------------------------------------
# Credentials
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QuantConnectCredentials:
    """QuantConnect user id + API token. Never log, repr, or persist."""

    user_id: str
    api_token: str

    def __repr__(self) -> str:
        return "QuantConnectCredentials(user_id=<redacted>, api_token=<redacted>)"

    def __str__(self) -> str:
        return self.__repr__()


# ---------------------------------------------------------------------------
# Transport seam
# ---------------------------------------------------------------------------

QCTransport = Callable[[str, Mapping[str, Any]], Mapping[str, Any]]
"""POST ``path`` (e.g. ``"/compile/read"``) with a JSON payload; return the JSON response."""


def default_transport(credentials: QuantConnectCredentials) -> QCTransport:
    """Stdlib-only transport: POSTs JSON with a fresh auth hash per call."""

    def _post(path: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        headers = {
            "Content-Type": "application/json",
            **QuantConnectAdapter._auth_header(credentials, int(_time.time())),
        }
        request = urllib.request.Request(
            _BASE_URL + path.lstrip("/"),
            data=json.dumps(dict(payload)).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            if exc.code == 401:
                raise ExecutionContractError(
                    "QuantConnect API rejected the request (HTTP 401): invalid API token,"
                    " stale timestamp nonce, or clock skew — re-authenticate / resync"
                    " the system clock and retry"
                ) from exc
            raise ExecutionContractError(
                f"QuantConnect API returned HTTP {exc.code} for {path}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ExecutionContractError(
                f"QuantConnect API unreachable for {path}: {exc.__class__.__name__}"
            ) from exc
        result: Mapping[str, Any] = json.loads(body)
        return result

    return _post


def _default_record_sink(record: QCBacktestRecord) -> None:
    """Write the record as JSON under ``<repo>/runs/qc/<backtest_id>.json``."""
    repo_root = Path(__file__).resolve().parents[3]
    out_dir = repo_root / "runs" / "qc"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{record.backtest_id}.json"
    out_path.write_text(json.dumps(record.model_dump(mode="json"), default=str), encoding="utf-8")


# ---------------------------------------------------------------------------
# Run record
# ---------------------------------------------------------------------------


class QCBacktestRecord(BaseModel):
    """Persisted provenance record for one QuantConnect cloud backtest.

    Frozen, JSON-friendly, and free of any credential material.
    """

    model_config = ConfigDict(frozen=True)

    artifact_id: str
    code_sha256: str
    project_id: int
    compile_id: str
    backtest_id: str
    engine_version: str = "unknown"
    parameters: Mapping[str, JSONScalar] = Field(default_factory=dict)
    statistics: Mapping[str, str] = Field(default_factory=dict)
    orders: tuple[Mapping[str, str], ...] = ()
    logs: tuple[str, ...] = ()
    created_at: datetime
    status: str


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


def _to_float(raw: Any) -> float | None:
    """Parse QC's stringified statistic (``"12.3%"``, ``"$1,234.56"``)."""
    if raw is None:
        return None
    text = str(raw).replace("%", "").replace("$", "").replace(",", "").strip()
    if text in {"", "NaN", "-"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _compact_order(order: Mapping[str, Any]) -> dict[str, str]:
    symbol = order.get("symbol") if isinstance(order.get("symbol"), Mapping) else {}
    return {
        "id": str(order.get("id", "")),
        "symbol": str(symbol.get("value", "")),
        "type": str(order.get("type", "")),
        "status": str(order.get("status", "")),
        "quantity": str(order.get("quantity", "")),
        "price": str(order.get("price", "")),
        "direction": str(order.get("direction", "")),
        "time": str(order.get("time", "") or ""),
    }


def _metrics_from_statistics(statistics: Mapping[str, Any]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for qc_key, metric_key in _METRIC_KEYS:
        value = _to_float(statistics.get(qc_key))
        if value is not None:
            metrics[metric_key] = value
    return metrics


class QuantConnectAdapter:
    """ExecutionPlatform adapter for QuantConnect Cloud (compile + backtest).

    Parameters
    ----------
    transport:
        The network seam; see :data:`QCTransport`.
    sleep:
        Polling pause injection (tests pass a recorder instead of real
        time).
    record_sink:
        Receives a :class:`QCBacktestRecord` after every finished
        backtest; defaults to writing JSON under ``<repo>/runs/qc/``.
    """

    @staticmethod
    def _auth_header(credentials: QuantConnectCredentials, timestamp: int | str) -> dict[str, str]:
        """Build the QC API auth headers for ``timestamp``.

        Implements docs/quantconnect-api-notes.md §1 exactly:
        ``sha256(token:timestamp)`` hex digest, then Basic auth over
        ``base64(user_id:hash)``, plus a plain ``Timestamp`` header.
        """
        ts = str(timestamp)
        hashed = sha256(f"{credentials.api_token}:{ts}".encode()).hexdigest()
        authentication = base64.b64encode(f"{credentials.user_id}:{hashed}".encode()).decode(
            "ascii"
        )
        return {"Authorization": f"Basic {authentication}", "Timestamp": ts}

    def __init__(
        self,
        transport: QCTransport,
        sleep: Callable[[float], None] = _time.sleep,
        record_sink: Callable[[QCBacktestRecord], None] | None = None,
    ) -> None:
        self._transport = transport
        self._sleep = sleep
        self._record_sink: Callable[[QCBacktestRecord], None] = (
            record_sink if record_sink is not None else _default_record_sink
        )
        self._project_id: int | None = None
        self._engine_version: str = "unknown"
        self._last_compile: tuple[str, CompileResult] | None = None

    # -- transport guard -----------------------------------------------------

    def _call(self, path: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        """Invoke the transport, normalizing failures to contract errors."""
        try:
            return self._transport(path, payload)
        except ExecutionContractError:
            raise
        except urllib.error.HTTPError as exc:
            if exc.code == 401:
                raise ExecutionContractError(
                    "QuantConnect API rejected the request (HTTP 401): invalid API token,"
                    " stale timestamp nonce, or clock skew — re-authenticate / resync"
                    " the system clock and retry"
                ) from exc
            raise ExecutionContractError(
                f"QuantConnect API returned HTTP {exc.code} for {path}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ExecutionContractError(
                f"QuantConnect API call failed for {path}: {exc.__class__.__name__}"
            ) from exc

    # -- project lifecycle ---------------------------------------------------

    def _ensure_project(self, artifact: StrategyArtifact) -> int:
        """Return the cached project id, creating a Python project if absent."""
        if self._project_id is not None:
            return self._project_id
        name = f"{_PROJECT_PREFIX}-{artifact.artifact_id[:16]}"
        response = self._call("/projects/create", {"name": name, "language": "Py"})
        projects = response.get("projects") or []
        if not projects:
            raise ExecutionContractError(
                f"QuantConnect project creation returned no project for {name}"
            )
        lean_version = projects[0].get("leanVersionId")
        self._engine_version = str(lean_version) if lean_version else "unknown"
        self._project_id = int(projects[0]["projectId"])
        return self._project_id

    def _push_code(self, project_id: int, artifact: StrategyArtifact) -> None:
        """Upload the artifact source as ``main.py`` (create, else update)."""
        file_payload = {
            "projectId": project_id,
            "name": "main.py",
            "content": artifact.code,
        }
        response = self._call("/files/create", file_payload)
        if not response.get("success", True):
            # Fresh projects ship with a default main.py; overwrite it.
            response = self._call("/files/update", file_payload)
        if not response.get("success", False):
            raise ExecutionContractError(
                f"QuantConnect file upload failed: {tuple(response.get('errors') or ())}"
            )

    # -- compile -------------------------------------------------------------

    def compile(self, artifact: StrategyArtifact) -> CompileResult:
        """Compile the artifact on the cloud (async job + polling).

        Requires capability: ``compile``.
        """
        project_id = self._ensure_project(artifact)
        self._push_code(project_id, artifact)
        created = self._call("/compile/create", {"projectId": project_id})
        compile_id = str(created.get("compileId", ""))
        # Per the docs, compile/create already carries a state snapshot;
        # only poll when the job is still queued.
        initial_state = str(created.get("state", ""))
        logs: tuple[str, ...] = ()
        if initial_state == "BuildSuccess":
            result = CompileResult(ok=True, compile_id=compile_id, errors=())
            self._last_compile = (artifact.artifact_id, result)
            return result
        if initial_state == "BuildError":
            result = CompileResult(ok=False, compile_id=compile_id, errors=logs)
            self._last_compile = (artifact.artifact_id, result)
            return result
        for _ in range(_COMPILE_MAX_POLLS):
            read = self._call("/compile/read", {"projectId": project_id, "compileId": compile_id})
            state = str(read.get("state", ""))
            logs = tuple(str(entry) for entry in (read.get("logs") or ()))
            if state == "BuildSuccess":
                result = CompileResult(ok=True, compile_id=compile_id, errors=())
                self._last_compile = (artifact.artifact_id, result)
                return result
            if state == "BuildError":
                result = CompileResult(ok=False, compile_id=compile_id, errors=logs)
                self._last_compile = (artifact.artifact_id, result)
                return result
            self._sleep(_POLL_INTERVAL_S)
        raise ExecutionContractError(
            f"QuantConnect compile {compile_id} did not reach a terminal state"
            f" within {_COMPILE_MAX_POLLS} polls"
        )

    def _ensure_compiled(self, artifact: StrategyArtifact) -> CompileResult:
        """Reuse this artifact's successful compile, recompiling otherwise."""
        if self._last_compile is not None and self._last_compile[0] == artifact.artifact_id:
            cached = self._last_compile[1]
            if cached.ok:
                return cached
        return self.compile(artifact)

    # -- backtest ------------------------------------------------------------

    def backtest(self, artifact: StrategyArtifact) -> BacktestResult:
        """Run a cloud backtest for the compiled artifact and read results.

        Requires capability: ``backtest``. Equity curves are NOT fetched
        in v1: ``/backtests/chart/read`` answers with an async
        ``{"status": "loading"}`` state that needs its own polling loop;
        see TODO below.
        """
        project_id = self._ensure_project(artifact)
        compiled = self._ensure_compiled(artifact)
        assert compiled.compile_id is not None  # ok=True implies an id
        created = self._call(
            "/backtests/create",
            {
                "projectId": project_id,
                "compileId": compiled.compile_id,
                "backtestName": f"{_PROJECT_PREFIX}-{artifact.artifact_id[:16]}",
                "parameters": dict(artifact.parameters),
            },
        )
        backtest = created.get("backtest") or {}
        backtest_id = str(backtest.get("backtestId", ""))
        if not backtest_id:
            raise ExecutionContractError(
                "QuantConnect backtests/create returned no backtestId:"
                f" {tuple(created.get('errors') or ())}"
            )

        final_read: Mapping[str, Any] = {}
        for _ in range(_BACKTEST_MAX_POLLS):
            read = self._call(
                "/backtests/read", {"projectId": project_id, "backtestId": backtest_id}
            )
            final_read = read
            summary = read.get("backtest") or {}
            if summary.get("completed"):
                break
            status_text = str(summary.get("status", ""))
            error_text = str(summary.get("error", "") or "")
            if "Runtime Error" in status_text or error_text:
                break
            self._sleep(_POLL_INTERVAL_S)
        else:
            raise ExecutionContractError(
                f"QuantConnect backtest {backtest_id} did not complete"
                f" within {_BACKTEST_MAX_POLLS} polls"
            )

        summary = final_read.get("backtest") or {}
        status = str(summary.get("status", ""))
        error_text = str(summary.get("error", "") or "")
        stacktrace = str(summary.get("stacktrace", "") or "")
        failed = bool(error_text or "Runtime Error" in status)
        errors: tuple[str, ...] = ()
        if failed:
            errors = tuple(part for part in (error_text, stacktrace) if part)

        statistics: Mapping[str, str] = {
            str(key): str(value) for key, value in (summary.get("statistics") or {}).items()
        }
        orders = self._fetch_orders(project_id, backtest_id)
        compact_orders = tuple(_compact_order(order) for order in orders)
        logs = (
            *tuple(str(entry) for entry in (final_read.get("logs") or ())),
            f"status={status}",
        )

        record = QCBacktestRecord(
            artifact_id=artifact.artifact_id,
            code_sha256=sha256(artifact.code.encode("utf-8")).hexdigest(),
            project_id=project_id,
            compile_id=str(compiled.compile_id),
            backtest_id=backtest_id,
            engine_version=self._engine_version,
            parameters=dict(artifact.parameters),
            statistics=dict(statistics),
            orders=compact_orders,
            logs=logs,
            created_at=datetime.now(UTC),
            status=status,
        )
        self._record_sink(record)

        return BacktestResult(
            ok=not failed,
            backtest_id=backtest_id,
            metrics=_metrics_from_statistics(statistics),
            orders=compact_orders,
            logs=logs,
            errors=errors,
        )

    def _fetch_orders(self, project_id: int, backtest_id: str) -> list[Mapping[str, Any]]:
        """Page through ``/backtests/orders/read`` (max 100 per page)."""
        orders: list[Mapping[str, Any]] = []
        start = 0
        while True:
            end = start + _ORDERS_PAGE_SIZE
            page = self._call(
                "/backtests/orders/read",
                {
                    "start": start,
                    "end": end,
                    "projectId": project_id,
                    "backtestId": backtest_id,
                },
            )
            batch = page.get("orders") or []
            orders.extend(batch)
            total = int(page.get("length") or 0)
            if not batch or len(orders) >= total:
                break
            start = len(orders)
        return orders

    # TODO(M7.3+): fetch the equity curve via /backtests/chart/read once a
    # polling loop for its async {"status": "loading"} responses exists.

    # -- gateway-only operations (unsupported in M7.2 scope) -----------------

    def deploy_paper(self, artifact: StrategyArtifact, decision: Any) -> str:
        raise InsufficientCapabilityError(_UNSUPPORTED_MSG)

    def status(self, decision: Any) -> StatusResult:
        raise InsufficientCapabilityError(_UNSUPPORTED_MSG)

    def events(self, decision: Any) -> Any:
        raise InsufficientCapabilityError(_UNSUPPORTED_MSG)

    def stop(self, decision: Any) -> None:
        raise InsufficientCapabilityError(_UNSUPPORTED_MSG)

    def cancel_orders(self, decision: Any) -> None:
        raise InsufficientCapabilityError(_UNSUPPORTED_MSG)

    def liquidate(self, decision: Any) -> None:
        raise InsufficientCapabilityError(_UNSUPPORTED_MSG)
