"""M7.2 paper-trading flow: short-lived grants, monitoring, envelope checks.

The backend issues a :class:`PaperGrant` ONLY after (a) the deterministic
evaluation passed and (b) a Quant reviewer approved the exact artifact
hash via an ``ApprovalDecision`` bound to that artifact + evaluation.
The grant is paper-only, capability-scoped, and short-lived; it can
never carry ``stop`` / ``cancel_orders`` / ``liquidate``.

**M7.2 limitation (verbatim from PLAN.md line 250):**

    明示 QuantConnect paper 預設無 slippage、market order 立即全成，
    不能用它證明真實 execution quality。

In English: QuantConnect paper trading applies no slippage by default
and fills market orders immediately, so the envelope comparison below
can only detect structural divergence between paper and backtest — it
CANNOT prove real execution quality. This path uses QuantConnect's
commodity-market flow only; there is no official evidence of direct
Taiwan local-broker connectivity, so this module NEVER claims 2330-live
capability (PLAN.md M7.2 line 251).

QuantConnect has no heartbeat endpoint: liveness is inferred from
``/live/list`` launched/stopped timestamps versus an injected clock
(see ``HEARTBEAT_STALE_THRESHOLD``).
All I/O goes through the same injected ``QCTransport`` seam as
``quantconnect.py``, so tests run fully offline. No module here reads
environment variables or holds credential material; ids, aliases, and
parsed statistics are the only data ever stored or repr'd.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from stock_agent.execution.contracts import (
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
from stock_agent.execution.platform import BacktestResult
from stock_agent.execution.quantconnect import QCBacktestRecord, QCTransport

__all__ = [
    "DEFAULT_GRANT_LIFETIME",
    "ENVELOPE_DRAWDOWN_ABS_TOLERANCE_PP",
    "ENVELOPE_FEE_REL_TOLERANCE",
    "ENVELOPE_RETURN_REL_TOLERANCE",
    "ENVELOPE_TRADE_COUNT_REL_TOLERANCE",
    "HEARTBEAT_STALE_THRESHOLD",
    "MAX_GRANT_LIFETIME",
    "PAPER_GRANT_CAPABILITIES",
    "EnvelopeReport",
    "MetricComparison",
    "PaperGrant",
    "PaperMonitor",
    "PaperOrder",
    "PaperSnapshot",
    "QCGrantTransport",
    "compare_envelope",
    "deploy_paper",
    "issue_paper_grant",
]

# Reuse the transport seam verbatim: any callable POSTing a JSON payload
# and returning the JSON response satisfies it.
QCGrantTransport = QCTransport


# ---------------------------------------------------------------------------
# Grant policy constants
# ---------------------------------------------------------------------------

#: The ONLY capability set a paper grant may carry. Live-mutating
#: capabilities (stop/cancel_orders/liquidate) are never grantable on
#: this path; the validator rejects them at construction.
PAPER_GRANT_CAPABILITIES: Final[frozenset[Capability]] = frozenset(
    {"deploy_paper", "status", "events", "read"}
)

#: Default validity window for a fresh grant.
DEFAULT_GRANT_LIFETIME: Final[timedelta] = timedelta(hours=1)

#: Hard upper bound; a longer requested lifetime is rejected.
MAX_GRANT_LIFETIME: Final[timedelta] = timedelta(hours=24)

#: Liveness threshold replacing the (nonexistent) QC heartbeat endpoint.
HEARTBEAT_STALE_THRESHOLD: Final[timedelta] = timedelta(minutes=15)


def _utc_now() -> datetime:
    """Default wall clock; tests inject a fixed clock instead."""
    return datetime.now(UTC)


def _epoch_to_utc(seconds: Any) -> datetime | None:
    """Parse a QC unix-seconds timestamp (int or numeric string)."""
    try:
        return datetime.fromtimestamp(int(float(str(seconds))), tz=UTC)
    except (TypeError, ValueError, OSError, OverflowError):
        return None


# ---------------------------------------------------------------------------
# PaperGrant
# ---------------------------------------------------------------------------


class PaperGrant(BaseModel):
    """Short-lived, paper-only authorization to deploy one artifact.

    Issued by the backend after evaluation + approval; carried by the
    caller into :func:`deploy_paper` and :class:`PaperMonitor`. Frozen
    and free of credential material — only ids and the account alias.

    Validators enforce:

    - capabilities are EXACTLY ``PAPER_GRANT_CAPABILITIES``;
    - ``expires_at`` is strictly future at construction;
    - lifetime (``expires_at - issued_at``) is at most
      ``MAX_GRANT_LIFETIME`` (24 h).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    grant_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    artifact_id: str = Field(min_length=1)
    decision_id: str = Field(min_length=1)
    evaluation_id: str = Field(min_length=1)
    platform: Literal["quantconnect"]
    capabilities: frozenset[Capability]
    node_id: str = Field(min_length=1)
    account_alias: str = Field(min_length=1)
    issued_at: datetime
    expires_at: datetime

    @model_validator(mode="after")
    def _enforce_invariants(self) -> PaperGrant:
        if self.capabilities != PAPER_GRANT_CAPABILITIES:
            raise ValueError(
                "paper grant capabilities must be exactly "
                f"{sorted(PAPER_GRANT_CAPABILITIES)}; got {sorted(self.capabilities)}. "
                "stop/cancel_orders/liquidate are never grantable on the paper path"
            )
        now = _utc_now()
        if self.expires_at <= now:
            raise ValueError("expires_at must be strictly in the future")
        if self.expires_at - self.issued_at > MAX_GRANT_LIFETIME:
            raise ValueError(f"grant lifetime exceeds the {MAX_GRANT_LIFETIME} maximum")
        if self.expires_at <= self.issued_at:
            raise ValueError("expires_at must be strictly after issued_at")
        return self


def issue_paper_grant(
    artifact: StrategyArtifact,
    evaluation: EvaluationReport,
    decision: ApprovalDecision,
    *,
    node_id: str,
    account_alias: str,
    clock: Callable[[], datetime] | None = None,
) -> PaperGrant:
    """Issue a paper-only grant — fail-closed on every contract violation.

    Check order (each raises its specific error):

    1. evaluation passed AND evaluates exactly this artifact
       → else :class:`HardGateFailedError`;
    2. decision binds exactly this artifact + evaluation
       → else :class:`HashMismatchError`;
    3. decision not expired on the injected clock
       → else :class:`ExpiredApprovalError`;
    4. decision environment is ``"paper"``
       → else :class:`PromotionForbiddenError`.

    The grant expires at the earlier of ``issued + DEFAULT_GRANT_LIFETIME``
    and the decision's own expiry, so no grant outlives its approval.
    """
    now = clock() if clock is not None else _utc_now()

    if not evaluation.passed or evaluation.artifact_id != artifact.artifact_id:
        raise HardGateFailedError(evaluation.hard_failures())
    if (
        decision.artifact_id != artifact.artifact_id
        or decision.evaluation_id != evaluation.evaluation_id
    ):
        raise HashMismatchError("decision does not bind exactly this artifact + evaluation")
    if decision.expires_at <= now:
        raise ExpiredApprovalError(
            f"approval {decision.decision_id} expired at {decision.expires_at.isoformat()}"
        )
    if decision.environment != "paper":
        raise PromotionForbiddenError("only 'paper' decisions may receive a paper grant")

    issued_at = now
    expires_at = min(issued_at + DEFAULT_GRANT_LIFETIME, decision.expires_at)
    return PaperGrant(
        artifact_id=artifact.artifact_id,
        decision_id=decision.decision_id,
        evaluation_id=evaluation.evaluation_id,
        platform="quantconnect",
        capabilities=frozenset(PAPER_GRANT_CAPABILITIES),
        node_id=node_id,
        account_alias=account_alias,
        issued_at=issued_at,
        expires_at=expires_at,
    )


# ---------------------------------------------------------------------------
# Deployment (/live/create)
# ---------------------------------------------------------------------------

_PAPER_BROKERAGE: Final[Mapping[str, Any]] = {
    "id": "QuantConnectBrokerage",
    "holdings": [],
    "cash": [{"amount": 100000, "currency": "USD"}],
}


def _require_live(grant: PaperGrant, *, capability: Capability) -> None:
    """Re-check expiry + capability immediately before any API call."""
    if grant.expires_at <= _utc_now():
        raise ExpiredApprovalError(
            f"grant {grant.grant_id} expired at {grant.expires_at.isoformat()}"
        )
    if capability not in grant.capabilities:
        raise InsufficientCapabilityError(
            f"grant {grant.grant_id} lacks the '{capability}' capability"
        )


def _post(
    op: str, transport: QCGrantTransport, path: str, payload: Mapping[str, Any]
) -> Mapping[str, Any]:
    """Run one transport call, mapping any failure to a contract error.

    Exception text is deliberately NOT embedded (transport errors may
    carry arbitrary content); only the operation name and exception type
    reach the raised message.
    """
    try:
        response = transport(path, dict(payload))
    except Exception as exc:
        raise ExecutionContractError(
            f"{op} transport failure ({type(exc).__name__}); remote state unknown"
        ) from exc
    if not isinstance(response, Mapping):
        raise ExecutionContractError(f"{op}: non-mapping response from {path}")
    if response.get("success") is not True:
        raise ExecutionContractError(f"{op}: {path} reported failure")
    return response


def deploy_paper(
    grant: PaperGrant,
    transport: QCGrantTransport,
    *,
    project_id: int,
    compile_id: str,
) -> str:
    """Deploy the approved algorithm to QC paper trading via ``/live/create``.

    Payload follows ``docs/quantconnect-api-notes.md`` §5: ``versionId``
    "-1" (master), the QuantConnect paper brokerage config, and the live
    ``nodeId`` from the grant. Returns the deployment id ("L-…").

    Expiry and the ``deploy_paper`` capability are re-checked before the
    call; any transport or response failure raises
    :class:`ExecutionContractError`.
    """
    _require_live(grant, capability="deploy_paper")
    response = _post(
        "deploy_paper",
        transport,
        "/live/create",
        {
            "versionId": "-1",
            "projectId": project_id,
            "compileId": compile_id,
            "nodeId": grant.node_id,
            "brokerage": dict(_PAPER_BROKERAGE),
            "dataProviders": {},
        },
    )
    for key in ("deployId", "algorithmId"):
        value = response.get(key)
        if isinstance(value, str) and value:
            return value
    raise ExecutionContractError("deploy_paper: /live/create returned no deployment id")


# ---------------------------------------------------------------------------
# Monitoring (/live/read, /live/logs/read, /live/list)
# ---------------------------------------------------------------------------


def _parse_number(raw: Any) -> float | None:
    """Parse QC stringified numbers: ``"$101,234.5"``, ``"12.3%"``, 123."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    if not isinstance(raw, str):
        return None
    text = raw.strip().replace("$", "").replace(",", "").replace("%", "")
    if not text or text in {"-", "--"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


class PaperOrder(BaseModel):
    """One compacted paper order with its fills summary and fees."""

    model_config = ConfigDict(frozen=True)

    order_id: str
    symbol: str
    status: str
    quantity: float | None = None
    price: float | None = None
    filled_quantity: float | None = None
    fee: float = 0.0


class PaperSnapshot(BaseModel):
    """Point-in-time collection of one paper deployment's state."""

    model_config = ConfigDict(frozen=True)

    snapshot_at: datetime
    deployment_id: str
    equity: float | None = None
    net_profit: float | None = None
    max_drawdown: float | None = None
    orders: tuple[PaperOrder, ...] = ()
    runtime_errors: tuple[str, ...] = ()
    logs_tail: tuple[str, ...] = ()
    #: True when the deployment looks dead per /live/list staleness —
    #: the documented heartbeat substitute (QC has no heartbeat endpoint).
    heartbeat_stale: bool = False


def _compact_paper_order(order: Mapping[str, Any]) -> PaperOrder:
    symbol = order.get("symbol") if isinstance(order.get("symbol"), Mapping) else {}
    fee = 0.0
    events = order.get("events")
    if isinstance(events, (list, tuple)):
        for event in events:
            if isinstance(event, Mapping):
                fee += _parse_number(event.get("orderFeeAmount")) or 0.0
    fee += _parse_number(order.get("orderFeeAmount")) or 0.0
    return PaperOrder(
        order_id=str(order.get("id", "")),
        symbol=str(symbol.get("value", "") if isinstance(symbol, Mapping) else ""),
        status=str(order.get("status", "")),
        quantity=_parse_number(order.get("quantity")),
        price=_parse_number(order.get("price")),
        filled_quantity=_parse_number(order.get("fillQuantity")),
        fee=fee,
    )


def _live_root(response: Mapping[str, Any]) -> Mapping[str, Any]:
    """Dig the live result body out of a /live/read response."""
    nested = response.get("live")
    return nested if isinstance(nested, Mapping) else response


def _runtime_stats(root: Mapping[str, Any]) -> Mapping[str, Any]:
    for key in ("runtimeStatistics", "runtimeStats", "statistics"):
        stats = root.get(key)
        if isinstance(stats, Mapping):
            return stats
    return {}


class PaperMonitor:
    """Collects paper orders/fills/fees/runtime-errors/liveness.

    Liveness (heartbeat substitute): QC exposes no heartbeat endpoint,
    so each poll consults ``/live/list``. A deployment is
    ``heartbeat_stale`` when it has no list entry, has a truthy
    ``stopped`` timestamp, or its last activity (max of launched/stopped)
    is older than ``stale_threshold`` (default 15 minutes) on the
    injected clock.
    """

    def __init__(
        self,
        *,
        project_id: int,
        clock: Callable[[], datetime] | None = None,
        stale_threshold: timedelta = HEARTBEAT_STALE_THRESHOLD,
    ) -> None:
        self._project_id = project_id
        self._clock = clock or _utc_now
        self._stale_threshold = stale_threshold
        self._history: list[PaperSnapshot] = []

    @property
    def history(self) -> tuple[PaperSnapshot, ...]:
        """Append-only record of every poll, oldest first."""
        return tuple(self._history)

    def poll(self, deployment_id: str, transport: QCGrantTransport) -> PaperSnapshot:
        read_response = _post(
            "poll/read",
            transport,
            "/live/read",
            {"projectId": self._project_id, "algorithmId": deployment_id},
        )
        logs_response = _post(
            "poll/logs",
            transport,
            "/live/logs/read",
            {
                "format": "json",
                "projectId": self._project_id,
                "algorithmId": deployment_id,
                "startLine": 0,
                "endLine": 100,
            },
        )
        list_response = _post("poll/list", transport, "/live/list", {})

        root = _live_root(read_response)
        stats = _runtime_stats(root)
        raw_errors: list[str] = []
        error_message = root.get("errorMessage") or read_response.get("errorMessage")
        if isinstance(error_message, str) and error_message:
            raw_errors.append(error_message)
        for source in (root.get("errors"), response_errors(read_response)):
            if isinstance(source, (list, tuple)):
                raw_errors.extend(str(item) for item in item_texts(source))
        logs_raw = logs_response.get("logs")
        logs_tail = (
            tuple(str(line) for line in logs_raw if isinstance(line, str))
            if isinstance(logs_raw, (list, tuple))
            else ()
        )

        snapshot = PaperSnapshot(
            snapshot_at=self._clock(),
            deployment_id=deployment_id,
            equity=_parse_number(stats.get("Equity")),
            net_profit=_parse_number(stats.get("Net Profit")),
            max_drawdown=_parse_number(stats.get("Drawdown")),
            orders=tuple(
                _compact_paper_order(order)
                for order in (root.get("orders") or [])
                if isinstance(order, Mapping)
            ),
            runtime_errors=tuple(dict.fromkeys(raw_errors)),
            logs_tail=logs_tail,
            heartbeat_stale=self._is_stale(deployment_id, list_response),
        )
        self._history.append(snapshot)
        return snapshot

    def _is_stale(self, deployment_id: str, list_response: Mapping[str, Any]) -> bool:
        entries = list_response.get("live")
        if not isinstance(entries, (list, tuple)):
            return True
        entry = next(
            (
                e
                for e in entries
                if isinstance(e, Mapping) and str(e.get("deployId", "")) == deployment_id
            ),
            None,
        )
        if entry is None:
            return True
        stopped = _epoch_to_utc(entry.get("stopped"))
        if entry.get("stopped") and stopped is not None:
            return True  # deployment has ended — no heartbeat anymore
        last_activity = max(
            (ts for ts in (_epoch_to_utc(entry.get("launched")), stopped) if ts),
            default=None,
        )
        if last_activity is None:
            return True
        return self._clock() - last_activity > self._stale_threshold


def item_texts(source: list[Any] | tuple[Any, ...]) -> list[str]:
    """Flatten QC error lists whose items may be strings or mappings."""
    texts: list[str] = []
    for item in source:
        if isinstance(item, str):
            texts.append(item)
        elif isinstance(item, Mapping):
            message = item.get("message") or item.get("error") or ""
            if message:
                texts.append(str(message))
    return texts


def response_errors(response: Mapping[str, Any]) -> list[Any] | tuple[Any, ...]:
    errors = response.get("errors")
    return errors if isinstance(errors, (list, tuple)) else []


# ---------------------------------------------------------------------------
# Envelope comparison (paper vs backtest, same period)
# ---------------------------------------------------------------------------

#: Relative tolerance on the return metric (fraction of backtest value).
ENVELOPE_RETURN_REL_TOLERANCE: Final[float] = 0.50
#: Absolute tolerance on drawdown, in percentage points.
ENVELOPE_DRAWDOWN_ABS_TOLERANCE_PP: Final[float] = 20.0
#: Relative tolerance on trade count.
ENVELOPE_TRADE_COUNT_REL_TOLERANCE: Final[float] = 0.50
#: Relative tolerance on total fees.
ENVELOPE_FEE_REL_TOLERANCE: Final[float] = 1.00

_DEFAULT_TOLERANCES: Final[Mapping[str, float]] = {
    "return": ENVELOPE_RETURN_REL_TOLERANCE,
    "max_drawdown": ENVELOPE_DRAWDOWN_ABS_TOLERANCE_PP,
    "trade_count": ENVELOPE_TRADE_COUNT_REL_TOLERANCE,
    "fee_total": ENVELOPE_FEE_REL_TOLERANCE,
}

_METRIC_ORDER: Final[tuple[str, ...]] = (
    "return",
    "max_drawdown",
    "trade_count",
    "fee_total",
)


class MetricComparison(BaseModel):
    """Per-metric envelope result. ``delta = paper_value - backtest_value``."""

    model_config = ConfigDict(frozen=True)

    metric: str
    paper_value: float
    backtest_value: float
    delta: float
    within_envelope: bool


class EnvelopeReport(BaseModel):
    """Same-period paper-vs-backtest envelope verdict.

    Structural divergence detector ONLY: QC paper applies no slippage
    and fills market orders immediately, so a "within" verdict does NOT
    certify execution quality.
    """

    model_config = ConfigDict(frozen=True)

    comparisons: Mapping[str, MetricComparison]
    verdict: Literal["within", "out_of_envelope", "insufficient_data"]


def _paper_values(snapshot: PaperSnapshot) -> dict[str, float]:
    values: dict[str, float] = {}
    # Return (%): derive from equity/net profit when both present
    # (starting equity = equity - net profit); percent convention matches
    # QC's "Net Profit" statistic.
    if snapshot.equity is not None and snapshot.net_profit is not None:
        starting_equity = snapshot.equity - snapshot.net_profit
        if abs(starting_equity) > 0:
            values["return"] = snapshot.net_profit / starting_equity * 100.0
    if snapshot.max_drawdown is not None:
        values["max_drawdown"] = snapshot.max_drawdown
    if snapshot.orders:
        # A paper run that has not traded yet contributes no comparable
        # data: counting zero trades against a mature backtest would
        # flag structural divergence spuriously.
        values["trade_count"] = float(len(snapshot.orders))
        values["fee_total"] = sum(order.fee for order in snapshot.orders)
    return values


def _backtest_values(
    backtest: BacktestResult | QCBacktestRecord,
) -> dict[str, float]:
    values: dict[str, float] = {}
    if isinstance(backtest, BacktestResult):
        net_profit = backtest.metrics.get("net_profit")
        if net_profit is not None:
            values["return"] = float(net_profit)
        drawdown = backtest.metrics.get("max_drawdown")
        if drawdown is not None:
            values["max_drawdown"] = float(drawdown)
        values["trade_count"] = float(len(backtest.orders))
        fees = sum(
            _parse_number(order.get("fee")) or 0.0
            for order in backtest.orders
            if isinstance(order, Mapping)
        )
        if fees:
            values["fee_total"] = fees
    else:
        net_profit = _parse_number(backtest.statistics.get("Net Profit"))
        if net_profit is not None:
            values["return"] = net_profit
        drawdown = _parse_number(backtest.statistics.get("Drawdown"))
        if drawdown is not None:
            values["max_drawdown"] = drawdown
        values["trade_count"] = float(len(backtest.orders))
        total_fees = _parse_number(backtest.statistics.get("Total Fees"))
        if total_fees is not None:
            values["fee_total"] = total_fees
    return values


def compare_envelope(
    paper: PaperSnapshot,
    backtest: BacktestResult | QCBacktestRecord,
    *,
    tolerance: Mapping[str, float] | None = None,
) -> EnvelopeReport:
    """Compare one paper snapshot against the backtest over the same period.

    Per-metric rule: ``|delta| <= tolerance * |backtest_value|`` for the
    relative metrics (return, trade_count, fee_total), and
    ``|delta| <= tolerance`` in percentage points for ``max_drawdown``.
    A zero backtest value requires an exact match. Metrics missing on
    either side are skipped; with no comparable metric at all the
    verdict is ``insufficient_data``.

    Default tolerances: return ±50% relative, drawdown ±20pp absolute,
    trade count ±50% relative, fees ±100% relative. Because QC paper
    applies NO slippage and fills market orders immediately, these
    checks detect structural divergence only — they cannot prove real
    execution quality.
    """
    tolerances = dict(_DEFAULT_TOLERANCES)
    if tolerance:
        tolerances.update(tolerance)

    paper_vals = _paper_values(paper)
    backtest_vals = _backtest_values(backtest)

    comparisons: dict[str, MetricComparison] = {}
    for name in _METRIC_ORDER:
        paper_value = paper_vals.get(name)
        backtest_value = backtest_vals.get(name)
        if paper_value is None or backtest_value is None:
            continue
        delta = paper_value - backtest_value
        limit = tolerances[name]
        denom = abs(backtest_value)
        if name == "max_drawdown":
            within = abs(delta) <= limit
        elif denom > 0:
            within = abs(delta) <= limit * denom
        else:
            within = delta == 0
        comparisons[name] = MetricComparison(
            metric=name,
            paper_value=paper_value,
            backtest_value=backtest_value,
            delta=delta,
            within_envelope=within,
        )

    if not comparisons:
        verdict: Literal["within", "out_of_envelope", "insufficient_data"] = "insufficient_data"
    elif any(not c.within_envelope for c in comparisons.values()):
        verdict = "out_of_envelope"
    else:
        verdict = "within"
    return EnvelopeReport(comparisons=comparisons, verdict=verdict)
