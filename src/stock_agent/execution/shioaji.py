"""Shioaji simulation adapter (M7.3 — second ExecutionPlatform).

Implements the :class:`ExecutionPlatform` Protocol against a Shioaji
*simulation* session, behind an injected SDK seam. The real ``shioaji``
package is deliberately NOT imported here and NOT a dependency of this
repo: any object satisfying the :class:`ShioajiSDK` structural Protocol
works, so unit tests run fully offline against
:class:`ScriptedShioajiSDK`, and an integration run can later inject
the real SDK object without touching this module.

**M7.3 invariants (from PLAN.md M7.3):**

- 維持獨立 paper ledger，與 Shioaji simulation 回報 reconciliation；
  simulation 首先是 integration test，不宣稱其成交模型等同真實市場。
- production 與 simulation 使用不同 service identity／secret／policy。
- CA、API secret、帳號與完整錯誤內容不進 prompt、artifact 或 Langfuse。

In English: this simulation is first and foremost an integration test —
its fill model MUST NOT be presented as equivalent to the real market;
production and simulation use distinct service identities / secrets /
policies; CA certificates, API secrets, account numbers, and full SDK
error contents never enter prompts, artifacts, or Langfuse.

Design invariants:

- 行情走 subscription、委託狀態走 callback：the SDK seam exposes ONLY
  callback registration (``on_order`` / ``on_deal``) for order/deal
  flow. There is deliberately **NO polling method for market data** on
  this adapter — snapshots/ticks must never be dressed up as a
  real-time stream. ``ShioajiSDK.update_status`` exists solely as the
  reconciliation sweep that diffs the independent paper ledger against
  the broker's own view; it is never used to impersonate live quotes.
- ``stop`` / ``cancel_orders`` / ``liquidate`` are three DIFFERENT
  operations (M7.4 discipline): ``stop`` halts new signals only,
  ``cancel_orders`` cancels open orders only, ``liquidate`` cancels
  open orders AND flattens every position.
- Credentials (:class:`ShioajiCredentials`) are constructed by the
  caller, stored privately, and never appear in any repr, log, record,
  or exception. SDK failures are reduced to the exception class name
  plus first line before storage or re-raise (full error contents can
  embed account numbers).
- Paper-approval checks are duplicated locally as tiny helpers instead
  of importing ``gateway.py`` internals: importing the Gateway would
  couple this adapter to the very chokepoint it is meant to sit behind.
  The three mirrored checks (paper-only, unexpired, bound artifact) are
  intentionally trivial.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any, Final, Literal, Protocol, runtime_checkable

from stock_agent.execution.contracts import (
    ApprovalDecision,
    ExecutionContractError,
    ExpiredApprovalError,
    HashMismatchError,
    InsufficientCapabilityError,
    PromotionForbiddenError,
    StrategyArtifact,
)
from stock_agent.execution.platform import (
    CompileResult,
    StatusResult,
)

__all__ = [
    "CancelResult",
    "DealEvent",
    "LoginResult",
    "OrderResult",
    "OrderState",
    "OrderStatus",
    "PaperLedger",
    "Position",
    "ReconciliationReport",
    "ScriptedShioajiSDK",
    "ShioajiCredentials",
    "ShioajiSDK",
    "ShioajiSimulationAdapter",
    "SimulationPnl",
    "jsonl_sink",
]

_DEPLOYMENT_PREFIX: Final[str] = "saj-sim"

_UNSUPPORTED_MSG: Final[str] = (
    "ShioajiSimulationAdapter v1 supports no backtest operation "
    "(M7.3 scope: simulation execution only)"
)


# ---------------------------------------------------------------------------
# SDK value types (minimal structural mirror of the shioaji surface we use)
# ---------------------------------------------------------------------------

OrderStatus = Literal["pending", "submitted", "filled", "cancelled", "failed"]


@dataclass(frozen=True)
class LoginResult:
    """Outcome of a simulation login; accounts are opaque aliases."""

    accounts: tuple[str, ...] = ()


@dataclass(frozen=True)
class OrderResult:
    """Broker acknowledgement for a placed order (id / seq)."""

    order_id: str
    seq: str = ""


@dataclass(frozen=True)
class CancelResult:
    """Broker acknowledgement for a cancel request."""

    order_id: str
    ok: bool = True


@dataclass(frozen=True)
class OrderState:
    """One order-status transition pushed through ``on_order``."""

    order_id: str
    status: OrderStatus
    filled_qty: int = 0
    price: float | None = None


@dataclass(frozen=True)
class DealEvent:
    """One execution report (partial or full fill)."""

    order_id: str
    qty: int
    price: float
    ts: datetime


@dataclass(frozen=True)
class Position:
    """Current holding for one contract code."""

    code: str
    qty: int
    avg_price: float


ScriptEvent = OrderState | DealEvent


# ---------------------------------------------------------------------------
# Credentials — redacted by construction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShioajiCredentials:
    """Simulation credentials. Constructed by the caller only.

    Never log, repr, persist, or embed these values anywhere: they are
    the simulation service identity, which MUST stay distinct from the
    production identity per M7.3.
    """

    api_key: str
    secret_key: str
    person_id: str

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return "ShioajiCredentials(<redacted>)"

    def __str__(self) -> str:
        return self.__repr__()


# ---------------------------------------------------------------------------
# SDK seam
# ---------------------------------------------------------------------------


@runtime_checkable
class ShioajiSDK(Protocol):
    """Structural seam mirroring the shioaji API surface we rely on.

    The real ``shioaji.Api`` satisfies this shape (method names line up
    conceptually: ``login`` / ``place_order`` / ``cancel_order`` /
    ``update_status`` / ``set_on_order``-style callbacks /
    ``list_positions`` / ``logout``); this Protocol lets the adapter run
    without the package installed. Quote/fill flow arrives ONLY through
    registered callbacks — see the module docstring for why there is no
    market-data polling member here.
    """

    def login(self, api_key: str, secret_key: str) -> LoginResult: ...

    def place_order(self, contract: Mapping[str, Any], order: Mapping[str, Any]) -> OrderResult: ...

    def cancel_order(self, order_id: str) -> CancelResult: ...

    def update_status(self) -> tuple[OrderState, ...]:
        """Reconciliation sweep ONLY — not a quote/status polling loop."""
        ...

    def on_order(self, handler: Callable[[OrderState], None]) -> None: ...

    def on_deal(self, handler: Callable[[DealEvent], None]) -> None: ...

    def positions(self) -> tuple[Position, ...]: ...

    def logout(self) -> None: ...


def _redact_error(exc: BaseException) -> str:
    """Reduce an SDK failure to class name + first line.

    Full error CONTENTS are secret-adjacent (they can embed account
    numbers, CA paths, tokens); only the exception class name and the
    first line, truncated, ever leave this boundary.
    """
    text = str(exc).strip()
    first_line = text.splitlines()[0] if text else ""
    return f"{type(exc).__name__}: {first_line}"[:200]


# ---------------------------------------------------------------------------
# ScriptedShioajiSDK — deterministic fake + integration-test harness
# ---------------------------------------------------------------------------


class ScriptedShioajiSDK:
    """Deterministic :class:`ShioajiSDK` driven by a script of events.

    - Records every call in :attr:`calls` (credential-free tuples).
    - Replays scripted :class:`OrderState` / :class:`DealEvent` values
      through the registered callbacks, in script order, via
      :meth:`pump` — tests control exactly when events fire.
    - Orders placed through :meth:`place_order` get deterministic ids
      (``SIMO-0001``, ...) and start as ``submitted``.
    - ``fail_place_with`` makes the next :meth:`place_order` raise the
      given exception instance (use a multi-line message to exercise
      the adapter's error truncation).

    The same class doubles as the integration-test harness: swap this
    for the real SDK object behind the same Protocol.
    """

    def __init__(
        self,
        *,
        script: Sequence[ScriptEvent] = (),
        positions: Sequence[Position] = (),
        initial_open: Sequence[OrderState] = (),
        fail_place_with: BaseException | None = None,
    ) -> None:
        self.calls: list[tuple[str, ...]] = []
        self._script: list[ScriptEvent] = list(script)
        self._cursor = 0
        self._static_positions: tuple[Position, ...] = tuple(positions)
        self._orders: dict[str, OrderState] = {state.order_id: state for state in initial_open}
        self._order_handlers: list[Callable[[OrderState], None]] = []
        self._deal_handlers: list[Callable[[DealEvent], None]] = []
        self._fail_place_with = fail_place_with
        self._seq = 0
        self.logged_in = False
        self.logged_out = False

    # -- ShioajiSDK surface --------------------------------------------------

    def login(self, api_key: str, secret_key: str) -> LoginResult:
        # Redacted on purpose: the recorded call carries NO credential
        # material, ever.
        self.calls.append(("login",))
        if not api_key or not secret_key:
            raise ValueError("login rejected: missing credential material")
        self.logged_in = True
        self.logged_out = False
        return LoginResult(accounts=("SIM-ACCT",))

    def logout(self) -> None:
        self.calls.append(("logout",))
        self.logged_in = False
        self.logged_out = True

    def place_order(self, contract: Mapping[str, Any], order: Mapping[str, Any]) -> OrderResult:
        self.calls.append(
            (
                "place_order",
                str(contract.get("code")),
                str(order.get("action")),
                str(order.get("quantity")),
            )
        )
        if self._fail_place_with is not None:
            raise self._fail_place_with
        self._seq += 1
        order_id = f"SIMO-{self._seq:04d}"
        self._orders[order_id] = OrderState(
            order_id=order_id,
            status="submitted",
            filled_qty=0,
            price=order.get("price") if isinstance(order.get("price"), (int, float)) else None,
        )
        return OrderResult(order_id=order_id, seq=str(self._seq))

    def cancel_order(self, order_id: str) -> CancelResult:
        self.calls.append(("cancel_order", order_id))
        state = self._orders.get(order_id)
        if state is None:
            return CancelResult(order_id=order_id, ok=False)
        if state.status not in ("filled", "cancelled", "failed"):
            self._orders[order_id] = replace(state, status="cancelled")
        return CancelResult(order_id=order_id, ok=True)

    def update_status(self) -> tuple[OrderState, ...]:
        self.calls.append(("update_status",))
        return tuple(self._orders.values())

    def on_order(self, handler: Callable[[OrderState], None]) -> None:
        self._order_handlers.append(handler)

    def on_deal(self, handler: Callable[[DealEvent], None]) -> None:
        self._deal_handlers.append(handler)

    def positions(self) -> tuple[Position, ...]:
        self.calls.append(("positions",))
        return self._static_positions

    # -- test-harness controls -------------------------------------------------

    @property
    def placed_count(self) -> int:
        return self._seq

    def set_fail_place_with(self, exc: BaseException | None) -> None:
        self._fail_place_with = exc

    def pump(self, count: int | None = None) -> tuple[ScriptEvent, ...]:
        """Deliver the next ``count`` scripted events through callbacks.

        OrderState events overwrite the tracked state for their id;
        DealEvents accumulate ``filled_qty`` onto the tracked order
        (status transitions stay under script control).
        """
        if count is None:
            window = self._script[self._cursor :]
        else:
            window = self._script[self._cursor : self._cursor + count]
        self._cursor += len(window)
        for event in window:
            if isinstance(event, OrderState):
                self._orders[event.order_id] = event
                for handler in tuple(self._order_handlers):
                    handler(event)
            elif isinstance(event, DealEvent):
                current = self._orders.get(event.order_id)
                if current is not None:
                    self._orders[event.order_id] = replace(
                        current, filled_qty=current.filled_qty + event.qty
                    )
                for handler in tuple(self._deal_handlers):
                    handler(event)
        return tuple(window)


# ---------------------------------------------------------------------------
# PaperLedger — independent append-only ledger + reconciliation
# ---------------------------------------------------------------------------


def jsonl_sink(path: str) -> Callable[[Mapping[str, Any]], None]:
    """Return a ledger sink appending one JSON object per line to ``path``.

    Entries contain order ids, symbols, quantities, prices, and
    timestamps only — never credential material or raw SDK errors.
    """

    def _sink(entry: Mapping[str, Any]) -> None:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(entry), default=str, sort_keys=True) + "\n")

    return _sink


@dataclass(frozen=True)
class ReconciliationReport:
    """Diff between the paper ledger and the broker's own view."""

    matched: int = 0
    intended_not_filled: tuple[str, ...] = ()
    unexpected_fills: tuple[str, ...] = ()
    partial_fills: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not (self.intended_not_filled or self.unexpected_fills or self.partial_fills)


class PaperLedger:
    """Independent append-only ledger of intended orders vs DealEvents.

    Kept separate from the broker's view ON PURPOSE (M7.3): the whole
    point of :meth:`reconcile` is diffing what WE intended against what
    Shioaji simulation reports, so mismatches surface instead of being
    absorbed into broker-of-record state.
    """

    def __init__(
        self,
        *,
        sink: Callable[[Mapping[str, Any]], None] | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.entries: list[dict[str, Any]] = []
        self._sink = sink if sink is not None else lambda _entry: None
        self._clock = clock or (lambda: datetime.now(UTC))

    # -- append-only recording -------------------------------------------------

    def record_intended(
        self,
        *,
        order_id: str,
        code: str,
        action: Literal["buy", "sell"],
        qty: int,
        price: float | None,
    ) -> None:
        entry: dict[str, Any] = {
            "kind": "intended",
            "ts": self._clock().isoformat(),
            "order_id": order_id,
            "code": code,
            "action": action,
            "qty": qty,
            "price": price,
        }
        self.entries.append(entry)
        self._sink(entry)

    def record_fill(self, deal: DealEvent, *, action: Literal["buy", "sell"] | None) -> None:
        entry: dict[str, Any] = {
            "kind": "fill",
            "ts": deal.ts.isoformat(),
            "order_id": deal.order_id,
            "qty": deal.qty,
            "price": deal.price,
            "action": action,
        }
        self.entries.append(entry)
        self._sink(entry)

    # -- queries ---------------------------------------------------------------

    def intended(self) -> dict[str, dict[str, Any]]:
        return {e["order_id"]: e for e in self.entries if e["kind"] == "intended"}

    def filled_qty_by_order(self) -> dict[str, int]:
        totals: dict[str, int] = {}
        for e in self.entries:
            if e["kind"] == "fill":
                totals[e["order_id"]] = totals.get(e["order_id"], 0) + e["qty"]
        return totals

    def side_of(self, order_id: str) -> Literal["buy", "sell"] | None:
        entry = self.intended().get(order_id)
        return entry["action"] if entry is not None else None

    def realized_pnl(self) -> float:
        """Cash-style realized P&L over fills with a known side.

        Sell proceeds minus buy cost, at fill prices. This is a
        simulation bookkeeping figure, not a claim about real-market
        execution quality.
        """
        pnl = 0.0
        for e in self.entries:
            if e["kind"] != "fill" or e["action"] is None:
                continue
            signed = e["qty"] * float(e["price"])
            pnl += -signed if e["action"] == "buy" else signed
        return round(pnl, 6)

    # -- reconciliation ----------------------------------------------------------

    def reconcile(self, history: Iterable[OrderState]) -> ReconciliationReport:
        """Diff ledger intents against the broker-reported order states."""
        intended = self.intended()
        latest: dict[str, OrderState] = {}
        for state in history:
            latest[state.order_id] = state
        broker_fills = self.filled_qty_by_order()

        intended_not_filled: list[str] = []
        partial_fills: list[str] = []
        matched = 0
        for order_id, entry in intended.items():
            state = latest.get(order_id)
            broker_qty = state.filled_qty if state is not None else broker_fills.get(order_id, 0)
            if state is not None and state.status == "filled" and broker_qty >= entry["qty"]:
                matched += 1
                continue
            if 0 < broker_qty < entry["qty"]:
                partial_fills.append(order_id)
            else:
                intended_not_filled.append(order_id)

        unexpected_fills = tuple(
            sorted(
                order_id
                for order_id, state in latest.items()
                if state.filled_qty > 0 and order_id not in intended
            )
        )
        return ReconciliationReport(
            matched=matched,
            intended_not_filled=tuple(sorted(intended_not_filled)),
            unexpected_fills=unexpected_fills,
            partial_fills=tuple(sorted(partial_fills)),
        )


# ---------------------------------------------------------------------------
# ShioajiSimulationAdapter
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SimulationPnl:
    """P&L snapshot for one deployment."""

    realized: float
    unrealized: float
    unmarked: tuple[str, ...] = ()


class _Deployment:
    """Internal mutable deployment record (never leaves the adapter)."""

    __slots__ = ("artifact_id", "decision_id", "deployment_id", "state")

    def __init__(self, artifact_id: str, decision_id: str) -> None:
        self.artifact_id = artifact_id
        self.decision_id = decision_id
        self.deployment_id = f"{_DEPLOYMENT_PREFIX}-{artifact_id[:16]}"
        self.state: Literal["running", "stopped"] = "running"


class ShioajiSimulationAdapter:
    """ExecutionPlatform adapter over a Shioaji *simulation* session.

    Parameters
    ----------
    sdk:
        The injected :class:`ShioajiSDK` seam (fake in tests, real
        ``shioaji.Api`` in integration runs).
    credentials:
        Caller-built simulation credentials; stored privately and never
        exposed. Distinct from any production identity per M7.3.
    clock:
        Wall-clock injection for approval-expiry checks and ledger
        timestamps (tests pin it).
    ledger_sink:
        Optional JSONL-style sink receiving every ledger entry.
    """

    def __init__(
        self,
        sdk: ShioajiSDK,
        credentials: ShioajiCredentials,
        *,
        clock: Callable[[], datetime] | None = None,
        ledger_sink: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> None:
        self._sdk = sdk
        self._credentials = credentials
        self._clock = clock or (lambda: datetime.now(UTC))
        self._ledger = PaperLedger(sink=ledger_sink, clock=self._clock)
        self._deployments: dict[str, _Deployment] = {}  # artifact_id -> record
        self._events: list[dict[str, str]] = []
        self._logged_in = False
        # Wire callbacks immediately: quote/order/deal flow reaches us
        # push-only, never by polling.
        self._sdk.on_order(self._on_order_event)
        self._sdk.on_deal(self._on_deal_event)

    # -- push-only callback wiring (no polling counterpart exists) ------------

    def _on_order_event(self, state: OrderState) -> None:
        self._events.append(
            {
                "type": "order_state",
                "order_id": state.order_id,
                "status": state.status,
                "filled_qty": str(state.filled_qty),
            }
        )

    def _on_deal_event(self, deal: DealEvent) -> None:
        self._ledger.record_fill(deal, action=self._ledger.side_of(deal.order_id))
        self._events.append(
            {
                "type": "deal",
                "order_id": deal.order_id,
                "qty": str(deal.qty),
                "price": str(deal.price),
                "ts": deal.ts.isoformat(),
            }
        )

    # -- local approval checks (mirrored, tiny, deliberately not imported) ----

    def _validate_decision(
        self, decision: ApprovalDecision, *, artifact_id: str | None = None
    ) -> None:
        # Duplicated on purpose: these three checks mirror gateway policy
        # without coupling this adapter to gateway internals.
        if decision.environment != "paper":
            raise PromotionForbiddenError("ShioajiSimulationAdapter accepts paper approvals only")
        if decision.expires_at <= self._clock():
            raise ExpiredApprovalError(
                f"approval {decision.decision_id} expired at {decision.expires_at.isoformat()}"
            )
        if artifact_id is not None and decision.artifact_id != artifact_id:
            raise HashMismatchError("decision.artifact_id does not match the dispatched artifact")

    def _deployment_for(self, decision: ApprovalDecision) -> _Deployment:
        deployment = self._deployments.get(decision.artifact_id)
        if deployment is None:
            raise ExecutionContractError(
                f"no simulation deployment for artifact {decision.artifact_id}"
            )
        return deployment

    def _scrub(self, text: str) -> str:
        """Replace any credential value embedded in a redacted error line.

        First-line truncation alone cannot guarantee the first line is
        clean, so known credential values are overwritten too.
        """
        for secret in (
            self._credentials.api_key,
            self._credentials.secret_key,
            self._credentials.person_id,
        ):
            if secret:
                text = text.replace(secret, "<redacted>")
        return text

    def _ensure_login(self) -> None:
        if self._logged_in:
            return
        try:
            self._sdk.login(self._credentials.api_key, self._credentials.secret_key)
        except Exception as exc:  # noqa: BLE001 — boundary converts everything
            # `from None`: the original exception can carry full error
            # contents; it must not ride along into tracebacks.
            raise ExecutionContractError(
                f"shioaji simulation login failed ({self._scrub(_redact_error(exc))})"
            ) from None
        self._logged_in = True

    def _sdk_call(self, description: str, fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except ExecutionContractError:
            raise
        except Exception as exc:  # noqa: BLE001 — boundary converts everything
            raise ExecutionContractError(
                f"shioaji simulation error during {description} ({self._scrub(_redact_error(exc))})"
            ) from None

    # -- research-side operations ----------------------------------------------

    def compile(self, artifact: StrategyArtifact) -> CompileResult:
        """No-op: the simulation takes strategy source as-is.

        There is no server-side compiler to satisfy, so compilation
        cannot fail here; this stub exists purely so research-side
        plumbing works unchanged against both platforms.
        """
        return CompileResult(ok=True, compile_id=f"saj-compile-{artifact.artifact_id[:16]}")

    def backtest(self, artifact: StrategyArtifact) -> Any:
        raise InsufficientCapabilityError(_UNSUPPORTED_MSG)

    # -- gateway-only operations ------------------------------------------------

    def deploy_paper(self, artifact: StrategyArtifact, decision: ApprovalDecision) -> str:
        """Register the strategy; v1 places NO initial orders."""
        self._validate_decision(decision, artifact_id=artifact.artifact_id)
        self._ensure_login()
        deployment = _Deployment(artifact.artifact_id, decision.decision_id)
        self._deployments[artifact.artifact_id] = deployment
        self._events.append(
            {
                "type": "deployed",
                "deployment_id": deployment.deployment_id,
                "artifact_id": artifact.artifact_id,
            }
        )
        return deployment.deployment_id

    def submit_order(
        self,
        decision: ApprovalDecision,
        *,
        code: str,
        action: Literal["buy", "sell"],
        qty: int,
        price: float | None = None,
    ) -> OrderResult:
        """Submit one signal order (halted after :meth:`stop`)."""
        self._validate_decision(decision)
        deployment = self._deployment_for(decision)
        if deployment.state == "stopped":
            raise ExecutionContractError(
                f"deployment {deployment.deployment_id} is stopped; new signals halted"
            )
        self._ensure_login()
        result: OrderResult = self._sdk_call(
            "place_order",
            lambda: self._sdk.place_order(
                {"code": code},
                {"action": action, "quantity": qty, "price": price},
            ),
        )
        self._ledger.record_intended(
            order_id=result.order_id, code=code, action=action, qty=qty, price=price
        )
        return result

    def status(self, decision: ApprovalDecision) -> StatusResult:
        self._validate_decision(decision)
        deployment = self._deployment_for(decision)
        states = self._sdk_call("update_status", self._sdk.update_status)
        positions = self._sdk_call("positions", self._sdk.positions)
        open_orders = tuple(
            {
                "order_id": s.order_id,
                "status": s.status,
                "filled_qty": str(s.filled_qty),
                "price": "" if s.price is None else str(s.price),
            }
            for s in states
            if s.status in ("pending", "submitted")
        )
        return StatusResult(
            state=deployment.state,
            positions=tuple(
                {"code": p.code, "qty": str(p.qty), "avg_price": str(p.avg_price)}
                for p in positions
            ),
            open_orders=open_orders,
        )

    def events(self, decision: ApprovalDecision) -> Iterable[Mapping[str, str]]:
        self._validate_decision(decision)
        self._deployment_for(decision)
        return tuple(self._events)

    def stop(self, decision: ApprovalDecision) -> None:
        """Halt NEW SIGNALS only. Open orders stay, positions stay."""
        self._validate_decision(decision)
        deployment = self._deployment_for(decision)
        deployment.state = "stopped"
        self._events.append({"type": "stopped", "deployment_id": deployment.deployment_id})

    def cancel_orders(self, decision: ApprovalDecision) -> None:
        """Cancel OPEN ORDERS only. Positions untouched."""
        self._validate_decision(decision)
        self._deployment_for(decision)
        self._ensure_login()
        states = self._sdk_call("update_status", self._sdk.update_status)
        cancelled: list[str] = []
        for state in states:
            if state.status not in ("pending", "submitted"):
                continue
            self._sdk_call(
                "cancel_order",
                lambda oid=state.order_id: self._sdk.cancel_order(oid),
            )
            cancelled.append(state.order_id)
        self._events.append({"type": "orders_cancelled", "order_ids": ",".join(cancelled)})

    def liquidate(self, decision: ApprovalDecision) -> None:
        """Cancel ALL open orders AND flatten EVERY position.

        Strictly stronger than ``cancel_orders``; per M7.4 discipline
        this operation deserves explicit confirmation upstream.
        """
        self._validate_decision(decision)
        self._deployment_for(decision)
        self.cancel_orders(decision)
        positions = self._sdk_call("positions", self._sdk.positions)
        for position in positions:
            if position.qty == 0:
                continue
            action: Literal["buy", "sell"] = "sell" if position.qty > 0 else "buy"
            result: OrderResult = self._sdk_call(
                "flatten_order",
                lambda p=position, a=action: self._sdk.place_order(
                    {"code": p.code},
                    {
                        "action": a,
                        "quantity": abs(p.qty),
                        "price": None,
                    },
                ),
            )
            self._ledger.record_intended(
                order_id=result.order_id,
                code=position.code,
                action=action,
                qty=abs(position.qty),
                price=None,
            )

    # -- simulation-only views ---------------------------------------------------

    def reconcile(self, decision: ApprovalDecision) -> ReconciliationReport:
        """Diff the independent paper ledger against the broker sweep."""
        self._validate_decision(decision)
        self._deployment_for(decision)
        states = self._sdk_call("update_status", self._sdk.update_status)
        return self._ledger.reconcile(states)

    def pnl(
        self, decision: ApprovalDecision, marks: Mapping[str, float] | None = None
    ) -> SimulationPnl:
        """Realized P&L from ledger fills + unrealized from marked positions.

        Unrealized values require caller-supplied marks: quotes arrive
        via subscription, so the adapter never polls a last price here.
        """
        self._validate_decision(decision)
        self._deployment_for(decision)
        positions = self._sdk_call("positions", self._sdk.positions)
        mark_map = marks or {}
        unrealized = 0.0
        unmarked: list[str] = []
        for position in positions:
            if position.qty == 0:
                continue
            mark = mark_map.get(position.code)
            if mark is None:
                unmarked.append(position.code)
                continue
            unrealized += position.qty * (mark - position.avg_price)
        return SimulationPnl(
            realized=self._ledger.realized_pnl(),
            unrealized=round(unrealized, 6),
            unmarked=tuple(sorted(unmarked)),
        )
