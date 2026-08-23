"""M7.1 execution platform adapter layer.

This module defines the seam between the Execution Gateway and any real
broker / backtesting backend (QuantConnect, Shioaji simulation, ...):

- :class:`ExecutionPlatform` — the structural interface every adapter
  implements, one method per capability.
- :class:`CAPABILITY_REQUIREMENTS` — the authoritative map from method
  name to the ``Capability`` set the Gateway must verify before dispatch.
- :class:`CompileResult` / :class:`BacktestResult` / :class:`StatusResult`
  — frozen, JSON-friendly result envelopes (tuples over lists).
- :class:`ResearchPlatformView` — the interface-segregation boundary.
  The Research Agent receives this wrapper and can therefore never reach
  ``deploy_paper`` / ``stop`` / ``cancel_orders`` / ``liquidate``, even
  by attribute access: the wrapper uses ``__slots__`` and forwards only
  the three read-only research operations. Capability enforcement still
  happens inside the Gateway; the view is structural defence so the
  agent's tool surface cannot even name the mutating operations.
- :class:`InMemoryPlatform` — a deterministic reference implementation
  for tests: no network, no I/O, no randomness; every value is derived
  from the artifact id's SHA-256 and every call is recorded in an
  append-only log.

Like ``contracts.py``, nothing here reads environment variables, holds
credentials, or touches the network.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Final, Protocol, runtime_checkable

from stock_agent.execution.contracts import (
    ApprovalDecision,
    Capability,
    PromotionForbiddenError,
    StrategyArtifact,
)

# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompileResult:
    """Outcome of compiling a StrategyArtifact on the platform."""

    ok: bool
    compile_id: str | None
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class BacktestResult:
    """Outcome of running a StrategyArtifact through the backtester."""

    ok: bool
    backtest_id: str | None
    metrics: Mapping[str, float]
    orders: tuple[Mapping[str, str], ...] = ()
    logs: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class StatusResult:
    """Point-in-time snapshot of a deployed strategy's state."""

    state: str
    positions: tuple[Mapping[str, str], ...] = ()
    open_orders: tuple[Mapping[str, str], ...] = ()


# ---------------------------------------------------------------------------
# Platform interface
# ---------------------------------------------------------------------------

# Authoritative method -> required capabilities map. The Gateway consults
# this table before dispatching; adapters must not widen it.
CAPABILITY_REQUIREMENTS: Final[Mapping[str, frozenset[Capability]]] = {
    "compile": frozenset({"compile"}),
    "backtest": frozenset({"backtest"}),
    "deploy_paper": frozenset({"deploy_paper"}),
    "status": frozenset({"status", "read"}),
    "events": frozenset({"events", "read"}),
    "stop": frozenset({"stop"}),
    "cancel_orders": frozenset({"cancel_orders"}),
    "liquidate": frozenset({"liquidate"}),
}


@runtime_checkable
class ExecutionPlatform(Protocol):
    """Structural interface to a real execution backend.

    One method per operation; the required ``Capability`` is stated in
    each docstring and mirrored in :data:`CAPABILITY_REQUIREMENTS`.
    Implementations must remain free of credentials — the Gateway owns
    secrets and performs the capability check per dispatch.
    """

    def compile(self, artifact: StrategyArtifact) -> CompileResult:
        """Compile the artifact's strategy source.

        Requires capability: ``compile``.
        """
        ...

    def backtest(self, artifact: StrategyArtifact) -> BacktestResult:
        """Run the artifact through the platform's backtester.

        Requires capability: ``backtest``.
        """
        ...

    def deploy_paper(self, artifact: StrategyArtifact, decision: ApprovalDecision) -> str:
        """Deploy the artifact to the paper environment authorized by
        ``decision``.

        Requires capability: ``deploy_paper``.
        """
        ...

    def status(self, decision: ApprovalDecision) -> StatusResult:
        """Return the current state, positions, and open orders for the
        deployment bound to ``decision``.

        Requires capabilities: ``status`` and ``read``.
        """
        ...

    def events(self, decision: ApprovalDecision) -> Iterable[Mapping[str, str]]:
        """Stream execution events (fills, errors, heartbeats) for the
        deployment bound to ``decision``.

        Requires capabilities: ``events`` and ``read``.
        """
        ...

    def stop(self, decision: ApprovalDecision) -> None:
        """Stop the strategy bound to ``decision`` without liquidating.

        Requires capability: ``stop``.
        """
        ...

    def cancel_orders(self, decision: ApprovalDecision) -> None:
        """Cancel all open orders for the deployment bound to
        ``decision``.

        Requires capability: ``cancel_orders``.
        """
        ...

    def liquidate(self, decision: ApprovalDecision) -> None:
        """Flatten all positions for the deployment bound to ``decision``.

        Requires capability: ``liquidate``.
        """
        ...


# ---------------------------------------------------------------------------
# Research-side interface-segregation boundary
# ---------------------------------------------------------------------------


class ResearchPlatformView:
    """The ONLY platform surface handed to the Research Agent.

    This is the interface-segregation boundary: the wrapper forwards
    exactly ``compile`` / ``backtest`` / ``read_status`` and nothing
    else. Because the class uses ``__slots__`` and defines no
    ``__getattr__`` pass-through, the agent can never reach the mutating
    capabilities (``deploy_paper`` / ``stop`` / ``cancel_orders`` /
    ``liquidate`` / ``events``) even by attribute access — the names do
    not exist on instances. Structural isolation complements the
    Gateway's capability check; it does not replace it.
    """

    __slots__ = ("_platform",)

    def __init__(self, platform: ExecutionPlatform) -> None:
        self._platform = platform

    def compile(self, artifact: StrategyArtifact) -> CompileResult:
        """Forwarded compile; requires the ``compile`` capability."""
        return self._platform.compile(artifact)

    def backtest(self, artifact: StrategyArtifact) -> BacktestResult:
        """Forwarded backtest; requires the ``backtest`` capability."""
        return self._platform.backtest(artifact)

    def read_status(self, decision: ApprovalDecision) -> StatusResult:
        """Read-only status probe; requires ``status`` + ``read``."""
        return self._platform.status(decision)


# ---------------------------------------------------------------------------
# Deterministic in-memory reference implementation
# ---------------------------------------------------------------------------


def _seed_from_artifact_id(artifact_id: str) -> int:
    """Stable integer seed derived from the content-addressed id."""
    digest = hashlib.sha256(artifact_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:16], "big")


def _derived_id(prefix: str, artifact_id: str) -> str:
    """Deterministic platform id: ``<prefix>-<16 hex>`` of the artifact hash."""
    return f"{prefix}-{hashlib.sha256(artifact_id.encode('utf-8')).hexdigest()[:16]}"


class InMemoryPlatform:
    """Deterministic reference ExecutionPlatform for tests.

    - Accepts any valid :class:`StrategyArtifact`; compile/backtest
      results are derived purely from ``artifact.artifact_id`` (same
      artifact ⇒ byte-identical results, across instances too).
    - Every call appends ``(method_name, artifact_id_or_decision_id)``
      to :attr:`calls` in invocation order.
    - ``deploy_paper`` requires a decision and rejects
      ``environment != "paper"`` (defence-in-depth: contracts.py already
      refuses to construct a ``live`` decision). It deliberately does
      NOT validate hashes/expiry — that is the Gateway's job.
    - No network, no I/O, no randomness.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    # -- research-side operations ------------------------------------------

    def compile(self, artifact: StrategyArtifact) -> CompileResult:
        self.calls.append(("compile", artifact.artifact_id))
        return CompileResult(
            ok=True,
            compile_id=_derived_id("compile", artifact.artifact_id),
            errors=(),
        )

    def backtest(self, artifact: StrategyArtifact) -> BacktestResult:
        self.calls.append(("backtest", artifact.artifact_id))
        seed = _seed_from_artifact_id(artifact.artifact_id)
        # Deterministic pseudo-metrics: fixed-width slices of the seed,
        # scaled into plausible ranges. Same artifact ⇒ same numbers.
        metrics: Mapping[str, float] = {
            "sharpe": round((seed % 10_000) / 10_000 * 4.0 - 2.0, 6),
            "annual_return": round(((seed >> 32) % 10_000) / 10_000 * 0.8 - 0.3, 6),
            "max_drawdown": round(-((seed >> 64) % 10_000) / 10_000 * 0.5, 6),
        }
        # One canned order per universe symbol keeps the result tied to
        # the artifact while staying fully deterministic.
        orders: tuple[Mapping[str, str], ...] = tuple(
            {"symbol": symbol, "side": "buy", "quantity": "100"} for symbol in artifact.universe
        )
        logs: tuple[str, ...] = (
            f"backtest start artifact={artifact.artifact_id}",
            f"universe={','.join(artifact.universe)}",
            f"backtest done orders={len(orders)}",
        )
        return BacktestResult(
            ok=True,
            backtest_id=_derived_id("backtest", artifact.artifact_id),
            metrics=metrics,
            orders=orders,
            logs=logs,
            errors=(),
        )

    # -- gateway-only operations --------------------------------------------

    def deploy_paper(self, artifact: StrategyArtifact, decision: ApprovalDecision) -> str:
        if decision.environment != "paper":
            raise PromotionForbiddenError(
                f"InMemoryPlatform deploys to paper only; got environment={decision.environment!r}"
            )
        self.calls.append(("deploy_paper", artifact.artifact_id))
        return _derived_id("deploy", artifact.artifact_id)

    def status(self, decision: ApprovalDecision) -> StatusResult:
        self.calls.append(("status", decision.decision_id))
        return StatusResult(state="running", positions=(), open_orders=())

    def events(self, decision: ApprovalDecision) -> Iterable[Mapping[str, str]]:
        self.calls.append(("events", decision.decision_id))
        return ({"type": "heartbeat", "decision_id": decision.decision_id},)

    def stop(self, decision: ApprovalDecision) -> None:
        self.calls.append(("stop", decision.decision_id))

    def cancel_orders(self, decision: ApprovalDecision) -> None:
        self.calls.append(("cancel_orders", decision.decision_id))

    def liquidate(self, decision: ApprovalDecision) -> None:
        self.calls.append(("liquidate", decision.decision_id))
