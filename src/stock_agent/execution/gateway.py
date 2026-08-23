"""M7.1 ExecutionGateway: policy chokepoint between the graph and the platform.

The Gateway is the ONLY component allowed to hold platform credentials.
Every ``dispatch`` re-validates the full contract chain (hashes, hard
gates, approval, capability, expiry, environment) before the platform
adapter is touched. Timeouts are surfaced as ``ExecutionContractError``
so callers reconcile instead of blind-retrying; every attempt lands in
``audit_log``, redacted down to whitelisted fields.

The Gateway deliberately does NOT import ``platform.py`` (written in
parallel by WS-3). It codes against a minimal structural protocol:
anything with callable ``compile(artifact)`` / ``backtest(artifact)`` /
per-operation methods satisfies it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any, Final, Protocol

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

# Capability requirements per operation. Kept identical to the M7.1 spec
# here rather than imported from platform.py so this module stays usable
# while the parallel workstream lands; a later re-export swap must not
# change these sets.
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

# Operations that mutate state beyond local compile/backtest/read: they
# always require a human ApprovalDecision, never run with decision=None.
_DECISION_REQUIRED: Final[frozenset[str]] = frozenset(
    {"deploy_paper", "status", "events", "stop", "cancel_orders", "liquidate"}
)


class ExecutionPlatformLike(Protocol):
    """Minimal structural view of the platform adapter the Gateway needs.

    ``platform.py`` defines the rich Protocol; this local twin keeps the
    Gateway independently importable and testable against stubs.
    """

    def compile(self, artifact: StrategyArtifact) -> Any: ...

    def backtest(self, artifact: StrategyArtifact) -> Any: ...


def _utc_now() -> datetime:
    """Default wall clock; tests inject a fixed clock instead."""
    return datetime.now(UTC)


class ExecutionGateway:
    """Verifies the full M7.1 contract chain, then calls the platform.

    Credentials are stored privately and NEVER leave this object: no
    getter, no logging, no inclusion in results, exceptions, or audit
    records. Audit entries carry only whitelisted string fields.
    """

    def __init__(
        self,
        platform: ExecutionPlatformLike,
        *,
        credentials: Mapping[str, str],
        grants: Mapping[str, frozenset[Capability]],
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        # Private copy: later mutation of the caller's mapping cannot
        # leak into us, and there is intentionally no accessor.
        self._platform = platform
        self.grants: Mapping[str, frozenset[Capability]] = dict(grants)
        self._clock = clock or _utc_now
        # Idempotency ledger: key -> recorded result id, plus the
        # fingerprint of the payload each key was first used with.
        self._results: dict[str, str] = {}
        self._replay: dict[str, Any] = {}
        self._fingerprints: dict[str, tuple[str, str, str, str | None]] = {}
        self.audit_log: list[Mapping[str, str]] = []

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    def dispatch(
        self,
        actor: str,
        operation: str,
        artifact: StrategyArtifact,
        evaluation: EvaluationReport,
        decision: ApprovalDecision | None = None,
        *,
        idempotency_key: str | None = None,
    ) -> Any:
        """Run one gated operation. Every attempt appends an audit record."""
        decision_id = decision.decision_id if decision is not None else ""
        try:
            result = self._dispatch_checked(
                actor,
                operation,
                artifact,
                evaluation,
                decision,
                idempotency_key=idempotency_key,
            )
        except Exception as exc:
            self._audit(actor, operation, artifact.artifact_id, decision_id, type(exc).__name__)
            raise
        self._audit(actor, operation, artifact.artifact_id, decision_id, "ok")
        return result

    def _dispatch_checked(
        self,
        actor: str,
        operation: str,
        artifact: StrategyArtifact,
        evaluation: EvaluationReport,
        decision: ApprovalDecision | None,
        *,
        idempotency_key: str | None,
    ) -> Any:
        requirements = CAPABILITY_REQUIREMENTS.get(operation)
        if requirements is None:
            raise ExecutionContractError(f"unsupported operation: {operation}")

        # 1. Hash re-validation: ids must recompute from the payloads and
        #    the decision must bind exactly this artifact + evaluation.
        self._revalidate_artifact(artifact)
        self._revalidate_evaluation(evaluation)
        if decision is not None:
            if decision.artifact_id != artifact.artifact_id:
                raise HashMismatchError(
                    "decision.artifact_id does not match the dispatched artifact"
                )
            if decision.evaluation_id != evaluation.evaluation_id:
                raise HashMismatchError(
                    "decision.evaluation_id does not match the dispatched evaluation"
                )

        # 2. Hard-gate gate: a failing evaluation can never authorize
        #    anything, regardless of what the decision claims.
        if not evaluation.passed or evaluation.artifact_id != artifact.artifact_id:
            raise HardGateFailedError(evaluation.hard_failures())

        # 3. Approval boundary: anything beyond compile/backtest/read
        #    requires a human decision.
        if decision is None and operation in _DECISION_REQUIRED:
            raise InsufficientCapabilityError(
                f"operation '{operation}' requires an ApprovalDecision"
            )

        # 4. Capability check against the actor's granted set.
        granted = self.grants.get(actor, frozenset())
        missing = sorted(requirements - granted)
        if missing:
            raise InsufficientCapabilityError(
                f"actor '{actor}' is missing capabilities for '{operation}': " + ", ".join(missing)
            )

        if decision is not None:
            # 5. Expiry: strictly-future at dispatch time, on OUR clock.
            if decision.expires_at <= self._clock():
                raise ExpiredApprovalError(
                    f"approval {decision.decision_id} expired at {decision.expires_at.isoformat()}"
                )
            # 6. Environment: 'live' decisions cannot even be constructed
            #    in M7.1; re-check defensively in case that ever changes.
            if decision.environment != "paper":
                raise PromotionForbiddenError("only 'paper' decisions may be dispatched in M7.1")

        # 7. Idempotency: replay only when key AND payload fingerprint
        #    both match; divergent reuse under one key is a caller bug.
        if idempotency_key is not None:
            fingerprint = (
                actor,
                operation,
                artifact.artifact_id,
                decision.decision_id if decision is not None else None,
            )
            seen = self._fingerprints.get(idempotency_key)
            if seen is not None:
                if seen != fingerprint:
                    raise ExecutionContractError("idempotency key reuse")
                # Recorded replay: platform is NOT called again.
                return self._replay[idempotency_key]

        # 8. Platform call. A timeout leaves the remote state unknown, so
        #    we refuse to retry here: the caller MUST reconcile first.
        token = idempotency_key or (decision.decision_id if decision else "")
        call = getattr(self._platform, operation, None)
        if call is None:
            raise ExecutionContractError(
                f"platform adapter does not implement operation: {operation}"
            )
        try:
            # Adapter signatures differ per operation: research-side ops
            # take the artifact, deploy takes both, and every decision-
            # bound monitoring/control op takes the decision alone. All
            # decision-bound operations are in _DECISION_REQUIRED, so a
            # decision is guaranteed non-None on those paths.
            if operation == "deploy_paper":
                result = call(artifact, decision)
            elif operation in ("compile", "backtest"):
                result = call(artifact)
            else:
                result = call(decision)
        except TimeoutError as exc:
            raise ExecutionContractError(
                f"timeout — reconciliation required; operation state unknown: {operation}/{token}"
            ) from exc

        if idempotency_key is not None:
            self._fingerprints[idempotency_key] = (
                actor,
                operation,
                artifact.artifact_id,
                decision.decision_id if decision is not None else None,
            )
            self._results[idempotency_key] = self._result_id(result)
            self._replay[idempotency_key] = result
        return result

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _revalidate_artifact(artifact: StrategyArtifact) -> None:
        """Recompute ``artifact_id`` from the payload and compare.

        Frozen models make in-place tampering impossible today, but the
        recompute defends against a future non-frozen refactor and
        documents that the Gateway trusts only derived hashes.
        """
        payload = artifact.model_dump()
        payload["artifact_id"] = None  # forces derivation in the validator
        fresh = StrategyArtifact.model_validate(payload)
        if fresh.artifact_id != artifact.artifact_id:
            raise HashMismatchError("artifact_id does not match the canonical hash of its fields")

    @staticmethod
    def _revalidate_evaluation(evaluation: EvaluationReport) -> None:
        payload = evaluation.model_dump()
        payload["evaluation_id"] = None  # forces derivation in the validator
        fresh = EvaluationReport.model_validate(payload)
        if fresh.evaluation_id != evaluation.evaluation_id:
            raise HashMismatchError("evaluation_id does not match the canonical hash of its fields")

    @staticmethod
    def _result_id(result: Any) -> str:
        """Best-effort stable identifier for a platform result.

        Some adapters (e.g. ``deploy_paper``) return a bare id string
        rather than a result object; the string itself is the id then.
        """
        if isinstance(result, str) and result:
            return result
        for attr in ("result_id", "compile_id", "backtest_id", "deployment_id", "id"):
            value = getattr(result, attr, None)
            if isinstance(value, str) and value:
                return value
        return ""

    def _audit(
        self,
        actor: str,
        operation: str,
        artifact_id: str,
        decision_id: str,
        outcome: str,
    ) -> None:
        """Append a redacted record. Whitelisted fields ONLY: credentials
        and raw exception text must never reach the log."""
        self.audit_log.append(
            {
                "actor": actor,
                "operation": operation,
                "artifact_id": artifact_id,
                "decision_id": decision_id,
                "outcome": outcome,
                "timestamp": self._clock().isoformat(),
            }
        )
