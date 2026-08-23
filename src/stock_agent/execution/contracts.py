"""M7.1 execution contracts: frozen, content-addressed bundles.

Three models bind a research artifact, a deterministic evaluation, and a
human reviewer's approval into a single auditable chain:

    StrategyArtifact  --(artifact_id)-->  ApprovalDecision  --(environment)-->  ExecutionGateway
           \\                                  /
            \\-- (EvaluationReport.evaluation_id) --/

All three are Pydantic v2 models with ``frozen=True`` and
``extra="forbid"``. Every public field type is concrete (no ``Any``
leakage outside of ``Mapping[str, JSONScalar]``). The module is
deliberately I/O-free: no env reads, no network, no clock skew, no
credentials. The caller is responsible for supplying a timezone-aware
``datetime`` for ``ApprovalDecision`` and for generating the reviewer
identifiers.

Hash semantics
--------------
* ``StrategyArtifact.artifact_id`` is SHA-256 over canonical JSON of
  ``(code, language, parameters, universe, data_snapshot_id,
  dependencies)``. Any field change invalidates every approval that
  pointed at the previous hash.
* ``EvaluationReport.evaluation_id`` is SHA-256 over canonical JSON of
  the bound ``artifact_id``, the gate booleans, reasons, metrics, and
  warnings. An evaluation is therefore tamper-evidently tied to exactly
  one artifact: any change to either side invalidates the id. A
  reviewer cannot flip a hard fail to pass by re-running the model;
  only ``revision`` produces a new evaluation with a new id.
* ``ApprovalDecision.decision_id`` is a fresh UUID4 — approvals are
  not content-addressed because they include reviewer identity and
  expiry.

The ``_canonical_json`` helper is intentionally duplicated from
``stock_agent.tools.snapshot`` rather than imported, so that the
contracts module has no reverse dependency on the Research Agent and
can be consumed by WS-2 / WS-3 in isolation.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from typing import Any, Final, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

# ---------------------------------------------------------------------------
# Public type aliases
# ---------------------------------------------------------------------------

# A JSON-serializable scalar: nothing richer than what ``json.dumps`` can
# round-trip without a custom encoder. Used for parameter values and
# metadata so that ``_canonical_json`` is always well-defined.
JSONScalar = str | int | float | bool | None

# ExecutionPlatform capabilities. ``live``-mutating capabilities are
# intentionally explicit so that capability checks read in review.
Capability = Literal[
    "compile",
    "backtest",
    "deploy_paper",
    "status",
    "events",
    "stop",
    "cancel_orders",
    "liquidate",
    "read",
]

# The Research Agent is forbidden from obtaining any deploy / live-mutating
# capability. M7.1 is research-side only: it can compile, backtest, and
# read status — never submit, never cancel, never liquidate.
RESEARCH_AGENT_CAPABILITIES: Final[frozenset[Capability]] = frozenset(
    {"compile", "backtest", "read"}
)

# SHA-256 hex pattern used for both artifact_id and evaluation_id.
_SHA256_HEX: Final[str] = r"^[0-9a-f]{64}$"

# M7.1 environment allow-list. ``"live"`` is reserved for M7.4 and
# rejected at construction time — see ``ApprovalDecision`` validator.
_Environment = Literal["paper", "live"]


# ---------------------------------------------------------------------------
# Internal helpers (self-contained, NOT re-exported)
# ---------------------------------------------------------------------------


def _canonical_json(value: Any) -> str:
    """Stable JSON encoder shared with snapshot.py's hashing pattern.

    Sorted keys, no whitespace, no NaN/Inf, UTF-8. We do not import the
    helper from ``stock_agent.tools.snapshot`` so that this module stays
    a leaf with no upward dependency.
    """
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        default=_json_default,
    )


def _json_default(value: Any) -> Any:
    # ``Mapping`` is accepted so callers can pass plain dicts; tuples
    # round-trip as lists which is fine for hashing (sorted canonical
    # form is identical).
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(f"unsupported value for canonical json: {type(value).__name__}")


def _sha256_hex(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode()).hexdigest()


def _now_utc() -> datetime:
    """Single hook so tests can monkeypatch the wall clock if needed.

    Returns a timezone-aware UTC datetime. This is the only time source
    inside this module; callers that need a different clock for tests
    should replace the binding at import time.
    """
    return datetime.now(UTC)


# ---------------------------------------------------------------------------
# StrategyArtifact
# ---------------------------------------------------------------------------


class StrategyArtifact(BaseModel):
    """Immutable, content-addressed bundle describing a runnable strategy.

    ``artifact_id`` is derived, never accepted from the caller. Any change
    to ``code``, ``language``, ``parameters``, ``universe``,
    ``data_snapshot_id``, or ``dependencies`` produces a new hash, which
    in turn invalidates every ``ApprovalDecision`` that pointed at the
    old id (the Gateway must re-validate before dispatch).

    ``data_snapshot_id`` MUST equal a previously validated
    ``MarketDataSnapshot.snapshot_id`` (see ``stock_agent.graph.state``).
    The Research Agent never supplies this directly; the value is
    copied from the report the synthesis node validated against.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    # ``artifact_id`` is computed in the before-validator below; we still
    # declare it so the schema and pattern check apply to the derived
    # value. Callers that bypass ``.create`` must compute the same hash
    # externally and pass it in ``artifact_id``; the after-validator
    # rejects any divergence.
    artifact_id: str = Field(pattern=_SHA256_HEX)
    code: str = Field(min_length=1)
    language: Literal["python"] = "python"
    parameters: Mapping[str, JSONScalar] = Field(default_factory=dict)
    universe: tuple[str, ...] = Field(default_factory=tuple)
    data_snapshot_id: str = Field(pattern=_SHA256_HEX)
    dependencies: tuple[tuple[str, str], ...] = Field(default_factory=tuple)
    metadata: Mapping[str, JSONScalar] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _derive_artifact_id(cls, data: Any) -> Any:
        """Compute ``artifact_id`` from the canonical payload.

        The before-mode hook runs before field validation, so it can
        normalize the input and inject the derived id. We also sort
        ``universe`` and ``dependencies`` here so the hash is always
        computed over the canonical (sorted, deduped) form regardless
        of what the caller supplied.
        """
        if not isinstance(data, Mapping):
            return data
        payload_in = dict(data)

        # Normalize universe: reject empties, sort, dedupe. We refuse
        # empty symbols rather than silently dropping them so callers
        # do not pass garbage through to the Gateway.
        universe_in = payload_in.get("universe") or ()
        if isinstance(universe_in, str):
            universe_iter: Iterable[str] = (universe_in,)
        elif isinstance(universe_in, Mapping):
            universe_iter = ()
        else:
            universe_iter = universe_in
        clean_universe_list: list[str] = []
        seen_symbols: set[str] = set()
        for symbol in universe_iter:
            if not isinstance(symbol, str):
                raise ValueError("universe symbols must be strings")  # noqa: TRY004 — ValueError keeps uniform ValidationError wrapping
            if not symbol.strip():
                raise ValueError("universe symbols must be non-empty")
            if symbol in seen_symbols:
                continue
            seen_symbols.add(symbol)
            clean_universe_list.append(symbol)
        clean_universe = tuple(sorted(clean_universe_list))
        payload_in["universe"] = clean_universe
        # Normalize dependencies: accept either a Mapping[name, version]
        # or a sequence of (name, version) pairs; sort by name; reject
        # empties and duplicates.
        clean_deps_list: list[tuple[str, str]] = []
        seen_dep_names: set[str] = set()
        deps_in = payload_in.get("dependencies")
        if deps_in is None:
            pass
        elif isinstance(deps_in, Mapping):
            for name, version in deps_in.items():
                if not isinstance(name, str) or not isinstance(version, str):
                    raise ValueError(  # noqa: TRY004 — ValueError keeps uniform ValidationError wrapping
                        "dependency names and version pins must be strings"
                    )
                if not name or not version:
                    raise ValueError("dependency name and version pin must both be non-empty")
                if name in seen_dep_names:
                    raise ValueError(f"duplicate dependency: {name}")
                seen_dep_names.add(name)
                clean_deps_list.append((name, version))
        else:
            for entry in deps_in:
                if not (isinstance(entry, tuple) and len(entry) == 2):
                    raise ValueError("dependency entries must be (name, version) tuples")
                name, version = entry
                if not isinstance(name, str) or not isinstance(version, str):
                    raise ValueError(  # noqa: TRY004 — ValueError keeps uniform ValidationError wrapping
                        "dependency names and version pins must be strings"
                    )
                if not name or not version:
                    raise ValueError("dependency name and version pin must both be non-empty")
                if name in seen_dep_names:
                    raise ValueError(f"duplicate dependency: {name}")
                seen_dep_names.add(name)
                clean_deps_list.append((name, version))
        clean_deps = tuple(sorted(clean_deps_list))
        payload_in["dependencies"] = clean_deps

        # Compute the hash from the canonical payload. ``parameters``
        # and ``metadata`` may be a Mapping; we cast to dict for the
        # canonical encoder.
        hash_payload = {
            "code": payload_in.get("code", ""),
            "language": payload_in.get("language", "python"),
            "parameters": dict(payload_in.get("parameters") or {}),
            "universe": list(clean_universe),
            "data_snapshot_id": payload_in.get("data_snapshot_id", ""),
            "dependencies": [[name, version] for name, version in clean_deps],
        }
        derived = _sha256_hex(hash_payload)

        # If the caller did supply an artifact_id, it must match. If
        # they did not, we inject the derived value. Both paths go
        # through field validation, so the SHA-256 pattern still
        # applies.
        if "artifact_id" in payload_in and payload_in["artifact_id"] not in (None, "", "0" * 64):
            if payload_in["artifact_id"] != derived:
                raise ValueError(
                    "artifact_id does not match the canonical hash of its fields; "
                    "omit artifact_id to let it be derived from the payload"
                )
        else:
            payload_in["artifact_id"] = derived

        return payload_in

    @model_validator(mode="after")
    def _enforce_invariants(self) -> StrategyArtifact:
        # Defence-in-depth: the before-validator already rejects empty
        # symbols and dependency pins on every validated path; these
        # loops re-assert the invariant so a future refactor of the
        # before-validator cannot silently weaken it.
        for name, version in self.dependencies:
            if not name or not version:
                raise ValueError("dependency name and version pin must both be non-empty")
        for symbol in self.universe:
            if not symbol.strip():
                raise ValueError("universe symbols must be non-empty")
        return self

    @classmethod
    def create(
        cls,
        *,
        code: str,
        parameters: Mapping[str, JSONScalar] | None = None,
        universe: Iterable[str] | None = None,
        data_snapshot_id: str,
        dependencies: Mapping[str, str] | None = None,
        metadata: Mapping[str, JSONScalar] | None = None,
        language: Literal["python"] = "python",
    ) -> StrategyArtifact:
        """Construct a StrategyArtifact with the hash derived from inputs.

        The caller never supplies ``artifact_id``; it is computed here
        from the canonical payload. Inputs are normalized to sorted /
        deduped form so two callers with the same logical content
        always produce the same hash.
        """
        # Reject empty / non-string symbols up front so the caller
        # sees the failure here rather than at the validator.
        clean_universe_list: list[str] = []
        for s in universe or ():
            if not isinstance(s, str):
                raise ValueError("universe symbols must be strings")  # noqa: TRY004 — ValueError keeps uniform ValidationError wrapping
            if not s.strip():
                raise ValueError("universe symbols must be non-empty")
            clean_universe_list.append(s)
        clean_universe = tuple(sorted(set(clean_universe_list)))
        clean_deps_pairs: list[tuple[str, str]] = []
        for name, version in (dependencies or {}).items():
            if not isinstance(name, str) or not isinstance(version, str):
                raise ValueError(  # noqa: TRY004 — ValueError keeps uniform ValidationError wrapping
                    "dependency names and version pins must be strings"
                )
            if not name or not version:
                raise ValueError("dependency name and version pin must both be non-empty")
            clean_deps_pairs.append((name, version))
        clean_deps = tuple(sorted(clean_deps_pairs))
        return cls(
            artifact_id="0" * 64,  # placeholder; validator recomputes
            code=code,
            language=language,
            parameters=dict(parameters or {}),
            universe=clean_universe,
            data_snapshot_id=data_snapshot_id,
            dependencies=clean_deps,
            metadata=dict(metadata or {}),
        )

    def with_field_replaced(self, **patch: Any) -> StrategyArtifact:
        """Return a new artifact with one or more fields replaced.

        Immutability is preserved: the original instance is untouched
        and a fresh ``artifact_id`` is computed for the new bundle, so
        any existing ``ApprovalDecision`` referencing the old id is
        automatically invalidated by the Gateway's hash check.
        """
        current = self.model_dump()
        current.update(patch)
        # ``artifact_id`` is derived; never let a caller pin it across a
        # replace. We force the placeholder and let the validator
        # recompute from the new payload.
        current["artifact_id"] = "0" * 64
        return StrategyArtifact(**current)


# ---------------------------------------------------------------------------
# EvaluationReport
# ---------------------------------------------------------------------------


class EvaluationReport(BaseModel):
    """Hard-gate evaluation of a StrategyArtifact.

    Every hard gate is a separate ``bool`` + ``reason`` pair; the soft
    fields (``metrics``, ``warnings``) are informational and never
    influence ``passed``. The ``model_validator`` enforces that
    ``passed`` is the AND of all hard gates — callers (including an LLM
    reviewer) cannot flip a hard fail to pass; the only way to clear a
    failure is to ``revision`` the artifact and re-run evaluation.

    The report is bound to its subject via ``artifact_id``, which is
    part of the hashed payload for ``evaluation_id``: an evaluation is
    tamper-evidently attached to exactly one StrategyArtifact, and the
    Gateway cross-checks ``ApprovalDecision.artifact_id ==
    EvaluationReport.artifact_id`` before dispatch.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    evaluation_id: str = Field(pattern=_SHA256_HEX)

    # The evaluated subject. Part of the hash payload below, so an
    # evaluation can never be replayed against a different artifact.
    artifact_id: str = Field(pattern=_SHA256_HEX)

    # Hard gates
    citation_valid: bool
    citation_reason: str
    point_in_time: bool
    pit_reason: str
    out_of_sample: bool
    oos_reason: str
    cost_realistic: bool
    cost_reason: str
    sample_size_adequate: bool
    sample_reason: str
    drawdown_within_limits: bool
    drawdown_reason: str
    reproducible: bool
    repro_reason: str
    code_policy_ok: bool
    code_policy_reason: str

    # Soft fields
    metrics: Mapping[str, float] = Field(default_factory=dict)
    warnings: tuple[str, ...] = Field(default_factory=tuple)

    # Derived — set by validator, but the field is declared so consumers
    # can read it without calling a property.
    passed: bool = False

    @model_validator(mode="before")
    @classmethod
    def _derive_evaluation_id(cls, data: Any) -> Any:
        """Compute ``evaluation_id`` and ``passed`` from the gate fields.

        Runs before field validation so it can inject both the derived
        id and the derived ``passed`` boolean. The id is SHA-256 over
        the canonical report payload; ``passed`` is AND of all hard
        gates. The after-validator still rejects ``passed=True`` when
        a hard gate is False (override attempt).
        """
        if not isinstance(data, Mapping):
            return data
        payload_in = dict(data)

        gate_names = (
            "citation_valid",
            "point_in_time",
            "out_of_sample",
            "cost_realistic",
            "sample_size_adequate",
            "drawdown_within_limits",
            "reproducible",
            "code_policy_ok",
        )
        # Compute ``passed`` from the supplied booleans so the caller
        # cannot leave it ambiguous. If the caller did supply an
        # override, the after-validator will reject it.
        gate_values = [bool(payload_in.get(name, False)) for name in gate_names]
        derived_passed = all(gate_values)
        if "passed" not in payload_in or payload_in["passed"] is None:
            payload_in["passed"] = derived_passed

        hash_payload = {
            "artifact_id": payload_in.get("artifact_id", ""),
            "citation_valid": payload_in.get("citation_valid", False),
            "citation_reason": payload_in.get("citation_reason", ""),
            "point_in_time": payload_in.get("point_in_time", False),
            "pit_reason": payload_in.get("pit_reason", ""),
            "out_of_sample": payload_in.get("out_of_sample", False),
            "oos_reason": payload_in.get("oos_reason", ""),
            "cost_realistic": payload_in.get("cost_realistic", False),
            "cost_reason": payload_in.get("cost_reason", ""),
            "sample_size_adequate": payload_in.get("sample_size_adequate", False),
            "sample_reason": payload_in.get("sample_reason", ""),
            "drawdown_within_limits": payload_in.get("drawdown_within_limits", False),
            "drawdown_reason": payload_in.get("drawdown_reason", ""),
            "reproducible": payload_in.get("reproducible", False),
            "repro_reason": payload_in.get("repro_reason", ""),
            "code_policy_ok": payload_in.get("code_policy_ok", False),
            "code_policy_reason": payload_in.get("code_policy_reason", ""),
            "metrics": dict(payload_in.get("metrics") or {}),
            "warnings": list(payload_in.get("warnings") or ()),
        }
        derived = _sha256_hex(hash_payload)

        supplied = payload_in.get("evaluation_id")
        if supplied not in (None, "", "0" * 64):
            if supplied != derived:
                raise ValueError(
                    "evaluation_id does not match the canonical hash of "
                    "artifact_id plus its gates; omit evaluation_id to let it "
                    "be derived from the payload"
                )
        else:
            payload_in["evaluation_id"] = derived

        return payload_in

    @model_validator(mode="after")
    def _enforce_invariants(self) -> EvaluationReport:
        # Defence-in-depth: even if the caller bypassed ``.create``
        # and managed to set ``passed=True`` by hand, the after-
        # validator must reject any mismatch.
        derived_passed = all(
            (
                self.citation_valid,
                self.point_in_time,
                self.out_of_sample,
                self.cost_realistic,
                self.sample_size_adequate,
                self.drawdown_within_limits,
                self.reproducible,
                self.code_policy_ok,
            )
        )
        if self.passed and not derived_passed:
            raise ValueError(
                "passed=True is incompatible with one or more hard-gate failures; "
                "a hard fail may only be cleared by revision, never by reviewer override"
            )
        return self

    @classmethod
    def create(
        cls,
        *,
        artifact_id: str,
        citation_valid: bool,
        citation_reason: str,
        point_in_time: bool,
        pit_reason: str,
        out_of_sample: bool,
        oos_reason: str,
        cost_realistic: bool,
        cost_reason: str,
        sample_size_adequate: bool,
        sample_reason: str,
        drawdown_within_limits: bool,
        drawdown_reason: str,
        reproducible: bool,
        repro_reason: str,
        code_policy_ok: bool,
        code_policy_reason: str,
        metrics: Mapping[str, float] | None = None,
        warnings: Iterable[str] | None = None,
    ) -> EvaluationReport:
        """Construct an EvaluationReport with ``evaluation_id`` derived.

        ``passed`` is computed by the validator; callers do not supply
        it. If all hard gates are True, ``passed`` becomes True; if any
        is False, ``passed`` stays False.
        """
        return cls(
            artifact_id=artifact_id,
            evaluation_id="0" * 64,
            citation_valid=citation_valid,
            citation_reason=citation_reason,
            point_in_time=point_in_time,
            pit_reason=pit_reason,
            out_of_sample=out_of_sample,
            oos_reason=oos_reason,
            cost_realistic=cost_realistic,
            cost_reason=cost_reason,
            sample_size_adequate=sample_size_adequate,
            sample_reason=sample_reason,
            drawdown_within_limits=drawdown_within_limits,
            drawdown_reason=drawdown_reason,
            reproducible=reproducible,
            repro_reason=repro_reason,
            code_policy_ok=code_policy_ok,
            code_policy_reason=code_policy_reason,
            metrics=dict(metrics or {}),
            warnings=tuple(warnings or ()),
        )

    def hard_failures(self) -> tuple[str, ...]:
        """Names of every hard gate that is currently False.

        Returned in a fixed order so error messages and audit logs are
        deterministic across runs.
        """
        gates: tuple[tuple[str, bool], ...] = (
            ("citation_valid", self.citation_valid),
            ("point_in_time", self.point_in_time),
            ("out_of_sample", self.out_of_sample),
            ("cost_realistic", self.cost_realistic),
            ("sample_size_adequate", self.sample_size_adequate),
            ("drawdown_within_limits", self.drawdown_within_limits),
            ("reproducible", self.reproducible),
            ("code_policy_ok", self.code_policy_ok),
        )
        return tuple(name for name, ok in gates if not ok)


# ---------------------------------------------------------------------------
# ApprovalDecision
# ---------------------------------------------------------------------------


class ApprovalDecision(BaseModel):
    """Signed, time-boxed binding of artifact + evaluation + reviewer.

    M7.1 accepts ``environment == "paper"`` only. ``"live"`` is reserved
    for M7.4 and is rejected at construction — a paper approval MUST
    NOT be promotable to live; the only way to obtain a live approval is
    a fresh decision with a different ``decision_id`` and new
    ``expires_at``. The validator also enforces that a decision whose
    ``parent_decision_id`` points at a paper approval cannot be
    constructed as live.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    decision_id: str
    artifact_id: str = Field(pattern=_SHA256_HEX)
    evaluation_id: str = Field(pattern=_SHA256_HEX)
    reviewer: str = Field(min_length=1)
    environment: _Environment
    platform: str = Field(min_length=1)
    account_alias: str = Field(min_length=1)
    limits: Mapping[str, JSONScalar] = Field(default_factory=dict)
    expires_at: datetime
    created_at: datetime
    parent_decision_id: str | None = None

    @model_validator(mode="after")
    def _enforce_invariants(self) -> ApprovalDecision:
        # 1. M7.1 is paper-only. ``live`` is explicitly reserved for M7.4
        #    and rejected at construction so that no caller path
        #    (including a future code path that forgets to check) can
        #    accidentally bypass the policy.
        if self.environment == "live":
            raise PromotionForbiddenError(
                "environment='live' is reserved for M7.4; M7.1 only accepts 'paper'"
            )

        # 2. Expiry must be in the future at construction. We use
        #    ``_now_utc`` so tests can monkeypatch the wall clock.
        now = _now_utc()
        if self.expires_at <= now:
            raise ValueError("expires_at must be in the future at construction")
        if self.created_at > now:
            raise ValueError("created_at must not be in the future")
        if self.expires_at <= self.created_at:
            raise ValueError("expires_at must be strictly after created_at")

        # 3. decision_id and parent_decision_id must be UUID4 strings.
        #    We validate the format here (rather than via Field(pattern=))
        #    so the rejection message names the offending field.
        try:
            UUID(self.decision_id, version=4)
        except (ValueError, AttributeError, TypeError) as exc:
            raise ValueError("decision_id must be a UUID4 string") from exc

        if self.parent_decision_id is not None:
            try:
                UUID(self.parent_decision_id, version=4)
            except (ValueError, AttributeError, TypeError) as exc:
                raise ValueError("parent_decision_id must be a UUID4 string") from exc

        return self


# ---------------------------------------------------------------------------
# Exception hierarchy
# ---------------------------------------------------------------------------


class ExecutionContractError(Exception):
    """Base class for every M7.1 contract violation.

    The Gateway translates these into 4xx responses and the LangGraph
    error channel; callers should catch the most specific subclass they
    can act on and re-raise anything else.
    """


class HashMismatchError(ExecutionContractError):
    """Artifact or evaluation id does not match the canonical payload.

    Raised by the Gateway when a caller submits a bundle whose declared
    id disagrees with the recomputed hash. The caller's correct action
    is to re-construct the bundle via ``.create(...)`` so the id is
    derived.
    """


class ExpiredApprovalError(ExecutionContractError):
    """The ApprovalDecision's ``expires_at`` has passed.

    The Gateway refuses to dispatch on an expired approval. The
    caller's correct action is to request a fresh approval, not to
    retry on the old one.
    """


class InsufficientCapabilityError(ExecutionContractError):
    """The actor is missing a required ``Capability`` for this operation.

    The Gateway cross-checks the actor's capability set against the
    operation it is trying to perform. Research Agent dispatches that
    need ``deploy_paper`` (or any live-mutating capability) MUST be
    rejected here, even if the actor hands the Gateway a valid
    approval.
    """


class HardGateFailedError(ExecutionContractError):
    """Caller tried to obtain an approval for a failing EvaluationReport.

    Raised by the Gateway's approval-request path when the supplied
    ``EvaluationReport.passed`` is False. The only legal recovery is to
    ``revision`` the artifact and produce a new evaluation; the caller
    must not retry, retry-with-different-fields, or ask the reviewer to
    override the gate.
    """


class PromotionForbiddenError(ExecutionContractError):
    """Paper approval was used to authorize a live operation, or vice
    versa. Raised by ``ApprovalDecision``'s constructor in M7.1 (where
    ``live`` is rejected outright) and by the Gateway when an approval
    chain is presented that would promote a paper decision to live.
    """
