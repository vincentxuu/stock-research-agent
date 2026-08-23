"""M7.1 execution contracts: immutability, hash semantics, validation rules."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from pydantic import ValidationError

from stock_agent.execution.contracts import (
    RESEARCH_AGENT_CAPABILITIES,
    ApprovalDecision,
    EvaluationReport,
    PromotionForbiddenError,
    StrategyArtifact,
)

SNAPSHOT = "c" * 64


def _artifact(**overrides) -> StrategyArtifact:
    defaults: dict = {
        "code": "def alpha(df):\n    return df\n",
        "universe": ["2330", "0050"],
        "data_snapshot_id": SNAPSHOT,
        "dependencies": {"pandas": "2.2"},
    }
    defaults.update(overrides)
    return StrategyArtifact.create(**defaults)


def _gates() -> dict:
    return {
        "citation_valid": True,
        "citation_reason": "",
        "point_in_time": True,
        "pit_reason": "",
        "out_of_sample": True,
        "oos_reason": "",
        "cost_realistic": True,
        "cost_reason": "",
        "sample_size_adequate": True,
        "sample_reason": "",
        "drawdown_within_limits": True,
        "drawdown_reason": "",
        "reproducible": True,
        "repro_reason": "",
        "code_policy_ok": True,
        "code_policy_reason": "",
    }


def _report(artifact: StrategyArtifact, **gate_overrides) -> EvaluationReport:
    payload = _gates()
    payload.update(gate_overrides)
    return EvaluationReport.create(artifact_id=artifact.artifact_id, **payload)


def _decision(
    artifact: StrategyArtifact,
    report: EvaluationReport,
    *,
    environment: str = "paper",
    parent_decision_id: str | None = None,
    expires_at: datetime | None = None,
    created_at: datetime | None = None,
    naive: bool = False,
) -> ApprovalDecision:
    now = datetime.now(UTC)
    created = created_at if created_at is not None else now
    expires = expires_at if expires_at is not None else created + timedelta(hours=1)
    if naive:
        created = created.replace(tzinfo=None)
        expires = expires.replace(tzinfo=None)
    return ApprovalDecision(
        decision_id=str(uuid4()),
        artifact_id=artifact.artifact_id,
        evaluation_id=report.evaluation_id,
        reviewer="quant-owner",
        environment=environment,  # type: ignore[arg-type]
        platform="quantconnect_paper",
        account_alias="paper-alias-1",
        expires_at=expires,
        created_at=created,
        parent_decision_id=parent_decision_id,
    )


# ---------------------------------------------------------------------------
# StrategyArtifact
# ---------------------------------------------------------------------------


class TestStrategyArtifact:
    def test_create_derives_stable_64hex_id(self):
        artifact = _artifact()
        assert len(artifact.artifact_id) == 64
        int(artifact.artifact_id, 16)  # hex digest
        assert artifact.artifact_id == _artifact().artifact_id

    def test_universe_ordering_does_not_change_hash(self):
        a = _artifact(universe=["2330", "0050"])
        b = _artifact(universe=["0050", "2330"])
        assert a.artifact_id == b.artifact_id
        assert a.universe == ("0050", "2330")

    def test_dependency_form_and_ordering_do_not_change_hash(self):
        # sequence-form dependencies go through direct construction; a
        # "0"*64 placeholder id is recomputed by the before-validator.

        def _direct(universe, deps):
            return StrategyArtifact(
                artifact_id="0" * 64,
                code="x",
                universe=universe,
                data_snapshot_id=SNAPSHOT,
                dependencies=deps,
            )

        seq = _direct(["0050", "2330"], [("numpy", "1.0"), ("pandas", "2.2")])
        mapping = _direct(["2330", "0050"], {"pandas": "2.2", "numpy": "1.0"})
        assert seq.artifact_id == mapping.artifact_id
        assert seq.dependencies == (("numpy", "1.0"), ("pandas", "2.2"))

    def test_any_field_change_produces_new_id(self):
        base = _artifact()
        replacements = [
            {"code": "def other(df):\n    return df\n"},
            {"language": "python"},  # same value must NOT change the id
            {"parameters": {"fast": 5}},
            {"universe": ["2330", "0050", "2317"]},
            {"data_snapshot_id": "d" * 64},
            {"dependencies": {"pandas": "2.3"}},
        ]
        for patch in replacements:
            changed = base.with_field_replaced(**patch)
            if patch == {"language": "python"}:
                assert changed.artifact_id == base.artifact_id
            else:
                assert changed.artifact_id != base.artifact_id
        # original untouched (frozen content addressing)
        assert base.universe == ("0050", "2330")

    def test_model_is_frozen(self):
        artifact = _artifact()
        with pytest.raises(ValidationError):
            artifact.code = "mutated"

    @pytest.mark.parametrize("symbol", ["", "   ", "\t\n"])
    def test_empty_or_whitespace_symbol_raises(self, symbol):
        with pytest.raises((ValidationError, ValueError), match="non-empty"):
            _artifact(universe=["2330", symbol])

    def test_non_string_symbol_raises(self):
        with pytest.raises((ValidationError, ValueError), match="strings"):
            _artifact(universe=["2330", 2330])

    def test_duplicate_dependency_name_raises(self):
        # create() only accepts a Mapping (no duplicate keys possible),
        # so exercise the duplicate rule via direct construction.
        with pytest.raises((ValidationError, ValueError), match="[Dd]uplicate"):
            StrategyArtifact(
                artifact_id="0" * 64,
                code="x",
                data_snapshot_id=SNAPSHOT,
                dependencies=[("pandas", "2.2"), ("pandas", "2.3")],
            )

    def test_mismatched_supplied_artifact_id_raises(self):
        with pytest.raises((ValidationError, ValueError), match="does not match"):
            StrategyArtifact(
                artifact_id="a" * 64,
                code="x",
                data_snapshot_id=SNAPSHOT,
            )


# ---------------------------------------------------------------------------
# EvaluationReport
# ---------------------------------------------------------------------------


class TestEvaluationReport:
    def test_all_gates_pass_yields_passed_true(self):
        artifact = _artifact()
        report = _report(artifact)
        assert report.passed is True
        assert report.hard_failures() == ()

    @pytest.mark.parametrize("gate", [g for g in _gates() if not g.endswith("_reason")])
    def test_each_gate_fail_forces_passed_false(self, gate):
        artifact = _artifact()
        report = _report(artifact, **{gate: False})
        assert report.passed is False
        assert report.hard_failures() == (gate,)

    def test_caller_cannot_override_passed_true(self):
        artifact = _artifact()
        payload = {**_gates(), "out_of_sample": False}
        with pytest.raises(ValidationError, match="revision"):
            EvaluationReport(
                artifact_id=artifact.artifact_id,
                # "0"*64 is the derived-id placeholder; the validator
                # replaces it so the hash check passes and the
                # after-validator's passed-override rule is what fires.
                evaluation_id="0" * 64,
                passed=True,
                **payload,
            )

    def test_hard_failures_order_is_fixed(self):
        artifact = _artifact()
        report = _report(
            artifact,
            citation_valid=False,
            reproducible=False,
            code_policy_ok=False,
        )
        assert report.hard_failures() == (
            "citation_valid",
            "reproducible",
            "code_policy_ok",
        )

    def test_warnings_change_evaluation_id_but_not_passed(self):
        artifact = _artifact()
        plain = _report(artifact)
        decorated = EvaluationReport.create(
            artifact_id=artifact.artifact_id,
            warnings=("late fills possible",),
            **_gates(),
        )
        assert plain.evaluation_id != decorated.evaluation_id
        assert decorated.passed is True

    def test_evaluation_id_binds_artifact(self):
        a = _artifact(code="A")
        b = _artifact(code="B")
        ra = _report(a)
        rb = _report(b)
        assert ra.evaluation_id != rb.evaluation_id
        # replaying ra's id while claiming artifact b is rejected
        payload = {**_gates(), "evaluation_id": ra.evaluation_id}
        with pytest.raises(ValidationError, match="does not match"):
            EvaluationReport(artifact_id=b.artifact_id, **payload)

    def test_missing_artifact_id_is_rejected(self):
        with pytest.raises((TypeError, ValidationError)):
            EvaluationReport.create(**_gates())


# ---------------------------------------------------------------------------
# ApprovalDecision
# ---------------------------------------------------------------------------


class TestApprovalDecision:
    def _bound(self):
        artifact = _artifact()
        return artifact, _report(artifact)

    def test_valid_paper_decision_constructs(self):
        artifact, report = self._bound()
        decision = _decision(artifact, report)
        assert decision.environment == "paper"
        assert decision.expires_at > decision.created_at

    def test_live_environment_is_rejected(self):
        artifact, report = self._bound()
        with pytest.raises(PromotionForbiddenError):
            _decision(artifact, report, environment="live")

    def test_live_with_parent_is_still_rejected(self):
        # paper→live promotion chain is impossible even via parent linkage
        artifact, report = self._bound()
        with pytest.raises(PromotionForbiddenError):
            _decision(artifact, report, environment="live", parent_decision_id=str(uuid4()))

    def test_expired_at_construction_is_rejected(self):
        artifact, report = self._bound()
        past = datetime.now(UTC) - timedelta(minutes=1)
        with pytest.raises((ValidationError, ValueError)):
            _decision(artifact, report, expires_at=past)

    def test_expiry_not_strictly_after_created_at_is_rejected(self):
        artifact, report = self._bound()
        at = datetime.now(UTC) + timedelta(hours=1)
        with pytest.raises((ValidationError, ValueError)):
            _decision(artifact, report, expires_at=at, created_at=at)

    def test_future_created_at_is_rejected(self):
        artifact, report = self._bound()
        future = datetime.now(UTC) + timedelta(hours=1)
        with pytest.raises((ValidationError, ValueError)):
            _decision(artifact, report, created_at=future)

    def test_naive_datetimes_are_rejected(self):
        # actual behavior: comparing offset-naive datetimes against the
        # module's aware clock raises TypeError
        artifact, report = self._bound()
        with pytest.raises(TypeError):
            _decision(artifact, report, naive=True)


# ---------------------------------------------------------------------------
# Capabilities
# ---------------------------------------------------------------------------


def test_research_agent_capabilities_are_exactly_compile_backtest_read():
    assert RESEARCH_AGENT_CAPABILITIES == frozenset({"compile", "backtest", "read"})
    assert "deploy_paper" not in RESEARCH_AGENT_CAPABILITIES
