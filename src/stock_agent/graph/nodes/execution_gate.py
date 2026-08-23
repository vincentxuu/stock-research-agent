"""M7.1 deterministic evaluation gate.

Consumes the ``StrategyArtifact`` emitted by the synthesis node plus the
evidence already present in ``ResearchState``, and produces an
``EvaluationReport`` by fixed rules. No LLM calls, no I/O, no
environment reads, no platform types: this node never sees an
``ApprovalDecision``, a credential, or anything from the execution
platform adapters (PLAN.md M7 — execution capability and credentials
never enter the Research Agent).

Every gate is fail-closed: when the run lacks the evidence needed to
judge a gate honestly, the gate is ``False`` with reason
``"insufficient evidence: ..."``. A hard fail can only be cleared by
revising the artifact and re-running evaluation — never by an override.
"""

from __future__ import annotations

import re

from stock_agent.execution.contracts import EvaluationReport, StrategyArtifact
from stock_agent.graph.state import ResearchState

# Hard constants — deliberately not configurable so a prompt or config
# change can never soften a gate.
MIN_OOS_TRADES = 8
MAX_DRAWDOWN_LIMIT = 0.35  # absolute drawdown cap as a positive fraction

_INSUFFICIENT = "insufficient evidence"

# Static code-policy tripwire (not a sandbox): forbidden imports/calls
# plus obviously hardcoded secret literals.
_FORBIDDEN_CODE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("import requests", re.compile(r"^\s*(import|from)\s+requests\b", re.MULTILINE)),
    ("import urllib", re.compile(r"^\s*(import|from)\s+urllib\b", re.MULTILINE)),
    ("import socket", re.compile(r"^\s*(import|from)\s+socket\b", re.MULTILINE)),
    (
        "import subprocess",
        re.compile(r"^\s*(import|from)\s+subprocess\b", re.MULTILINE),
    ),
    ("os.system", re.compile(r"\bos\.system\s*\(")),
    ("__import__", re.compile(r"__import__\s*\(")),
    ("dynamic exec/eval", re.compile(r"\b(exec|eval)\s*\(")),
)
_SECRET_LITERAL = re.compile(
    r"(api[_-]?key|secret|password|token|credential)\s*[=:]\s*['\"][^'\"]{4,}['\"]",
    re.IGNORECASE,
)


def _metadata_int(metadata: dict, key: str) -> int | None:
    """Read a non-boolean, non-negative integer from artifact metadata."""
    value = metadata.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _citation_gate(state: ResearchState) -> tuple[bool, str]:
    validation = state.report_validation
    if validation.status != "verified":
        return (
            False,
            (f"{_INSUFFICIENT}: report citation status is {validation.status!r}, not 'verified'"),
        )
    if validation.violations:
        return (
            False,
            "report citation validation reported violations: " + "; ".join(validation.violations),
        )
    return True, "report prose verified against the evidence snapshot"


def _pit_gate(state: ResearchState, metadata: dict) -> tuple[bool, str]:
    backtest = state.backtest
    if metadata.get("point_in_time") is not True or backtest is None:
        return (
            False,
            f"{_INSUFFICIENT}: no point-in-time replay metadata backed by a backtest",
        )
    if (
        not backtest.entry_rule.strip()
        or not backtest.period_start.strip()
        or not backtest.period_end.strip()
    ):
        return False, f"{_INSUFFICIENT}: backtest lacks entry rule or period bounds"
    return (
        True,
        (
            "point-in-time replay confirmed by backtest "
            f"{backtest.period_start}..{backtest.period_end}"
        ),
    )


def _oos_gate(metadata: dict) -> tuple[bool, str]:
    count = _metadata_int(metadata, "oos_n_trades")
    if count is None:
        return (
            False,
            (
                f"{_INSUFFICIENT}: no out-of-sample walk-forward trade count "
                "(artifact.metadata['oos_n_trades'])"
            ),
        )
    return True, f"out-of-sample walk-forward segment present ({count} trades)"


def _cost_gate(state: ResearchState) -> tuple[bool, str]:
    backtest = state.backtest
    if backtest is None:
        return False, f"{_INSUFFICIENT}: no backtest cost model to inspect"
    if backtest.fee_rate > 0 and backtest.tax_rate > 0:
        return (
            True,
            (
                "Taiwan fee/tax cost model applied "
                f"(fee={backtest.fee_rate}, tax={backtest.tax_rate})"
            ),
        )
    return False, "backtest did not apply the Taiwan fee/tax cost model"


def _sample_gate(metadata: dict) -> tuple[bool, str]:
    count = _metadata_int(metadata, "oos_n_trades")
    if count is None:
        return False, f"{_INSUFFICIENT}: no out-of-sample trade count to size"
    if count >= MIN_OOS_TRADES:
        return True, f"{count} OOS trades >= threshold {MIN_OOS_TRADES}"
    return False, f"only {count} OOS trades, below threshold {MIN_OOS_TRADES}"


def _drawdown_gate(state: ResearchState, metadata: dict) -> tuple[bool, str]:
    """Prefer the out-of-sample drawdown; fall back to the backtest's."""
    oos_dd = metadata.get("oos_max_drawdown")
    if isinstance(oos_dd, (int, float)) and not isinstance(oos_dd, bool):
        drawdown, source = float(oos_dd), "out-of-sample walk-forward equity"
    elif state.backtest is not None:
        drawdown, source = state.backtest.max_drawdown, "in-sample backtest equity"
    else:
        return (
            False,
            f"{_INSUFFICIENT}: no drawdown series in state or artifact metadata",
        )
    if abs(drawdown) <= MAX_DRAWDOWN_LIMIT:
        return (
            True,
            (f"max drawdown {drawdown:.2%} within limit {MAX_DRAWDOWN_LIMIT:.0%} ({source})"),
        )
    return (
        False,
        (f"max drawdown {drawdown:.2%} exceeds limit {MAX_DRAWDOWN_LIMIT:.0%} ({source})"),
    )


def _reproducible_gate(state: ResearchState, artifact: StrategyArtifact) -> tuple[bool, str]:
    recomputed = StrategyArtifact.create(
        code=artifact.code,
        language=artifact.language,
        parameters=dict(artifact.parameters),
        universe=artifact.universe,
        data_snapshot_id=artifact.data_snapshot_id,
        dependencies=dict(artifact.dependencies),
    )
    if recomputed.artifact_id != artifact.artifact_id:
        return False, "artifact hash does not recompute from its payload"
    snapshot = state.snapshot
    if snapshot is None:
        return False, f"{_INSUFFICIENT}: no validated market snapshot in state"
    if artifact.data_snapshot_id != snapshot.snapshot_id:
        return False, "artifact data_snapshot_id does not match the validated snapshot"
    return True, "artifact hash recomputes and pins the validated data snapshot"


def _code_policy_gate(artifact: StrategyArtifact) -> tuple[bool, str]:
    code = artifact.code
    if not code.strip():
        return False, "artifact code is empty"
    hits = [name for name, pattern in _FORBIDDEN_CODE_PATTERNS if pattern.search(code)]
    secret = _SECRET_LITERAL.search(code)
    if not hits and secret is None:
        return True, "static code policy scan clean"
    details = []
    if hits:
        details.append("forbidden constructs: " + ", ".join(sorted(hits)))
    if secret is not None:
        details.append("possible hardcoded secret literal")
    return False, "; ".join(details)


def evaluate_artifact(state: ResearchState) -> dict:
    """Deterministic M7.1 hard-gate evaluator. Emits ``{"evaluation": ...}``."""
    artifact = state.artifact
    if artifact is None:
        # Fail closed without crashing: nothing was compiled, so nothing
        # may proceed toward approval.
        return {"errors": ["evaluation gate skipped: no strategy artifact in state"]}

    metadata = dict(artifact.metadata)
    gates: list[tuple[str, bool, str]] = [
        ("citation_valid", *_citation_gate(state)),
        ("point_in_time", *_pit_gate(state, metadata)),
        ("out_of_sample", *_oos_gate(metadata)),
        ("cost_realistic", *_cost_gate(state)),
        ("sample_size_adequate", *_sample_gate(metadata)),
        ("drawdown_within_limits", *_drawdown_gate(state, metadata)),
        ("reproducible", *_reproducible_gate(state, artifact)),
        ("code_policy_ok", *_code_policy_gate(artifact)),
    ]
    # Warnings are part of the hashed payload, so they are finalized
    # before the report (and its evaluation_id) is derived.
    warnings = [f"hard gate failed: {name}: {reason}" for name, ok, reason in gates if not ok]

    metrics: dict[str, float] = {"min_oos_trades": float(MIN_OOS_TRADES)}
    for key in ("n_trades", "win_rate", "avg_net_return", "max_drawdown"):
        report_value = getattr(state.backtest, key, None)
        if isinstance(report_value, (int, float)) and not isinstance(report_value, bool):
            metrics[key] = float(report_value)
    oos_count = _metadata_int(metadata, "oos_n_trades")
    if oos_count is not None:
        metrics["oos_n_trades"] = float(oos_count)

    report = EvaluationReport.create(
        artifact_id=artifact.artifact_id,
        citation_valid=gates[0][1],
        citation_reason=gates[0][2],
        point_in_time=gates[1][1],
        pit_reason=gates[1][2],
        out_of_sample=gates[2][1],
        oos_reason=gates[2][2],
        cost_realistic=gates[3][1],
        cost_reason=gates[3][2],
        sample_size_adequate=gates[4][1],
        sample_reason=gates[4][2],
        drawdown_within_limits=gates[5][1],
        drawdown_reason=gates[5][2],
        reproducible=gates[6][1],
        repro_reason=gates[6][2],
        code_policy_ok=gates[7][1],
        code_policy_reason=gates[7][2],
        metrics=metrics,
        warnings=warnings,
    )
    return {"evaluation": report}
