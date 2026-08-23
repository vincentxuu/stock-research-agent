"""Deterministic evidence snapshots and strict report rendering.

The LLM may select and discuss evidence, but it never owns numeric rendering.
Every number in accepted prose must enter through an exact ``{{fact.id}}``
placeholder backed by this module's hash-addressed scalar manifest.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable
from typing import Any

import pandas as pd

from stock_agent.documents import DocumentBundle, verify_evidence
from stock_agent.graph.state import (
    EvidenceFact,
    MarketDataSnapshot,
    ReportValidation,
    ResearchState,
)
from stock_agent.tools.chips import build_chips_facts
from stock_agent.tools.events import build_event_facts

_PLACEHOLDER = re.compile(r"\{\{([a-z][a-z0-9_]*(?:\.[a-z0-9_]+)+)\}\}")
_DOC_PLACEHOLDER = re.compile(r"\{\{doc:([0-9a-f]{16,64}):([0-9a-f-]+)\}\}")
_ARABIC_DIGIT = re.compile(r"\d")
_CHINESE_NUMBER = "零〇一二兩三四五六七八九十百千萬億兆"
_CHINESE_QUANTITY_PATTERNS = (
    re.compile(rf"百分之[{_CHINESE_NUMBER}]+"),
    re.compile(rf"[{_CHINESE_NUMBER}]+分之[{_CHINESE_NUMBER}]+"),
    re.compile(rf"第[{_CHINESE_NUMBER}]+"),
    re.compile(rf"[{_CHINESE_NUMBER}]+(?:年|季|月|週|日|天|筆|則|股|元|點|成|倍|趴|%|人|次)"),
    re.compile(rf"[{_CHINESE_NUMBER}]+大(?:法人|理由|因素|指標)"),
)


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode()).hexdigest()


def _display(value: str | int | float | bool, unit: str | None) -> str:  # noqa: PYI041
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, float):
        if unit == "percent":
            return f"{value:.2%}"
        if unit == "price":
            return f"{value:.2f}"
        if unit == "shares":
            return f"{value:+,.0f} 股"
        return f"{value:.4g}"
    if isinstance(value, int):
        suffix = {"sessions": " 個交易日", "posts": " 則", "trades": " 筆"}.get(unit, "")
        return f"{value:,}{suffix}"
    return value


def _dataframe_payload(frame: pd.DataFrame) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    for index, row in frame.sort_index().iterrows():
        values: dict[str, Any] = {"date": pd.Timestamp(index).isoformat()}
        for column in sorted(str(column) for column in frame.columns):
            value = row[column]
            if pd.isna(value):
                values[column] = None
                continue
            scalar = value.item() if hasattr(value, "item") else value
            if isinstance(scalar, float) and not math.isfinite(scalar):
                raise ValueError("market data contains a non-finite value")
            values[column] = scalar
        payload.append(values)
    return payload


def build_market_data_snapshot(
    state: ResearchState, market_data: pd.DataFrame | None = None
) -> MarketDataSnapshot:
    """Build a stable scalar manifest, excluding every untrusted/free-text field."""

    facts: list[EvidenceFact] = []

    def add(
        fact_id: str,
        category: str,
        source_field: str,
        value: str | int | float | bool | None,  # noqa: PYI041
        unit: str | None = None,
    ) -> None:
        if value is None:
            return
        facts.append(
            EvidenceFact(
                id=fact_id,
                category=category,
                source_field=source_field,
                value=value,
                unit=unit,
                display=_display(value, unit),
            )
        )

    technical = state.technical
    if technical:
        add("technical.close", "technical", "technical.close", technical.close, "price")
        add(
            "technical.total_score",
            "technical",
            "technical.total_score",
            technical.total_score,
            "points",
        )
        add(
            "technical.max_score",
            "technical",
            "technical.max_score",
            technical.max_score,
            "points",
        )
        add("technical.stance", "technical", "technical.stance", technical.stance)
        for index, signal in enumerate(technical.signals):
            prefix = f"technical.signals.{index}"
            add(f"{prefix}.triggered", "technical", f"{prefix}.triggered", signal.triggered)
            add(f"{prefix}.score", "technical", f"{prefix}.score", signal.score, "points")

    sentiment = state.sentiment
    if sentiment:
        add("sentiment.n_posts", "sentiment", "sentiment.n_posts", sentiment.n_posts, "posts")
        add("sentiment.positive", "sentiment", "sentiment.positive", sentiment.positive, "posts")
        add("sentiment.negative", "sentiment", "sentiment.negative", sentiment.negative, "posts")
        add("sentiment.neutral", "sentiment", "sentiment.neutral", sentiment.neutral, "posts")
        add("sentiment.score", "sentiment", "sentiment.score", sentiment.score)
        add("sentiment.method", "sentiment", "sentiment.method", sentiment.method)

    fundamental = state.fundamental
    if fundamental:
        add(
            "fundamental.revenue_month",
            "fundamental",
            "fundamental.revenue_month",
            fundamental.revenue_month,
        )
        add(
            "fundamental.revenue_yoy",
            "fundamental",
            "fundamental.revenue_yoy",
            fundamental.revenue_yoy,
            "percent",
        )
        add(
            "fundamental.inst_net_buy_20d",
            "fundamental",
            "fundamental.inst_net_buy_20d",
            fundamental.inst_net_buy_20d,
            "shares",
        )
        add(
            "fundamental.inst_trend",
            "fundamental",
            "fundamental.inst_trend",
            fundamental.inst_trend,
        )

    # M4: chips/events scalars join the canonical snapshot so report prose can
    # cite them through fact IDs like any other analyst output.
    if state.chips is not None:
        facts.extend(build_chips_facts(state.chips))
    if state.events is not None:
        facts.extend(build_event_facts(state.events))

    backtest = state.backtest
    if backtest:
        for name in ("period_start", "period_end"):
            add(f"backtest.{name}", "backtest", f"backtest.{name}", getattr(backtest, name))
        add("backtest.hold_days", "backtest", "backtest.hold_days", backtest.hold_days, "sessions")
        add("backtest.n_trades", "backtest", "backtest.n_trades", backtest.n_trades, "trades")
        for name in ("win_rate", "avg_net_return", "total_return", "max_drawdown"):
            add(
                f"backtest.{name}",
                "backtest",
                f"backtest.{name}",
                getattr(backtest, name),
                "percent",
            )
        for name in ("fee_rate", "tax_rate"):
            add(
                f"backtest.{name}",
                "backtest",
                f"backtest.{name}",
                getattr(backtest, name),
                "percent",
            )

    reflection = state.reflection
    if reflection:
        add(
            "reflection.horizon_sessions",
            "reflection",
            "reflection.horizon_sessions",
            reflection.horizon_sessions,
            "sessions",
        )
        add(
            "reflection.matured_decisions",
            "reflection",
            "reflection.matured_decisions",
            reflection.matured_decisions,
        )
        for index, item in enumerate(reflection.reflections):
            prefix = f"reflection.items.{index}"
            for name in ("decision_as_of", "direction", "entry_date", "exit_date"):
                add(
                    f"{prefix}.{name}",
                    "reflection",
                    f"reflections.{index}.{name}",
                    getattr(item, name),
                )
            add(
                f"{prefix}.horizon_sessions",
                "reflection",
                f"reflections.{index}.horizon_sessions",
                item.horizon_sessions,
                "sessions",
            )
            for name in ("realized_net_return", "benchmark_net_return", "alpha"):
                add(
                    f"{prefix}.{name}",
                    "reflection",
                    f"reflections.{index}.{name}",
                    getattr(item, name),
                    "percent",
                )
            for name in ("realized_outcome", "alpha_outcome", "absolute_correct", "alpha_correct"):
                add(
                    f"{prefix}.{name}",
                    "reflection",
                    f"reflections.{index}.{name}",
                    getattr(item, name),
                )

    decision = state.decision
    if decision:
        for name in ("as_of", "direction"):
            add(f"decision.{name}", "decision", f"decision.{name}", getattr(decision, name))
        add(
            "decision.confidence", "decision", "decision.confidence", decision.confidence, "percent"
        )
        add(
            "decision.technical_score",
            "decision",
            "decision.technical_score",
            decision.technical_score,
            "points",
        )
        for name in ("backtest_win_rate", "backtest_expectancy"):
            add(
                f"decision.{name}",
                "decision",
                f"decision.{name}",
                getattr(decision, name),
                "percent",
            )
        plan = decision.price_plan
        if plan:
            for name in ("policy_id", "status", "signal_date", "entry_rule"):
                add(
                    f"price_plan.{name}",
                    "price_plan",
                    f"decision.price_plan.{name}",
                    getattr(plan, name),
                )
            for name in ("reference_price", "atr_14", "stop_loss", "target_price"):
                add(
                    f"price_plan.{name}",
                    "price_plan",
                    f"decision.price_plan.{name}",
                    getattr(plan, name),
                    "price",
                )
            add(
                "price_plan.risk_reward_ratio",
                "price_plan",
                "decision.price_plan.risk_reward_ratio",
                plan.risk_reward_ratio,
                "ratio",
            )

    market_payload: list[dict[str, Any]] | None = None
    if market_data is not None and not market_data.empty:
        market_payload = _dataframe_payload(market_data)
        last = market_data.sort_index().iloc[-1]
        for name in ("open", "high", "low", "close", "volume"):
            if name in last:
                unit = "shares" if name == "volume" else "price"
                add(
                    f"market.{name}",
                    "market",
                    f"market_data.latest.{name}",
                    float(last[name]),
                    unit,
                )

    facts.sort(key=lambda fact: fact.id)
    categories: dict[str, list[dict[str, Any]]] = {}
    for fact in facts:
        categories.setdefault(fact.category, []).append(fact.model_dump())
    source_hashes = {category: _sha256(items) for category, items in sorted(categories.items())}
    if market_payload is not None:
        source_hashes["market_data"] = _sha256(market_payload)

    if decision:
        as_of = decision.as_of
    elif market_data is not None and not market_data.empty:
        as_of = pd.Timestamp(market_data.sort_index().index[-1]).date().isoformat()
    elif backtest:
        as_of = backtest.period_end
    else:
        as_of = "unknown"

    unsigned = {
        "schema_version": 1,
        "symbol": state.symbol,
        "as_of": as_of,
        "facts": [fact.model_dump() for fact in facts],
        "source_hashes": source_hashes,
    }
    return MarketDataSnapshot(snapshot_id=_sha256(unsigned), **unsigned)


def render_evidence_manifest(snapshot: MarketDataSnapshot) -> str:
    """Render the only placeholders and values an LLM is allowed to cite."""

    lines = [
        f"snapshot_id={snapshot.snapshot_id}",
        "數字只能使用下列完整 placeholder；不可自行輸入或改寫數字：",
    ]
    lines.extend(f"- {{{{{fact.id}}}}} = {fact.display}" for fact in snapshot.facts)
    return "\n".join(lines)


def render_document_manifest(bundle: DocumentBundle) -> str:
    """Render the only document citations an LLM is allowed to use.

    Failed documents are never citable — the gap stays visible instead of
    being filled in by the model.
    """
    docs_by_id = {doc.document_id: doc for doc in bundle.documents}
    lines = ["文件引用只能使用下列完整 placeholder；quote 必須逐字來自文件："]
    for evidence in bundle.evidences:
        doc = docs_by_id.get(evidence.document_id)
        if doc is None or doc.fetch_status != "ok":
            continue
        published = doc.published_at.strftime("%Y-%m-%d") if doc.published_at else "日期未知"
        citation = f"{{{{doc:{evidence.document_id}:{evidence.evidence_id}}}}}"
        lines.append(f"- {citation} — {doc.publisher or doc.url} {published}「{evidence.quote}」")
    return "\n".join(lines)


def _document_evidence_index(
    bundle: DocumentBundle | None,
) -> dict[tuple[str, str], tuple[Any, Any]]:
    """Map (document_id, evidence_id) to (evidence, document).

    Evidences whose document is absent from the bundle resolve to nothing:
    citing them is an unknown citation, same as a fabricated fact id.
    """
    if bundle is None:
        return {}
    docs_by_id = {doc.document_id: doc for doc in bundle.documents}
    return {
        (evidence.document_id, evidence.evidence_id): (
            evidence,
            docs_by_id[evidence.document_id],
        )
        for evidence in bundle.evidences
        if evidence.document_id in docs_by_id
    }


def _chinese_quantity_matches(content: str) -> Iterable[str]:
    for pattern in _CHINESE_QUANTITY_PATTERNS:
        yield from (match.group() for match in pattern.finditer(content))


def validate_and_render_report(
    content: str | None,
    snapshot: MarketDataSnapshot,
    document_bundle: DocumentBundle | None = None,
) -> tuple[str | None, ReportValidation]:
    """Validate LLM prose and atomically expand verified evidence placeholders."""

    if not content or not content.strip():
        return None, ReportValidation(status="fallback", violations=["empty report"])

    facts = {fact.id: fact for fact in snapshot.facts}
    cited = _PLACEHOLDER.findall(content)
    cited_docs = _DOC_PLACEHOLDER.findall(content)
    doc_index = _document_evidence_index(document_bundle)
    violations: list[str] = []
    unknown = sorted(set(cited) - facts.keys())
    unresolved_docs = [(did, eid) for did, eid in cited_docs if (did, eid) not in doc_index]
    unknown += sorted(f"doc:{did}:{eid}" for did, eid in unresolved_docs)
    if unknown:
        violations.append("unknown evidence IDs: " + ", ".join(unknown))

    # Tamper check: the quote must still equal the fetched text at the span.
    tampered = [
        (did, eid)
        for did, eid in cited_docs
        if (did, eid) in doc_index and not verify_evidence(*doc_index[(did, eid)])
    ]
    if tampered:
        violations.append("document evidence quote mismatch")

    # Doc placeholders are scrubbed before numeric scans: quote content is
    # verbatim fetched text expanded from the document itself, so the model
    # cannot fabricate numbers by citing it.
    scrubbed = _PLACEHOLDER.sub("EVIDENCE", _DOC_PLACEHOLDER.sub("EVIDENCE", content))
    if "{{" in scrubbed or "}}" in scrubbed:
        violations.append("malformed evidence placeholder")
    if _ARABIC_DIGIT.search(scrubbed):
        violations.append("bare Arabic digit outside evidence placeholder")
    quantities = sorted(set(_chinese_quantity_matches(scrubbed)))
    if quantities:
        violations.append("Chinese quantity outside evidence placeholder: " + ", ".join(quantities))

    cited_unique = list(dict.fromkeys(cited))
    cited_doc_unique = list(dict.fromkeys(cited_docs))
    if violations:
        return None, ReportValidation(
            status="fallback",
            cited_fact_ids=cited_unique,
            cited_document_ids=[f"{did}:{eid}" for did, eid in cited_doc_unique],
            violations=violations,
        )

    def _expand_doc(match: re.Match[str]) -> str:
        did, eid = match.groups()
        evidence, doc = doc_index[(did, eid)]
        published = doc.published_at.strftime("%Y-%m-%d") if doc.published_at else "日期未知"
        source = doc.publisher or doc.url
        return f"「{evidence.quote}」({source}, {published}) [doc:{did}:{eid}]"

    rendered = _DOC_PLACEHOLDER.sub(_expand_doc, content)
    rendered = _PLACEHOLDER.sub(
        lambda match: f"{facts[match.group(1)].display} [{match.group(1)}]",
        rendered,
    )
    return rendered, ReportValidation(
        status="verified",
        cited_fact_ids=cited_unique,
        cited_document_ids=[f"{did}:{eid}" for did, eid in cited_doc_unique],
    )
