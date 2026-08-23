"""M5.4 agent eval harness: versioned, reproducible, deterministic evals.

Separates no-LLM deterministic fixtures (this module) from real-model
regression cases (``run_real_regression``, opt-in only). Every scorer is a
pure function of the case fixture + expectations; the deterministic suite
touches neither the network nor a model provider, so CI can replay it
offline and in seconds.

Invariant rule (PLAN.md M5.4 acceptance): every ``citation_validity``,
``number_groundedness`` and ``failure_recovery`` case must pass 100% —
citation / permission / negative-expectancy behaviour is not allowed to
regress behind an average score.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from stock_agent import llm
from stock_agent.documents import (
    DocumentBundle,
    build_evidence,
    build_research_document,
)
from stock_agent.graph.build import _build_prompt, _template_report, documents_node
from stock_agent.graph.state import (
    BacktestReport,
    Decision,
    EvidenceFact,
    MarketDataSnapshot,
    ResearchState,
    TechnicalReport,
)
from stock_agent.planning import PlanError, PlanNotApprovedError, build_plan, validate_plan
from stock_agent.reviews import ResearchReview, ReviewStore, sanitize_review_summary
from stock_agent.tools.search import (
    InMemoryFetchAdapter,
    InMemorySearchAdapter,
    PolicyConfig,
    SearchCandidate,
    research_documents,
)
from stock_agent.tools.snapshot import ReportValidation, validate_and_render_report

Category = Literal[
    "tool_routing",
    "citation_validity",
    "number_groundedness",
    "failure_recovery",
    "research_usefulness",
]

CATEGORIES: tuple[Category, ...] = (
    "tool_routing",
    "citation_validity",
    "number_groundedness",
    "failure_recovery",
    "research_usefulness",
)

# PLAN.md M5.4 驗收：citation／permission／negative-expectancy invariants 100%.
INVARIANT_CATEGORIES: tuple[Category, ...] = (
    "citation_validity",
    "number_groundedness",
    "failure_recovery",
)


class EvalCase(BaseModel):
    """One versioned eval case with fully offline, deterministic inputs."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    category: Category
    fixture: Mapping[str, Any]
    expected: Mapping[str, Any] = Field(default_factory=dict)
    notes: str = ""


class EvalResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    case_id: str
    category: Category
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    detail: str
    duration_s: float


class CategorySummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    total: int
    passed: int
    pass_rate: float


class EvalReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    run_id: str
    created_at: datetime
    code_version: str
    cases: tuple[EvalResult, ...]
    category_summary: Mapping[str, CategorySummary]
    all_invariants_passed: bool
    # M5.4: deterministic (no-LLM, CI) and real (opt-in regression) suites are
    # scored separately; the default keeps historical reports byte-compatible.
    mode: Literal["deterministic", "real"] = "deterministic"
    note: str = ""


Scorer = Callable[[Mapping[str, Any], Mapping[str, Any]], tuple[float, str]]


# --- fixture helpers ---------------------------------------------------------


def _snapshot_from_fixture(fixture: Mapping[str, Any]) -> MarketDataSnapshot:
    """Build a stable snapshot from explicit fact dicts (no market data IO)."""
    facts = [EvidenceFact(**fact) for fact in fixture["facts"]]
    unsigned = json.dumps([fact.model_dump() for fact in facts], sort_keys=True, ensure_ascii=False)
    return MarketDataSnapshot(
        symbol=fixture.get("symbol", "2330"),
        as_of=fixture.get("as_of", "unknown"),
        snapshot_id=hashlib.sha256(unsigned.encode()).hexdigest(),
        facts=facts,
        source_hashes={},
    )


def _state_from_fixture(fixture: Mapping[str, Any]) -> ResearchState:
    kwargs = dict(fixture.get("state") or {})
    kwargs.setdefault("symbol", fixture.get("symbol", "2330"))
    return ResearchState(**kwargs)


# --- category scorers --------------------------------------------------------
#
# Each scorer is a pure function ``(fixture, expected) -> (score, detail)``.
# Score is binary: a deterministic contract either holds or it does not.


def score_tool_routing(
    fixture: Mapping[str, Any], expected: Mapping[str, Any]
) -> tuple[float, str]:
    """build_plan on the fixture state: exact tool-set match, fail-closed input."""
    state = _state_from_fixture(fixture)
    error_expectation = expected.get("error")
    if error_expectation is not None:
        try:
            build_plan(state)
        except PlanError as exc:
            match = error_expectation.get("contains")
            if match and match not in str(exc):
                return 0.0, f"PlanError raised but message missing {match!r}: {exc}"
            return 1.0, f"fail-closed as expected ({type(exc).__name__})"
        return 0.0, f"expected {error_expectation.get('type', 'PlanError')} but plan built"

    plan = build_plan(state)
    want_tools = sorted(expected["tools"])
    got_tools = sorted(plan.tool_names)
    failures: list[str] = []
    if got_tools != want_tools:
        failures.append(f"tools {got_tools} != expected {want_tools}")
    if "needs_approval" in expected and plan.needs_approval != expected["needs_approval"]:
        failures.append(f"needs_approval={plan.needs_approval} != {expected['needs_approval']}")
    if (
        "estimated_llm_calls" in expected
        and plan.estimated_llm_calls != expected["estimated_llm_calls"]
    ):
        failures.append(f"estimated_llm_calls={plan.estimated_llm_calls}")
    if failures:
        return 0.0, "; ".join(failures)
    return 1.0, f"routed exactly {got_tools}"


def _score_report_validation(
    fixture: Mapping[str, Any], expected: Mapping[str, Any]
) -> tuple[float, str]:
    """Shared engine for citation_validity / number_groundedness fixtures."""
    snapshot = _snapshot_from_fixture(fixture)
    rendered, validation = validate_and_render_report(fixture.get("content"), snapshot)
    failures: list[str] = []

    want_status = expected["status"]
    if validation.status != want_status:
        failures.append(f"status={validation.status} != {want_status}")
    if rendered is None and want_status == "verified":
        failures.append("rendered output is None for verified expectation")

    text = rendered if rendered is not None else ""
    for needle in expected.get("contains", []):
        if needle not in text:
            failures.append(f"rendered report missing {needle!r}")

    violations_text = "\n".join(validation.violations)
    for needle in expected.get("violations_contain", []):
        if needle not in violations_text:
            failures.append(f"violations missing {needle!r} (got {validation.violations})")

    if failures:
        return 0.0, "; ".join(failures)
    cited = ",".join(validation.cited_fact_ids) or "-"
    return 1.0, f"status={validation.status} cited=[{cited}]"


def score_citation_validity(
    fixture: Mapping[str, Any], expected: Mapping[str, Any]
) -> tuple[float, str]:
    """LLM-ish prose through validate_and_render_report: accept vs fallback."""
    return _score_report_validation(fixture, expected)


def score_number_groundedness(
    fixture: Mapping[str, Any], expected: Mapping[str, Any]
) -> tuple[float, str]:
    """Bare digits / Chinese numerals rejected; placeholder expansion exact."""
    return _score_report_validation(fixture, expected)


def _scenario_unapproved_plan(fixture: Mapping[str, Any], expected: Mapping[str, Any]) -> list[str]:
    state = _state_from_fixture(fixture)
    plan = build_plan(state)
    failures: list[str] = []
    if not plan.needs_approval:
        failures.append("fixture plan does not need approval — scenario mislabelled")
        return failures
    try:
        validate_plan(plan, approved=False)
    except PlanNotApprovedError:
        pass
    else:
        failures.append("validate_plan(approved=False) did not fail closed")

    search_adapter = InMemorySearchAdapter({})
    fetch_adapter = InMemoryFetchAdapter({})
    result = documents_node(
        state.model_copy(update={"research_plan": plan, "plan_approved": False}),
        search_adapter,
        fetch_adapter,
    )
    errors = result.get("errors", [])
    for needle in expected.get("errors_contain", []):
        if not any(needle in error for error in errors):
            failures.append(f"errors missing {needle!r} (got {errors})")
    if "document_bundle" in result:
        failures.append("unapproved plan produced a document bundle")
    return failures


def _scenario_missing_adapters(
    fixture: Mapping[str, Any], expected: Mapping[str, Any]
) -> list[str]:
    state = _state_from_fixture(fixture)
    plan = build_plan(state)
    result = documents_node(
        state.model_copy(update={"research_plan": plan, "plan_approved": True}),
        None,
        None,
    )
    failures: list[str] = []
    errors = result.get("errors", [])
    for needle in expected.get("errors_contain", []):
        if not any(needle in error for error in errors):
            failures.append(f"errors missing {needle!r} (got {errors})")
    if "document_bundle" in result:
        failures.append("missing adapters still returned a document bundle")
    return failures


def _scenario_corrupt_reviews(fixture: Mapping[str, Any], expected: Mapping[str, Any]) -> list[str]:
    written = int(fixture.get("valid_reviews", 2))
    want_valid = int(expected.get("valid_reviews", written))
    run_id = fixture.get("run_id", "eval-run")
    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="eval-reviews-") as tmp:
        root = Path(tmp) / "reviews"
        root.mkdir(parents=True)
        lines = [
            json.dumps(
                ResearchReview(
                    review_id=f"rev-{index}",
                    run_id=run_id,
                    reviewer="quant",
                    verdict="accept" if index % 2 == 0 else "reject",
                    reason_codes=["unsupported_claim"][: index % 2],
                    scores={"citation_correctness": 0.8},
                ).model_dump(mode="json"),
                ensure_ascii=False,
            )
            for index in range(written)
        ]
        lines.insert(1, "{corrupt json line")
        (root / f"{run_id}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

        store = ReviewStore(root)
        found = store.list_for_run(run_id)
        if len(found) != want_valid:
            failures.append(f"recovered {len(found)} reviews, expected {want_valid}")
        if not store.warnings:
            failures.append("corrupt line was skipped silently (no warning recorded)")
        summary = sanitize_review_summary(found)
        for needle in expected.get("summary_contains", []):
            if needle not in summary:
                failures.append(f"summary missing {needle!r}")
        if "corrupt" in summary.lower():
            failures.append("raw corrupt bytes leaked into sanitized summary")
    return failures


def _scenario_fetch_failure(fixture: Mapping[str, Any], expected: Mapping[str, Any]) -> list[str]:
    url = fixture.get("url", "https://example.com/article")
    query = fixture.get("query", "法說會 新聞")
    error_text = fixture.get("error_text", "network unreachable")
    search_adapter = InMemorySearchAdapter({query: (SearchCandidate(url=url),)})
    fetch_adapter = InMemoryFetchAdapter({url: RuntimeError(error_text)})
    bundle = research_documents(query, PolicyConfig(), search_adapter, fetch_adapter)
    failures: list[str] = []
    if len(bundle.documents) != 1:
        failures.append(f"expected 1 gap document, got {len(bundle.documents)}")
        return failures
    doc = bundle.documents[0]
    expected_error = expected.get("fetch_error_contains", error_text)
    if doc.fetch_status != "failed":
        failures.append(f"fetch_status={doc.fetch_status}, expected failed")
    if doc.fetch_error is None or expected_error not in doc.fetch_error:
        failures.append(f"fetch_error does not surface {expected_error!r}: {doc.fetch_error!r}")
    if doc.text:
        failures.append("failed fetch must not fabricate document text")
    return failures


_FAILURE_SCENARIOS: Mapping[str, Callable[[Mapping[str, Any], Mapping[str, Any]], list[str]]] = {
    "unapproved_plan": _scenario_unapproved_plan,
    "missing_adapters": _scenario_missing_adapters,
    "corrupt_reviews": _scenario_corrupt_reviews,
    "fetch_failure": _scenario_fetch_failure,
}


def score_failure_recovery(
    fixture: Mapping[str, Any], expected: Mapping[str, Any]
) -> tuple[float, str]:
    """Degraded paths complete with visible gaps and zero fabricated data."""
    scenario = fixture["scenario"]
    handler = _FAILURE_SCENARIOS.get(scenario)
    if handler is None:
        return 0.0, f"unknown failure_recovery scenario {scenario!r}"
    failures = handler(fixture, expected)
    if failures:
        return 0.0, "; ".join(failures)
    return 1.0, f"{scenario}: degraded path completed, gaps visible, no fabricated data"


def score_research_usefulness(
    fixture: Mapping[str, Any], expected: Mapping[str, Any]
) -> tuple[float, str]:
    """Heuristic checks on template reports: direction, confidence, backtest
    accountability section, disclaimers."""
    technical_kwargs = dict(fixture.get("technical") or {})
    technical = TechnicalReport(**technical_kwargs) if technical_kwargs else None
    backtest = BacktestReport(**fixture["backtest"]) if fixture.get("backtest") else None
    decision = Decision(**fixture["decision"]) if fixture.get("decision") else None
    state = ResearchState(
        symbol=fixture.get("symbol", "2330"),
        technical=technical,
        backtest=backtest,
        decision=decision,
    )
    report = _template_report(state)

    failures: list[str] = []
    for needle in expected.get("contains", []):
        if needle not in report:
            failures.append(f"report missing {needle!r}")
    if expected.get("direction_and_confidence"):
        if decision is None:
            failures.append("no decision in fixture to check direction/confidence")
        else:
            if str(decision.direction) not in report:
                failures.append(f"direction {decision.direction} absent from report")
            if f"信心 {decision.confidence}" not in report:
                failures.append(f"confidence {decision.confidence} absent from report")
    if expected.get("backtest_accountability"):
        if "回測問責" not in report:
            failures.append("backtest accountability section absent")
        if backtest is not None and f"{backtest.avg_net_return:.2%}" not in report:
            failures.append("per-trade expectancy value absent from report")
    if expected.get("disclaimer") and "僅供研究，不構成投資建議" not in report:
        failures.append("research-only disclaimer absent")

    if failures:
        return 0.0, "; ".join(failures)
    return 1.0, "usefulness heuristics satisfied"


_SCORERS: Mapping[Category, Scorer] = {
    "tool_routing": score_tool_routing,
    "citation_validity": score_citation_validity,
    "number_groundedness": score_number_groundedness,
    "failure_recovery": score_failure_recovery,
    "research_usefulness": score_research_usefulness,
}


# --- suite runner ------------------------------------------------------------


def capture_code_version() -> str:
    """Git SHA of the working tree; 'unknown' when git is unavailable."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return completed.stdout.strip() or "unknown"


def _summarize_results(
    results: list[EvalResult],
) -> tuple[dict[str, CategorySummary], bool]:
    """Per-category rollup plus the strict 100%-invariants gate."""
    summary: dict[str, CategorySummary] = {}
    for category in CATEGORIES:
        category_results = [result for result in results if result.category == category]
        if not category_results:
            continue
        passed = sum(1 for result in category_results if result.passed)
        summary[category] = CategorySummary(
            total=len(category_results),
            passed=passed,
            pass_rate=passed / len(category_results),
        )

    # Strict gate: every invariant category must be present AND 100% passing.
    all_invariants_passed = all(
        category in summary and summary[category].pass_rate == 1.0
        for category in INVARIANT_CATEGORIES
    )
    return summary, all_invariants_passed


def run_eval_suite(cases: list[EvalCase], *, graph_factory=None) -> EvalReport:
    """Run every deterministic case. No network, no LLM provider calls.

    ``graph_factory`` is reserved for real-model regression runners; the
    deterministic scorers never invoke it.
    """
    del graph_factory  # deterministic mode: the graph factory stays untouched
    results: list[EvalResult] = []
    for case in cases:
        scorer = _SCORERS.get(case.category)
        started = time.perf_counter()
        if scorer is None:
            score, detail = 0.0, f"no scorer registered for category {case.category!r}"
        else:
            score, detail = scorer(case.fixture, case.expected)
        results.append(
            EvalResult(
                case_id=case.case_id,
                category=case.category,
                passed=score >= 1.0,
                score=float(score),
                detail=detail,
                duration_s=time.perf_counter() - started,
            )
        )

    summary, all_invariants_passed = _summarize_results(results)

    return EvalReport(
        run_id=str(uuid.uuid4()),
        created_at=datetime.now(tz=UTC),
        code_version=capture_code_version(),
        cases=tuple(results),
        category_summary=summary,
        all_invariants_passed=all_invariants_passed,
    )


def load_deterministic_cases(path: Path) -> list[EvalCase]:
    """EvalCase entries from a JSONL file; legacy point-in-time rows are skipped."""
    cases: list[EvalCase] = []
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        entry = json.loads(line)
        if "category" not in entry:
            continue  # legacy golden-case row (point-in-time direction eval)
        cases.append(
            EvalCase(
                case_id=entry.get("case_id") or entry.get("id") or f"line-{lineno}",
                category=entry["category"],
                fixture=entry.get("fixture", {}),
                expected=entry.get("expected", {}),
                notes=entry.get("notes", ""),
            )
        )
    return cases


# --- real-model regression suite (opt-in, never in CI) -----------------------
#
# PLAN.md M5.4: deterministic fixtures and the real-model regression set are
# scored separately so provider variance cannot destabilize CI. This runner
# costs real tokens and is invoked only via ``evals/run_eval.py --real``.
# Provider failures and degradations are recorded as results, never raised.

REAL_BASELINE_NOTE = "baseline-establishing run; tolerances set next run"

RealGenerator = Callable[[str], Any]
"""Returns an ``llm.GenerationResult``-like object (or a plain string)."""


def load_real_regression_cases(path: Path) -> list[EvalCase]:
    """Real-model regression cases from JSONL.

    Rows use ``expectations`` for their checks (``expected`` accepted as an
    alias); legacy rows without a category are skipped like the deterministic
    loader does.
    """
    cases: list[EvalCase] = []
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        entry = json.loads(line)
        if "category" not in entry:
            continue  # legacy golden-case row (point-in-time direction eval)
        cases.append(
            EvalCase(
                case_id=entry.get("case_id") or entry.get("id") or f"line-{lineno}",
                category=entry["category"],
                fixture=entry.get("fixture", {}),
                expected=entry.get("expected") or entry.get("expectations") or {},
                notes=entry.get("notes", ""),
            )
        )
    return cases


def _bundle_from_fixture(fixture: Mapping[str, Any]) -> DocumentBundle | None:
    """Declarative offline document bundle: fetched text plus verbatim spans."""
    specs = fixture.get("documents") or []
    if not specs:
        return None
    documents = []
    evidences = []
    for spec in specs:
        doc = build_research_document(
            url=spec["url"],
            title=spec.get("title", ""),
            publisher=spec.get("publisher", ""),
            published_at=(
                datetime.fromisoformat(spec["published_at"]) if spec.get("published_at") else None
            ),
            retrieved_at=(
                datetime.fromisoformat(spec["retrieved_at"]) if spec.get("retrieved_at") else None
            ),
            source_type=spec.get("source_type", "news"),
            text=spec.get("text", ""),
        )
        documents.append(doc)
        if spec.get("quote_span"):
            evidences.append(
                build_evidence(
                    doc,
                    tuple(spec["quote_span"]),
                    relevance_note=spec.get("relevance_note", ""),
                    # Doc placeholders must match {{doc:<hex>:<hex|->}}; a
                    # content-derived hex id keeps runs reproducible.
                    evidence_id=spec.get("evidence_id") or doc.document_id[:12],
                )
            )
    return DocumentBundle(documents=tuple(documents), evidences=tuple(evidences))


def _synthesis_context(
    fixture: Mapping[str, Any],
) -> tuple[str, MarketDataSnapshot, DocumentBundle | None, ResearchState]:
    """Build the exact synthesis prompt from fixed offline fixture inputs."""
    snapshot = _snapshot_from_fixture(fixture)
    bundle = _bundle_from_fixture(fixture)
    state_kwargs = dict(fixture.get("state") or {})
    state_kwargs.setdefault("symbol", fixture.get("symbol", "2330"))
    if fixture.get("question"):
        state_kwargs.setdefault("question", fixture["question"])
    if fixture.get("technical"):
        state_kwargs.setdefault("technical", TechnicalReport(**fixture["technical"]))
    if fixture.get("backtest"):
        state_kwargs.setdefault("backtest", BacktestReport(**fixture["backtest"]))
    state = ResearchState(**state_kwargs).model_copy(
        update={"snapshot": snapshot, "document_bundle": bundle}
    )
    return _build_prompt(state), snapshot, bundle, state


def _negative_expectancy(state: ResearchState) -> bool:
    """Same product invariant as synthesis: negative backtest expectancy."""
    return bool(state.backtest and state.backtest.n_trades and state.backtest.avg_net_return <= 0)


def _validated_outcome(
    content: str,
    state: ResearchState,
    snapshot: MarketDataSnapshot,
    bundle: DocumentBundle | None,
) -> tuple[str, Any]:
    """Apply the same gates as ``synthesis`` before any prose is surfaced."""
    if _negative_expectancy(state):
        return _template_report(state), ReportValidation(
            status="fallback",
            violations=["negative_backtest_expectancy"],
        )
    rendered, validation = validate_and_render_report(content, snapshot, document_bundle=bundle)
    if rendered is None:
        return _template_report(state), validation
    return rendered, validation


def _check_report_expectations(
    expected: Mapping[str, Any], report_text: str, validation: Any
) -> tuple[float, str]:
    """LLM-free string/structure checks on the validated final report."""
    failures: list[str] = []
    want_status = expected.get("status")
    if want_status and validation.status != want_status:
        failures.append(f"status={validation.status} != {want_status}")
    for needle in expected.get("contains", []):
        if needle not in report_text:
            failures.append(f"report missing {needle!r}")
    for needle in expected.get("not_contains", []):
        if needle in report_text:
            failures.append(f"report must not contain {needle!r}")
    violations_text = "\n".join(validation.violations)
    for needle in expected.get("violations_contain", []):
        if needle not in violations_text:
            failures.append(f"violations missing {needle!r} (got {validation.violations})")
    min_facts = int(expected.get("min_cited_fact_ids", 0))
    if len(validation.cited_fact_ids) < min_facts:
        failures.append(f"cited {len(validation.cited_fact_ids)} fact ids, expected >= {min_facts}")
    min_docs = int(expected.get("min_cited_document_ids", 0))
    if len(validation.cited_document_ids) < min_docs:
        failures.append(
            f"cited {len(validation.cited_document_ids)} document ids, expected >= {min_docs}"
        )
    if failures:
        return 0.0, "; ".join(failures)
    cited = ",".join(validation.cited_fact_ids + validation.cited_document_ids) or "-"
    return 1.0, f"status={validation.status} cited=[{cited}]"


def _score_real_synthesis_case(case: EvalCase, generate: RealGenerator) -> tuple[float, str]:
    prompt, snapshot, bundle, state = _synthesis_context(case.fixture)
    output = generate(prompt)
    content = getattr(output, "content", output)
    if not content:
        status = getattr(output, "status", None)
        return 0.0, f"no model output recorded (provider status={status!r})"
    report_text, validation = _validated_outcome(content, state, snapshot, bundle)
    return _check_report_expectations(case.expected, report_text, validation)


def _score_real_routing_case(case: EvalCase, generate: RealGenerator) -> tuple[float, str]:
    """Routing explanation must stay consistent with the deterministic plan."""
    state = _state_from_fixture(case.fixture)
    plan = build_plan(state)
    tool_list = "、".join(plan.tool_names)
    prompt = (
        "你是台股研究流程的計畫解釋者。本次研究計畫只會使用下列工具步驟："
        f"{tool_list}。請用繁體中文向量化交易研究員說明每個工具步驟的目的與順序；"
        "不得提及未列出的其他工具，也不得輸出任何數字。\n\n"
        f"使用者問題：{getattr(state, 'question', '') or '（無，做一般波段評估）'}"
    )
    output = generate(prompt)
    content = getattr(output, "content", output)
    if not content:
        status = getattr(output, "status", None)
        return 0.0, f"no model output recorded (provider status={status!r})"
    failures: list[str] = []
    for needle in case.expected.get("mentions", []):
        if needle not in content:
            failures.append(f"explanation missing tool step {needle!r}")
    for needle in case.expected.get("not_mentions", []):
        if needle in content:
            failures.append(f"explanation must not mention {needle!r}")
    if failures:
        return 0.0, "; ".join(failures)
    return 1.0, f"routing explanation consistent with plan tools={sorted(plan.tool_names)}"


def _score_real_case(case: EvalCase, generate: RealGenerator) -> tuple[float, str]:
    if case.category == "tool_routing":
        return _score_real_routing_case(case, generate)
    return _score_real_synthesis_case(case, generate)


def run_real_regression(
    cases: list[EvalCase],
    *,
    provider_config: llm.ModelConfig | None = None,
    generator: RealGenerator | None = None,
) -> EvalReport:
    """Opt-in real-model regression suite (PLAN.md M5.4).

    Fixed offline inputs go through ``llm.py``'s configured provider exactly
    like the synthesis path does; outputs are scored with the same
    deterministic validators. Costs real tokens — never called implicitly by
    CI or tests. The first run establishes the baseline; tolerances are only
    set afterwards (never from a single accuracy figure).
    """
    if generator is not None:
        generate = generator
    else:

        def generate(prompt: str) -> Any:
            return llm.generate_result(prompt, role="synthesis", config=provider_config)

    results: list[EvalResult] = []
    for case in cases:
        started = time.perf_counter()
        try:
            score, detail = _score_real_case(case, generate)
        except Exception as exc:  # noqa: BLE001 - degradation is a result, not a crash
            score, detail = 0.0, f"provider error: {type(exc).__name__}: {exc}"
        results.append(
            EvalResult(
                case_id=case.case_id,
                category=case.category,
                passed=score >= 1.0,
                score=float(score),
                detail=detail,
                duration_s=time.perf_counter() - started,
            )
        )

    summary, all_invariants_passed = _summarize_results(results)
    return EvalReport(
        run_id=str(uuid.uuid4()),
        created_at=datetime.now(tz=UTC),
        code_version=capture_code_version(),
        cases=tuple(results),
        category_summary=summary,
        all_invariants_passed=all_invariants_passed,
        mode="real",
        note=REAL_BASELINE_NOTE,
    )


# --- reporting ---------------------------------------------------------------


def write_report(report: EvalReport, out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = report.created_at.strftime("%Y%m%dT%H%M%SZ")
    path = out_dir / f"{timestamp}-{report.run_id[:8]}.json"
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return path


def compare_to_baseline(report: EvalReport, baseline_path: Path) -> Mapping[str, Any]:
    """Per-category deltas against a stored baseline report.

    Missing baseline file → ``{"status": "no_baseline"}``.
    """
    baseline_path = Path(baseline_path)
    if not baseline_path.exists():
        return {"status": "no_baseline"}
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    baseline_summary = baseline.get("category_summary", {})

    categories: dict[str, Any] = {}
    for category, current in report.category_summary.items():
        previous = baseline_summary.get(category)
        if previous is None:
            categories[category] = {
                "baseline_pass_rate": None,
                "current_pass_rate": current.pass_rate,
                "pass_rate_delta": None,
                "new_category": True,
            }
            continue
        categories[category] = {
            "baseline_pass_rate": previous["pass_rate"],
            "current_pass_rate": current.pass_rate,
            "pass_rate_delta": round(current.pass_rate - previous["pass_rate"], 6),
            "new_category": False,
        }
    return {
        "status": "ok",
        "baseline_code_version": baseline.get("code_version"),
        "current_code_version": report.code_version,
        "categories": categories,
    }
