"""HTTP interface for running the stock research graph without writing artifacts."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ValidationError, field_validator

from stock_agent import __version__, llm
from stock_agent.config import load_project_env
from stock_agent.documents import DocumentBundle
from stock_agent.execution.contracts import EvaluationReport, StrategyArtifact
from stock_agent.graph.build import build_graph
from stock_agent.graph.state import (
    BacktestReport,
    ChipsReport,
    Decision,
    EventReport,
    FundamentalReport,
    LLMCall,
    MarketDataSnapshot,
    ReflectionReport,
    ReportValidation,
    ResearchState,
    SentimentReport,
    TechnicalReport,
)
from stock_agent.observability import export_review_scores
from stock_agent.planning import EVIDENCE_KINDS, PlanError, PlanStore, build_plan
from stock_agent.reviews import (
    ResearchReview,
    ReviewStore,
    create_revision_run,
    sanitize_review_summary,
)

REVIEW_STORE_DIR = Path("runs") / "reviews"
PLAN_STORE_PATH = Path("runs") / "plans.jsonl"
RUNS_DIR = Path("runs")


def _plan_store() -> PlanStore:
    return PlanStore(PLAN_STORE_PATH)


class ResearchRequest(BaseModel):
    """A single Taiwan-equity research request."""

    symbol: str = Field(min_length=1, max_length=16, examples=["2330"])
    question: str = Field(default="", max_length=2_000)
    universe: tuple[str, ...] = Field(
        default_factory=tuple, description="可選：限制研究範圍的代號集合"
    )
    as_of: str | None = Field(default=None, description="研究基準日 ISO 8601，預設為今日")
    horizon_sessions: int | None = Field(
        default=None, ge=1, le=252, description="預期觀察期（交易日）"
    )
    constraints: tuple[str, ...] = Field(
        default_factory=tuple, description="額外約束，如 no_short / max_drawdown_5pct"
    )
    analyst_model: str | None = Field(default=None, min_length=1, max_length=200)
    synthesis_model: str | None = Field(default=None, min_length=1, max_length=200)
    # --- M5.1 research request & execution-plan contract ---
    objective: str | None = Field(default=None, max_length=2_000)
    required_evidence: tuple[str, ...] = Field(default=())
    max_cost: float | None = Field(default=None, gt=0)
    approve_plan: bool = False

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("symbol must not be blank")
        return value

    @field_validator("required_evidence")
    @classmethod
    def validate_evidence_kinds(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        unknown = sorted(set(value) - set(EVIDENCE_KINDS))
        if unknown:
            raise ValueError(
                f"unknown required_evidence {unknown}; valid kinds: {', '.join(EVIDENCE_KINDS)}"
            )
        return value


class ModelSelection(BaseModel):
    analyst_model: str
    synthesis_model: str


class PlanSummary(BaseModel):
    """M5.1: execution-plan summary echoed back with the research result."""

    plan_id: str
    objective: str
    steps: list[dict[str, Any]]
    estimated_llm_calls: int
    cost_budget_usd: float
    degradation: str
    created_at: datetime
    approved: bool


class ResearchResponse(BaseModel):
    symbol: str
    report: str
    decision: Decision | None = None
    technical: TechnicalReport | None = None
    sentiment: SentimentReport | None = None
    fundamental: FundamentalReport | None = None
    chips: ChipsReport | None = None
    events: EventReport | None = None
    document_bundle: DocumentBundle | None = None
    backtest: BacktestReport | None = None
    reflection: ReflectionReport | None = None
    snapshot: MarketDataSnapshot | None = None
    report_validation: ReportValidation | None = None
    artifact: StrategyArtifact | None = None
    evaluation: EvaluationReport | None = None
    errors: list[str] = Field(default_factory=list)
    llm_config: ModelSelection
    llm_calls: list[LLMCall]
    plan: PlanSummary | None = None


class PlanCreate(BaseModel):
    """M5.1 phase 1: draft an execution plan without running anything."""

    objective: str = Field(min_length=1, max_length=2_000)
    required_evidence: tuple[str, ...] = Field(default_factory=tuple)
    max_cost: float | None = Field(default=None, gt=0)

    @field_validator("required_evidence")
    @classmethod
    def validate_evidence_kinds(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        unknown = sorted(set(value) - set(EVIDENCE_KINDS))
        if unknown:
            raise ValueError(
                f"unknown required_evidence {unknown}; valid kinds: {', '.join(EVIDENCE_KINDS)}"
            )
        return value


class ExecutePlanRequest(BaseModel):
    """M5.1 phase 2 body. The plan carries the objective; the caller supplies
    only the ticker to research. Posting to /research/{plan_id}/execute IS the
    plan approval — no separate approve flag exists on this path."""

    symbol: str = Field(min_length=1, max_length=16, examples=["2330"])

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("symbol must not be blank")
        return value


class ExecutePlanResponse(ResearchResponse):
    """Existing /research result shape plus two-phase bookkeeping (M5.1)."""

    plan_id: str
    over_budget: bool = False


class ReviewCreate(BaseModel):
    """Payload for a human review of a persisted research run."""

    reviewer: str = Field(min_length=1, max_length=200)
    verdict: Literal["accept", "revise", "reject"]
    reason_codes: list[str] = Field(default_factory=list)
    comment: str = Field(default="", max_length=8_000)
    invalid_fact_ids: list[str] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    next_action: str | None = None
    parent_run_id: str | None = Field(default=None, min_length=1)
    scores: dict[str, float] = Field(default_factory=dict)


def _review_store() -> ReviewStore:
    return ReviewStore(REVIEW_STORE_DIR)


def _load_run_artifact(run_id: str) -> dict[str, Any] | None:
    """Load a CLI-written run artifact from RUNS_DIR by filename stem."""
    for path in sorted(RUNS_DIR.glob("*.json")):
        if path.stem == run_id:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return None
            return payload if isinstance(payload, dict) else None
    return None


app = FastAPI(
    title="Stock Research Agent API",
    description="Backtest-accountable research for Taiwan equities.",
    version=__version__,
)


@app.get("/health")
def health() -> dict[str, str]:
    """Return liveness without calling market-data or model providers."""
    return {"status": "ok", "version": __version__}


def _plan_summary(result: dict[str, Any], *, approved: bool) -> PlanSummary | None:
    """Echo the graph's execution plan; absent when planning failed closed."""
    plan = result.get("research_plan")
    if plan is None:
        return None
    return PlanSummary(
        plan_id=plan.plan_id,
        objective=plan.objective,
        steps=[step.model_dump() for step in plan.steps],
        estimated_llm_calls=plan.estimated_llm_calls,
        cost_budget_usd=plan.cost_budget_usd,
        degradation=plan.degradation,
        created_at=plan.created_at,
        approved=approved,
    )


@app.post("/research", response_model=ResearchResponse)
def research(request: ResearchRequest) -> ResearchResponse:
    """Run the graph and return its structured result without persisting a decision log."""
    load_project_env()
    env_config = llm.ModelConfig.from_env()
    model_config = llm.ModelConfig(
        analyst_model=request.analyst_model or env_config.analyst_model,
        synthesis_model=request.synthesis_model or env_config.synthesis_model,
    )
    graph = build_graph(model_config)
    result = graph.invoke(
        ResearchState(
            symbol=request.symbol,
            question=request.question,
            request_objective=request.objective,
            required_evidence=request.required_evidence,
            max_cost_usd=request.max_cost,
            plan_approved=request.approve_plan,
        )
    )
    return ResearchResponse(
        symbol=request.symbol,
        report=result.get("report", ""),
        decision=result.get("decision"),
        technical=result.get("technical"),
        sentiment=result.get("sentiment"),
        fundamental=result.get("fundamental"),
        chips=result.get("chips"),
        events=result.get("events"),
        document_bundle=result.get("document_bundle"),
        backtest=result.get("backtest"),
        reflection=result.get("reflection"),
        snapshot=result.get("snapshot"),
        report_validation=result.get("report_validation"),
        artifact=result.get("artifact"),
        evaluation=result.get("evaluation"),
        errors=result.get("errors", []),
        llm_config=ModelSelection(
            analyst_model=model_config.analyst_model,
            synthesis_model=model_config.synthesis_model,
        ),
        llm_calls=result.get("llm_calls", []),
        plan=_plan_summary(result, approved=request.approve_plan),
    )


@app.post("/research/{run_id}/reviews", status_code=201)
def create_review(run_id: str, request: ReviewCreate) -> dict[str, Any]:
    """Append a human review for a run; the original run artifact is never modified."""
    load_project_env()
    try:
        review = ResearchReview(run_id=run_id, **request.model_dump())
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    try:
        stored = _review_store().append(review)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    langfuse_result = export_review_scores(None, stored)
    return {"review": stored.model_dump(mode="json"), "langfuse": langfuse_result}


@app.get("/research/{run_id}/reviews")
def list_reviews(run_id: str) -> dict[str, Any]:
    """List reviews in a run's lineage plus a sanitized aggregate summary."""
    try:
        found = _review_store().list_for_run(run_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "reviews": [review.model_dump(mode="json") for review in found],
        "summary": sanitize_review_summary(found),
    }


@app.post("/plans", status_code=201)
def create_plan(request: PlanCreate) -> dict[str, Any]:
    """M5.1 phase 1: build a deterministic plan on a synthetic minimal state
    and persist it; nothing executes and no external call is made."""
    try:
        plan = build_plan(
            ResearchState(
                symbol="",
                question=request.objective,
                request_objective=request.objective,
                required_evidence=request.required_evidence,
                max_cost_usd=request.max_cost,
            )
        )
    except PlanError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _plan_store().append(plan)
    return {
        "plan_id": plan.plan_id,
        "steps": [step.model_dump() for step in plan.steps],
        "requires_approval": plan.needs_approval,
        "cost_budget": plan.cost_budget_usd,
    }


@app.get("/plans/{plan_id}")
def get_plan(plan_id: str) -> dict[str, Any]:
    """Return a stored plan (M5.1 phase 1 artifact)."""
    try:
        plan = _plan_store().get(plan_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"unknown plan_id: {plan_id}") from exc
    return {"plan": plan.model_dump(mode="json"), "requires_approval": plan.needs_approval}


@app.post("/research/{plan_id}/execute", response_model=ExecutePlanResponse)
def execute_plan(plan_id: str, request: ExecutePlanRequest) -> ExecutePlanResponse:
    """M5.1 phase 2: run the SAME graph as /research with the stored plan
    injected pre-approved — the explicit execute call IS the approval.
    Overspending the plan's cost budget never fails the run; it is reported."""
    load_project_env()
    try:
        plan = _plan_store().get(plan_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"unknown plan_id: {plan_id}") from exc
    env_config = llm.ModelConfig.from_env()
    model_config = llm.ModelConfig(
        analyst_model=env_config.analyst_model,
        synthesis_model=env_config.synthesis_model,
    )
    graph = build_graph(model_config)
    result = graph.invoke(
        ResearchState(
            symbol=request.symbol,
            question=plan.objective,
            request_objective=plan.objective,
            required_evidence=tuple(
                dict.fromkeys(step.evidence_kind for step in plan.steps if step.evidence_kind)
            ),
            max_cost_usd=plan.cost_budget_usd,
            plan_approved=True,
            research_plan=plan,
        )
    )
    actual_cost = sum(call.cost_usd or 0.0 for call in result.get("llm_calls", []))
    return ExecutePlanResponse(
        symbol=request.symbol,
        report=result.get("report", ""),
        decision=result.get("decision"),
        technical=result.get("technical"),
        sentiment=result.get("sentiment"),
        fundamental=result.get("fundamental"),
        chips=result.get("chips"),
        events=result.get("events"),
        document_bundle=result.get("document_bundle"),
        backtest=result.get("backtest"),
        reflection=result.get("reflection"),
        snapshot=result.get("snapshot"),
        report_validation=result.get("report_validation"),
        artifact=result.get("artifact"),
        evaluation=result.get("evaluation"),
        errors=result.get("errors", []),
        llm_config=ModelSelection(
            analyst_model=model_config.analyst_model,
            synthesis_model=model_config.synthesis_model,
        ),
        llm_calls=result.get("llm_calls", []),
        plan=_plan_summary(result, approved=True),
        plan_id=plan.plan_id,
        over_budget=actual_cost > plan.cost_budget_usd,
    )


@app.post("/research/{run_id}/revisions", status_code=201)
def create_revision(run_id: str) -> dict[str, Any]:
    """M5.3: branch a fresh revision run off the latest 'revise' verdict.
    The parent run artifact is never modified; lineage links the two."""
    try:
        reviews = _review_store().list_for_run(run_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    revise_reviews = [
        review for review in reviews if review.verdict == "revise" and review.run_id == run_id
    ]
    if not revise_reviews:
        raise HTTPException(
            status_code=404,
            detail=f"no 'revise' review found for run {run_id}",
        )
    review = revise_reviews[-1]
    parent_payload = _load_run_artifact(run_id)
    if parent_payload is None:
        raise HTTPException(
            status_code=404,
            detail=(
                f"run artifact for {run_id} not found under '{RUNS_DIR}'; "
                "a revision needs the parent run JSON written by the CLI"
            ),
        )
    record = create_revision_run(
        {**parent_payload, "run_id": run_id},
        review,
        runs_dir=RUNS_DIR,
    )
    return {
        "new_run_id": record["run_id"],
        "parent_run_id": run_id,
        "review_id": review.review_id,
    }
