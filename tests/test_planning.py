"""M5.1 planning contract: routing, fail-closed validation, CLI and API wiring."""

from __future__ import annotations

import asyncio

import httpx
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from stock_agent import api as api_module
from stock_agent import cli as cli_module
from stock_agent.graph.state import ResearchState
from stock_agent.planning import (
    BudgetExceededError,
    PlanError,
    PlanNotApprovedError,
    ResearchPlan,
    ToolSpec,
    build_plan,
    validate_plan,
)

runner = CliRunner()


def _state(**kwargs) -> ResearchState:
    return ResearchState(symbol="2330", **kwargs)


# --- deterministic routing --------------------------------------------------


def test_plain_technical_question_routes_exactly_three_local_steps():
    plan = build_plan(_state(question="現在適合波段進場嗎？"))

    assert plan.tool_names == ("market_data", "indicators", "backtest")
    assert all(step.reason for step in plan.steps)
    assert plan.steps[0].data_period == "2y"
    # 純本地 read-only 工具不需要核准，也不包含輿情／基本面。
    assert plan.needs_approval is False
    assert "sentiment" not in plan.tool_names
    assert "fundamental" not in plan.tool_names
    assert plan.estimated_llm_calls == 1  # synthesis only


def test_same_request_builds_identical_routing():
    first = build_plan(_state(question="為什麼最近爆量？"))
    second = build_plan(_state(question="為什麼最近爆量？"))

    assert first.tool_names == second.tool_names
    assert [step.reason for step in first.steps] == [step.reason for step in second.steps]
    # plan_id is per-plan unique, routing is deterministic.
    assert first.plan_id != second.plan_id


def test_event_question_adds_document_search_and_requires_approval():
    plan = build_plan(_state(question="2330 最近法說會說了什麼？"))

    assert "document_search" in plan.tool_names
    assert plan.needs_approval is True


def test_required_documents_evidence_adds_document_search():
    plan = build_plan(_state(required_evidence=("documents",)))

    assert "document_search" in plan.tool_names


def test_sentiment_and_fundamental_only_when_explicitly_required():
    default = build_plan(_state())
    sentiment = build_plan(_state(required_evidence=("sentiment",)))
    fundamental = build_plan(_state(required_evidence=("fundamental",)))

    assert "sentiment" not in default.tool_names and "fundamental" not in default.tool_names
    assert "sentiment" in sentiment.tool_names
    assert sentiment.estimated_llm_calls == 2  # synthesis + LLM classification
    assert "fundamental" in fundamental.tool_names


def test_unknown_required_evidence_fails_closed_listing_valid_kinds():
    with pytest.raises(PlanError, match="bogus") as excinfo:
        build_plan(_state(required_evidence=("bogus",)))
    assert "documents" in str(excinfo.value)
    assert "document_search" in str(excinfo.value)


def test_plan_step_rejects_unregistered_tool():
    with pytest.raises(ValidationError, match="unknown tool"):
        ResearchPlan(
            objective="x",
            steps=({"tool_name": "teleport", "reason": "why not"},),
            estimated_llm_calls=0,
            cost_budget_usd=1.0,
        )


def test_max_cost_becomes_budget():
    assert build_plan(_state(max_cost_usd=0.25)).cost_budget_usd == 0.25
    assert build_plan(_state()).cost_budget_usd > 0


# --- fail-closed validation -------------------------------------------------


def test_validate_plan_rejects_unapproved_external_plan():
    plan = build_plan(_state(question="法說會說了什麼？", required_evidence=("documents",)))

    with pytest.raises(PlanNotApprovedError):
        validate_plan(plan, approved=False)
    validate_plan(plan, approved=True)  # does not raise


def test_validate_plan_allows_unapproved_local_only_plan():
    plan = build_plan(_state())

    validate_plan(plan, approved=False)


def test_validate_plan_rejects_over_budget_llm_usage():
    plan = build_plan(_state())

    with pytest.raises(BudgetExceededError):
        validate_plan(plan, approved=False, actual_llm_calls=2)
    validate_plan(plan, approved=False, actual_llm_calls=1)


def test_tool_spec_is_frozen():
    spec = ToolSpec(name="x", input_schema_hint="()")
    with pytest.raises(ValidationError):
        spec.name = "y"


# --- CLI wiring -------------------------------------------------------------


class FakeGraph:
    def __init__(self) -> None:
        self.states: list[ResearchState] = []

    def invoke(self, state):
        self.states.append(state)
        return {"report": "# 測試報告", "errors": [], "decision": None}


def _patch_graph(monkeypatch) -> FakeGraph:
    fake = FakeGraph()
    monkeypatch.setattr(cli_module, "build_graph", lambda config: fake)
    return fake


def test_cli_unapproved_high_cost_plan_prints_plan_and_exits_non_zero(monkeypatch):
    fake = _patch_graph(monkeypatch)

    result = runner.invoke(
        cli_module.app, ["research", "2330", "--question", "最近法說會說了什麼？"]
    )

    assert result.exit_code == 3
    assert "--approve-plan" in result.output
    assert "document_search" in result.output  # the plan itself is printed
    assert fake.states == []  # nothing executed


def test_cli_approve_plan_flag_runs_normally(monkeypatch):
    fake = _patch_graph(monkeypatch)

    result = runner.invoke(
        cli_module.app,
        ["research", "2330", "--question", "最近法說會說了什麼？", "--approve-plan"],
    )

    assert result.exit_code == 0, result.output
    assert len(fake.states) == 1
    state = fake.states[0]
    assert state.plan_approved is True
    assert state.research_plan is not None
    assert "document_search" in state.research_plan.tool_names


def test_cli_technical_question_does_not_need_approval_flag(monkeypatch):
    fake = _patch_graph(monkeypatch)

    result = runner.invoke(cli_module.app, ["research", "2330", "--question", "現在適合進場嗎？"])

    assert result.exit_code == 0, result.output
    assert fake.states[0].plan_approved is False


def test_cli_unknown_evidence_kind_fails_closed(monkeypatch):
    fake = _patch_graph(monkeypatch)

    result = runner.invoke(
        cli_module.app,
        ["research", "2330", "--require-evidence", "bogus"],
    )

    assert result.exit_code == 2
    assert "fail closed" in result.output
    assert fake.states == []


def test_cli_request_contract_passthrough(monkeypatch):
    fake = _patch_graph(monkeypatch)

    result = runner.invoke(
        cli_module.app,
        [
            "research",
            "2330",
            "--objective",
            "評估除權息前布局",
            "--require-evidence",
            "fundamental",
            "--max-cost",
            "0.5",
        ],
    )

    assert result.exit_code == 0, result.output
    state = fake.states[0]
    assert state.request_objective == "評估除權息前布局"
    assert state.required_evidence == ("fundamental",)
    assert state.max_cost_usd == 0.5
    assert state.research_plan.objective == "評估除權息前布局"


# --- API wiring -------------------------------------------------------------


class FakeApiGraph:
    def __init__(self, plan: ResearchPlan | None) -> None:
        self.plan = plan
        self.state: ResearchState | None = None

    def invoke(self, state):
        self.state = state
        return {
            "report": "# 報告",
            "errors": [],
            "research_plan": self.plan,
        }


def post(path: str, payload: dict) -> httpx.Response:
    async def request() -> httpx.Response:
        transport = httpx.ASGITransport(app=api_module.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post(path, json=payload)

    return asyncio.run(request())


def test_api_passes_request_contract_and_returns_plan_summary(monkeypatch):
    plan = build_plan(
        _state(question="法說會？", required_evidence=("documents",), max_cost_usd=0.75)
    )
    fake = FakeApiGraph(plan)
    monkeypatch.setattr(api_module, "build_graph", lambda config: fake)

    response = post(
        "/research",
        {
            "symbol": "2330",
            "question": "法說會？",
            "required_evidence": ["documents"],
            "max_cost": 0.75,
            "approve_plan": True,
        },
    )

    assert response.status_code == 200
    body = response.json()
    # approve_plan passthrough reached graph state.
    assert fake.state.plan_approved is True
    assert fake.state.request_objective is None  # objective not provided in request
    assert fake.state.required_evidence == ("documents",)
    assert fake.state.max_cost_usd == 0.75
    # response contains a plan summary.
    assert body["plan"]["plan_id"] == plan.plan_id
    assert body["plan"]["approved"] is True
    assert any(step["tool_name"] == "document_search" for step in body["plan"]["steps"])
    assert body["plan"]["cost_budget_usd"] == 0.75


def test_api_without_approval_still_degrades_inside_graph_gate(monkeypatch):
    plan = build_plan(_state(question="法說會？"))
    fake = FakeApiGraph(plan)
    captured: dict = {}

    def fake_build(config):
        captured["config"] = config
        return fake

    monkeypatch.setattr(api_module, "build_graph", fake_build)
    response = post("/research", {"symbol": "2330", "question": "法說會？"})

    assert response.status_code == 200
    assert response.json()["plan"]["approved"] is False
    assert fake.state.plan_approved is False


def test_api_rejects_unknown_evidence_kind_before_graph_runs(monkeypatch):
    monkeypatch.setattr(
        api_module,
        "build_graph",
        lambda config: (_ for _ in ()).throw(AssertionError("graph must not run")),
    )
    response = post("/research", {"symbol": "2330", "required_evidence": ["bogus"]})

    assert response.status_code == 422
