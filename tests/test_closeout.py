"""Closeout tests for PLAN.md M5 leftovers.

M5.1: two-phase plan/execute API (/plans, /research/{plan_id}/execute).
M5.3: revision auto-creates a new run with lineage.
"""

import asyncio
import hashlib
import json

import httpx
import pytest

from stock_agent import api
from stock_agent.execution.contracts import EvaluationReport, StrategyArtifact
from stock_agent.graph.state import LLMCall, ResearchState
from stock_agent.planning import PlanStore, build_plan
from stock_agent.reviews import ResearchReview, ReviewStore, create_revision_run


def post(path: str, payload: dict | None = None) -> httpx.Response:
    async def request() -> httpx.Response:
        transport = httpx.ASGITransport(app=api.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post(path, json=payload)

    return asyncio.run(request())


def get(path: str) -> httpx.Response:
    async def request() -> httpx.Response:
        transport = httpx.ASGITransport(app=api.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.get(path)

    return asyncio.run(request())


class FakeGraph:
    """Same isolation pattern as tests/test_api.py: no LLM, capture state."""

    def __init__(self) -> None:
        self.state = None

    def invoke(self, state):
        self.state = state
        return {
            "report": "# 研究快報",
            "decision": None,
            "errors": [],
            # Real graph: the planning node echoes the (injected) plan back.
            "research_plan": state.research_plan,
            # M4 analysts + M5.2 bundle + M7.1 contract chain round-trip
            # through the response models.
            "chips": None,
            "events": None,
            "document_bundle": None,
            "artifact": _artifact(),
            "evaluation": _evaluation(_artifact(), passed=True),
            "llm_calls": [
                LLMCall(
                    role="synthesis",
                    purpose="research_synthesis",
                    provider="claude_cli",
                    model="deep-request",
                )
            ],
        }


def _artifact() -> StrategyArtifact:
    return StrategyArtifact.create(
        code='PARAMETERS = {"entry_rule": "score>=25", "hold_days": 20}\n',
        parameters={"hold_days": 20},
        universe=("2330",),
        data_snapshot_id=hashlib.sha256(b"closeout-snapshot").hexdigest(),
        metadata={"point_in_time": True, "oos_n_trades": 12},
    )


def _evaluation(artifact: StrategyArtifact, *, passed: bool) -> EvaluationReport:
    gates = {
        "citation_valid": "citation_reason",
        "point_in_time": "pit_reason",
        "out_of_sample": "oos_reason",
        "cost_realistic": "cost_reason",
        "sample_size_adequate": "sample_reason",
        "drawdown_within_limits": "drawdown_reason",
        "reproducible": "repro_reason",
        "code_policy_ok": "code_policy_reason",
    }
    kwargs: dict[str, object] = {}
    for gate, reason_field in gates.items():
        kwargs[gate] = passed
        kwargs[reason_field] = "ok" if passed else "insufficient evidence"
    return EvaluationReport.create(
        artifact_id=artifact.artifact_id,
        metrics={"n_trades": 12.0},
        warnings=(),
        **kwargs,
    )


@pytest.fixture
def stores(monkeypatch, tmp_path):
    """Redirect every on-disk store the API touches into tmp_path."""
    monkeypatch.setattr(api, "PLAN_STORE_PATH", tmp_path / "runs" / "plans.jsonl")
    monkeypatch.setattr(api, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(api, "REVIEW_STORE_DIR", tmp_path / "runs" / "reviews")
    return tmp_path


# --- PlanStore ---------------------------------------------------------------


def test_plan_store_round_trip_and_corrupt_line_skipped(tmp_path):
    path = tmp_path / "plans.jsonl"
    store = PlanStore(path)
    plan = build_plan(ResearchState(symbol="", question="波段評估"))
    store.append(plan)
    with path.open("a", encoding="utf-8") as handle:
        handle.write("{not json\n")

    reread = PlanStore(path)
    assert reread.get(plan.plan_id).plan_id == plan.plan_id
    assert len(reread.warnings) == 1
    with pytest.raises(KeyError):
        reread.get("missing-plan-id")


# --- M5.1 phase 1: /plans ----------------------------------------------------


def test_post_plans_persists_and_summarizes(stores):
    body = _draft_plan({"objective": "2330 波段評估", "max_cost": 0.5})
    assert body["requires_approval"] is False  # pure market-data steps
    assert body["cost_budget"] == 0.5
    tool_names = {step["tool_name"] for step in body["steps"]}
    assert {"market_data", "indicators", "backtest"} <= tool_names

    stored = api._plan_store().get(body["plan_id"])
    assert stored.objective == "2330 波段評估"
    assert stored.cost_budget_usd == 0.5

    fetched = get(f"/plans/{body['plan_id']}")
    assert fetched.status_code == 200
    assert fetched.json()["plan"]["plan_id"] == body["plan_id"]


def test_post_plans_unknown_evidence_kind_is_422(stores):
    response = post("/plans", {"objective": "x", "required_evidence": ["astrology"]})
    assert response.status_code == 422
    assert "required_evidence" in response.text


def test_get_unknown_plan_is_404(stores):
    assert get("/plans/no-such-plan").status_code == 404


# --- M5.1 phase 2: /research/{plan_id}/execute -------------------------------


def test_execute_injects_stored_plan_approved(stores, monkeypatch):
    drafted = _draft_plan(
        {
            "objective": "2330 波段評估",
            "max_cost": 0.5,
            "required_evidence": ["sentiment"],
        }
    )
    captured = {}

    def fake_build_graph(config):
        captured["config"] = config
        return fake_graph

    fake_graph = FakeGraph()
    monkeypatch.setattr(api, "build_graph", fake_build_graph)

    response = post(
        f"/research/{drafted['plan_id']}/execute",
        {"symbol": " 2330 "},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    # Same graph path / response shape as /research plus two-phase bookkeeping.
    assert body["symbol"] == "2330"
    assert body["report"] == "# 研究快報"
    assert body["llm_config"]["analyst_model"] == captured["config"].analyst_model
    assert body["llm_config"]["synthesis_model"] == captured["config"].synthesis_model
    assert body["plan_id"] == drafted["plan_id"]
    assert body["over_budget"] is False
    assert body["plan"]["approved"] is True
    # M4 analysts + M5.2 bundle + M7.1 contract chain round-trip through the
    # response: the quant needs the 8-gate verdict to decide on dispatch.
    artifact = _artifact()
    assert body["artifact"]["artifact_id"] == artifact.artifact_id
    assert body["evaluation"]["passed"] is True
    assert body["evaluation"]["artifact_id"] == artifact.artifact_id
    assert body["chips"] is None and body["events"] is None
    assert body["document_bundle"] is None
    assert body["plan"]["plan_id"] == drafted["plan_id"]
    # The exact stored plan was injected, pre-approved, into the graph state.
    state = fake_graph.state
    assert state.research_plan.plan_id == drafted["plan_id"]
    assert state.plan_approved is True
    assert "sentiment" in state.required_evidence
    assert state.max_cost_usd == 0.5


def test_execute_reports_over_budget_without_failing(stores, monkeypatch):
    drafted = _draft_plan({"objective": "2330 波段評估", "max_cost": 0.01})

    class SpendthriftGraph(FakeGraph):
        def invoke(self, state):
            result = super().invoke(state)
            result["llm_calls"] = [
                LLMCall(
                    role="synthesis",
                    purpose="research_synthesis",
                    model="deep-request",
                    cost_usd=9.99,
                )
            ]
            return result

    monkeypatch.setattr(api, "build_graph", lambda config: SpendthriftGraph())
    response = post(f"/research/{drafted['plan_id']}/execute", {"symbol": "2330"})
    assert response.status_code == 200
    assert response.json()["over_budget"] is True


def test_execute_unknown_plan_is_404(stores, monkeypatch):
    monkeypatch.setattr(
        api,
        "build_graph",
        lambda config: (_ for _ in ()).throw(AssertionError("graph must not run")),
    )
    response = post("/research/no-such-plan/execute", {"symbol": "2330"})
    assert response.status_code == 404


# --- M5.3: revision lineage ---------------------------------------------------


def _draft_plan(payload: dict) -> dict:
    response = post("/plans", payload)
    assert response.status_code == 201, response.text
    return response.json()


def _parent_payload(run_id: str) -> dict:
    return {
        "schema_version": 3,
        "report": "舊報告",
        "decision": {"direction": "watch"},
        "market_data_snapshot": {"symbol": "2330"},
        "evaluation": {"passed": True},
    } | {"run_id": run_id}


def _revise_review(run_id: str) -> ResearchReview:
    return ResearchReview(
        run_id=run_id,
        reviewer="quant",
        verdict="revise",
        reason_codes=["unsupported_claim"],
    )


def test_create_revision_run_rejects_wrong_verdict():
    review = ResearchReview(run_id="run-a", reviewer="quant", verdict="accept")
    with pytest.raises(ValueError, match="revise"):
        create_revision_run(_parent_payload("run-a"), review)


def test_create_revision_run_rejects_mismatched_run_id():
    review = _revise_review("run-b")
    with pytest.raises(ValueError, match="run-b"):
        create_revision_run(_parent_payload("run-a"), review)


def test_create_revision_run_sets_lineage_and_clears_outputs(tmp_path):
    review = _revise_review("run-a")
    record = create_revision_run(_parent_payload("run-a"), review, runs_dir=tmp_path / "runs")

    assert record["run_id"].startswith("run-a-r")
    assert record["revision_of"] == "run-a"
    assert record["parent_run_id"] == "run-a"
    assert record["review_id"] == review.review_id
    assert record["report"] is None
    assert record["decision"] is None
    assert record["evaluation"] is None
    # Request context survives so the fresh research run is seeded, not blank.
    assert record["market_data_snapshot"] == {"symbol": "2330"}
    # Parent artifact untouched; revision persisted as its own JSON.
    assert not (tmp_path / "runs" / "run-a.json").exists()
    written = json.loads(
        (tmp_path / "runs" / f"{record['run_id']}.json").read_text(encoding="utf-8")
    )
    assert written == record


def test_create_revision_run_increments_suffix(tmp_path):
    review = _revise_review("run-a-r1")
    first = create_revision_run(_parent_payload("run-a-r1"), review, runs_dir=tmp_path / "runs")
    assert first["run_id"] == "run-a-r1-r2"

    second_review = _revise_review(first["run_id"])
    second = create_revision_run(dict(first), second_review, runs_dir=tmp_path / "runs")
    assert second["run_id"] == "run-a-r1-r2-r3"


def test_create_revision_run_requires_parent_run_id():
    review = _revise_review("run-a")
    with pytest.raises(ValueError, match="run_id"):
        create_revision_run({"schema_version": 3}, review)


def test_revisions_endpoint_404_without_revise_review(stores):
    response = post("/research/run-a/revisions")
    assert response.status_code == 404
    assert "revise" in response.text


def test_revisions_endpoint_404_when_artifact_missing_on_disk(stores):
    store = ReviewStore(stores / "runs" / "reviews")
    store.append(_revise_review("run-a"))
    response = post("/research/run-a/revisions")
    assert response.status_code == 404
    assert "artifact" in response.text


def test_revisions_endpoint_creates_lineaged_run(stores):
    run_id = "run-a"
    (stores / "runs").mkdir(parents=True)
    (stores / "runs" / f"{run_id}.json").write_text(
        json.dumps(_parent_payload(run_id), ensure_ascii=False), encoding="utf-8"
    )
    review = _revise_review(run_id)
    ReviewStore(stores / "runs" / "reviews").append(review)

    response = post(f"/research/{run_id}/revisions")

    assert response.status_code == 201, response.text
    body = response.json()
    assert body["parent_run_id"] == run_id
    assert body["review_id"] == review.review_id
    new_record = json.loads(
        (stores / "runs" / f"{body['new_run_id']}.json").read_text(encoding="utf-8")
    )
    assert new_record["revision_of"] == run_id
    assert new_record["report"] is None
