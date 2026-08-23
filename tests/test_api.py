import asyncio

import httpx

from stock_agent import api
from stock_agent.graph.state import (
    Decision,
    EvidenceFact,
    LLMCall,
    MarketDataSnapshot,
    ReportValidation,
)


def _decision() -> Decision:
    return Decision(
        symbol="2330",
        as_of="2026-08-22",
        direction="watch",
        confidence=0.4,
        technical_score=10,
        key_reasons=["測試訊號"],
        counterpoint="測試反方論點",
    )


class FakeGraph:
    def __init__(self) -> None:
        self.state = None

    def invoke(self, state):
        self.state = state
        return {
            "report": "# 2330 研究快報\n\n> 僅供研究，不構成投資建議。",
            "decision": _decision(),
            "snapshot": MarketDataSnapshot(
                symbol="2330",
                as_of="2026-08-22",
                snapshot_id="a" * 64,
                facts=[
                    EvidenceFact(
                        id="decision.confidence",
                        category="decision",
                        source_field="decision.confidence",
                        value=0.4,
                        unit="percent",
                        display="40.00%",
                    )
                ],
                source_hashes={"decision": "b" * 64},
            ),
            "report_validation": ReportValidation(
                status="verified",
                cited_fact_ids=["decision.confidence"],
            ),
            "errors": ["資料源降級"],
            "llm_calls": [
                LLMCall(
                    role="synthesis",
                    purpose="research_synthesis",
                    provider="claude_cli",
                    model="deep-request",
                )
            ],
        }


def post(path: str, payload: dict) -> httpx.Response:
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


def test_health_does_not_run_graph(monkeypatch):
    monkeypatch.setattr(
        api,
        "build_graph",
        lambda *args: (_ for _ in ()).throw(AssertionError("health must not build graph")),
    )
    response = get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": "0.1.0"}


def test_post_research_runs_graph_with_request_model_overrides(monkeypatch):
    fake_graph = FakeGraph()
    captured = {}

    def fake_build_graph(config):
        captured["config"] = config
        return fake_graph

    monkeypatch.setattr(api, "build_graph", fake_build_graph)
    response = post(
        "/research",
        {
            "symbol": " 2330 ",
            "question": "現在適合波段進場嗎？",
            "analyst_model": "cheap-request",
            "synthesis_model": "deep-request",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["symbol"] == "2330"
    assert body["decision"]["direction"] == "watch"
    assert body["snapshot"]["snapshot_id"] == "a" * 64
    assert body["report_validation"] == {
        "status": "verified",
        "cited_fact_ids": ["decision.confidence"],
        "cited_document_ids": [],
        "violations": [],
    }
    assert body["errors"] == ["資料源降級"]
    assert body["llm_config"] == {
        "analyst_model": "cheap-request",
        "synthesis_model": "deep-request",
    }
    assert body["llm_calls"][0]["provider"] == "claude_cli"
    assert captured["config"].analyst_model == "cheap-request"
    assert fake_graph.state.symbol == "2330"
    assert fake_graph.state.question == "現在適合波段進場嗎？"


def test_post_research_uses_environment_model_config(monkeypatch):
    fake_graph = FakeGraph()
    captured = {}
    monkeypatch.setenv("STOCK_AGENT_ANALYST_MODEL", "cheap-env")
    monkeypatch.setenv("STOCK_AGENT_SYNTHESIS_MODEL", "deep-env")

    def fake_build_graph(config):
        captured["config"] = config
        return fake_graph

    monkeypatch.setattr(api, "build_graph", fake_build_graph)
    response = post("/research", {"symbol": "0050"})

    assert response.status_code == 200
    assert response.json()["llm_config"] == {
        "analyst_model": "cheap-env",
        "synthesis_model": "deep-env",
    }
    assert captured["config"].synthesis_model == "deep-env"


def test_post_research_rejects_blank_symbol_before_graph_runs(monkeypatch):
    monkeypatch.setattr(
        api,
        "build_graph",
        lambda config: (_ for _ in ()).throw(AssertionError("graph must not run")),
    )

    response = post("/research", {"symbol": "   "})

    assert response.status_code == 422
