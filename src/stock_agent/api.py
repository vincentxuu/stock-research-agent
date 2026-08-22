"""HTTP interface for running the stock research graph without writing artifacts."""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

from stock_agent import __version__, llm
from stock_agent.config import load_project_env
from stock_agent.graph.build import build_graph
from stock_agent.graph.state import (
    BacktestReport,
    Decision,
    FundamentalReport,
    LLMCall,
    MarketDataSnapshot,
    ReflectionReport,
    ReportValidation,
    ResearchState,
    SentimentReport,
    TechnicalReport,
)


class ResearchRequest(BaseModel):
    """A single Taiwan-equity research request."""

    symbol: str = Field(min_length=1, max_length=16, examples=["2330"])
    question: str = Field(default="", max_length=2_000)
    analyst_model: str | None = Field(default=None, min_length=1, max_length=200)
    synthesis_model: str | None = Field(default=None, min_length=1, max_length=200)

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("symbol must not be blank")
        return value


class ModelSelection(BaseModel):
    analyst_model: str
    synthesis_model: str


class ResearchResponse(BaseModel):
    symbol: str
    report: str
    decision: Decision | None
    technical: TechnicalReport | None
    sentiment: SentimentReport | None
    fundamental: FundamentalReport | None
    backtest: BacktestReport | None
    reflection: ReflectionReport | None
    snapshot: MarketDataSnapshot | None
    report_validation: ReportValidation | None
    errors: list[str]
    llm_config: ModelSelection
    llm_calls: list[LLMCall]


app = FastAPI(
    title="Stock Research Agent API",
    description="Backtest-accountable research for Taiwan equities.",
    version=__version__,
)


@app.get("/health")
def health() -> dict[str, str]:
    """Return liveness without calling market-data or model providers."""
    return {"status": "ok", "version": __version__}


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
        )
    )
    return ResearchResponse(
        symbol=request.symbol,
        report=result.get("report", ""),
        decision=result.get("decision"),
        technical=result.get("technical"),
        sentiment=result.get("sentiment"),
        fundamental=result.get("fundamental"),
        backtest=result.get("backtest"),
        reflection=result.get("reflection"),
        snapshot=result.get("snapshot"),
        report_validation=result.get("report_validation"),
        errors=result.get("errors", []),
        llm_config=ModelSelection(
            analyst_model=model_config.analyst_model,
            synthesis_model=model_config.synthesis_model,
        ),
        llm_calls=result.get("llm_calls", []),
    )
