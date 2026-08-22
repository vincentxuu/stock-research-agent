"""Shared graph state and the structured outputs each analyst must return.

Every analyst returns a Pydantic model, never free text — downstream nodes
(synthesis, backtest) consume fields, not prose.
"""

from __future__ import annotations

import math
import operator
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class EvidenceFact(BaseModel):
    """One scalar value that report prose may cite through its stable ID."""

    id: str = Field(pattern=r"^[a-z][a-z0-9_]*(?:\.[a-z0-9_]+)+$")
    category: str
    source_field: str
    value: str | int | float | bool
    unit: str | None = None
    display: str

    @field_validator("value")
    @classmethod
    def reject_non_finite_value(cls, value: str | int | float | bool):  # noqa: PYI041
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("evidence values must be finite")
        return value


class MarketDataSnapshot(BaseModel):
    """Canonical, hash-addressed evidence available to the synthesis model."""

    schema_version: Literal[1] = 1
    symbol: str
    as_of: str
    snapshot_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    facts: list[EvidenceFact]
    source_hashes: dict[str, str]

    @model_validator(mode="after")
    def reject_duplicate_fact_ids(self):
        ids = [fact.id for fact in self.facts]
        if len(ids) != len(set(ids)):
            raise ValueError("evidence fact IDs must be unique")
        return self


class ReportValidation(BaseModel):
    """Auditable outcome of validating LLM prose against an evidence snapshot."""

    status: Literal["verified", "fallback", "not_applicable"] = "not_applicable"
    cited_fact_ids: list[str] = Field(default_factory=list)
    violations: list[str] = Field(default_factory=list)


class TechnicalSignal(BaseModel):
    """One scored technical factor, mirroring swing-screener's factor table."""

    name: str
    triggered: bool
    score: int = Field(ge=0, description="Points awarded when triggered")
    detail: str


class TechnicalReport(BaseModel):
    symbol: str
    close: float
    total_score: int
    max_score: int
    signals: list[TechnicalSignal]
    stance: Literal["bullish", "neutral", "bearish"]


class SentimentReport(BaseModel):
    """Social sentiment from cached Threads posts (threads-scraper output)."""

    symbol: str
    n_posts: int
    positive: int
    negative: int
    neutral: int
    score: float = Field(ge=-1, le=1, description="(positive - negative) / n_posts")
    method: Literal["llm", "lexicon", "none"]
    top_snippets: list[str] = []
    llm_provider: str | None = None
    llm_model: str | None = None


class FundamentalReport(BaseModel):
    """Chips and revenue snapshot from FinMind open data."""

    symbol: str
    revenue_month: str | None = None
    revenue_yoy: float | None = Field(default=None, description="Latest monthly revenue YoY")
    inst_net_buy_20d: float | None = Field(
        default=None, description="20-session net buy (shares) across the three institutionals"
    )
    inst_trend: Literal["buying", "selling", "mixed", "unknown"] = "unknown"
    notes: list[str] = []


class BacktestReport(BaseModel):
    """Historical accountability for the analyst's signal: same factors, same
    thresholds, replayed point-in-time with Taiwan trading costs."""

    symbol: str
    period_start: str
    period_end: str
    entry_rule: str
    hold_days: int
    n_trades: int
    win_rate: float = Field(ge=0, le=1)
    avg_net_return: float = Field(description="Per-trade net return after fees and tax")
    total_return: float
    max_drawdown: float = Field(le=0)
    fee_rate: float
    tax_rate: float
    warnings: list[str] = []


class PricePlan(BaseModel):
    """Deterministic target/stop levels derived from a point-in-time price snapshot."""

    policy_id: Literal["atr_2r_v1"] = "atr_2r_v1"
    status: Literal["actionable", "not_actionable", "insufficient_data"]
    signal_date: str
    reference_price: float = Field(gt=0, description="Signal-session close, not a fill promise")
    entry_rule: Literal["next_session_open"] = "next_session_open"
    atr_14: float | None = Field(default=None, gt=0)
    stop_loss: float | None = Field(default=None, gt=0)
    target_price: float | None = Field(default=None, gt=0)
    risk_reward_ratio: float = Field(default=2.0, gt=0)
    note: str


class Decision(BaseModel):
    """Structured, persistable research conclusion — never free text."""

    symbol: str
    as_of: str
    direction: Literal["buy_candidate", "watch", "avoid"]
    confidence: float = Field(ge=0, le=1)
    technical_score: int
    backtest_win_rate: float | None = None
    backtest_expectancy: float | None = None
    price_plan: PricePlan | None = None
    key_reasons: list[str]
    counterpoint: str = Field(description="Devil's advocate: the strongest case against")


class DecisionReflection(BaseModel):
    """Realized outcome of a matured historical decision."""

    decision_as_of: str
    direction: Literal["buy_candidate", "watch", "avoid"]
    horizon_sessions: int
    entry_date: str
    exit_date: str
    realized_net_return: float
    benchmark_net_return: float
    alpha: float
    realized_outcome: Literal["up", "flat", "down"]
    alpha_outcome: Literal["up", "flat", "down"]
    absolute_correct: bool
    alpha_correct: bool


class ReflectionReport(BaseModel):
    symbol: str
    benchmark_symbol: str = "0050"
    horizon_sessions: int = 20
    matured_decisions: int = 0
    reflections: list[DecisionReflection] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class LLMCall(BaseModel):
    role: Literal["analyst", "synthesis"]
    purpose: Literal["sentiment_classification", "research_synthesis"]
    provider: Literal["anthropic_api", "claude_cli"] | None = None
    model: str
    reported_model: str | None = None
    status: Literal["success", "disabled", "unavailable"] = "success"
    latency_ms: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_input_tokens: int | None = None
    cache_creation_input_tokens: int | None = None
    cost_usd: float | None = None
    attempts: list[dict] = Field(default_factory=list)


class ResearchState(BaseModel):
    """State threaded through the LangGraph StateGraph."""

    symbol: str
    question: str = ""
    # Which analysts the supervisor decided to dispatch.
    analysts: list[Literal["technical", "sentiment", "fundamental"]] = []
    technical: TechnicalReport | None = None
    sentiment: SentimentReport | None = None
    fundamental: FundamentalReport | None = None
    backtest: BacktestReport | None = None
    reflection: ReflectionReport | None = None
    decision: Decision | None = None
    market_data: Any = Field(default=None, exclude=True, repr=False)
    snapshot: MarketDataSnapshot | None = None
    report_validation: ReportValidation = Field(default_factory=ReportValidation)
    report: str = ""
    decision_log_dir: str = "runs"
    llm_calls: Annotated[list[LLMCall], operator.add] = []
    # Reducer required: parallel analysts may append errors in the same superstep.
    errors: Annotated[list[str], operator.add] = []
