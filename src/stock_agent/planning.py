"""Research request and execution-plan contract (PLAN.md M5.1).

Every run gets a schema-valid, deterministic :class:`ResearchPlan` before any
tool or model executes. The plan names the tools it will run, why, the data
period, the estimated LLM budget and the degradation path — so a quant can
approve (or reject) the workflow before it spends money. Unknown tools,
unapproved high-cost plans and over-budget runs all fail closed here.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

if TYPE_CHECKING:
    from stock_agent.graph.state import ResearchState

EvidenceKind = Literal["market", "documents", "sentiment", "fundamental"]
Sensitivity = Literal["public", "internal"]
SideEffect = Literal["none", "read_only", "external_call"]

EVIDENCE_KINDS: tuple[str, ...] = ("market", "documents", "sentiment", "fundamental")

DEFAULT_COST_BUDGET_USD = 1.0
MARKET_DATA_PERIOD = "2y"

# Questions mentioning these need event/news evidence, so document_search joins
# the plan (PLAN.md M5.1 acceptance: 事件資料才選搜尋工具).
DOCUMENT_KEYWORDS: tuple[str, ...] = ("法說", "新聞", "事件", "為什麼", "為何")

DEGRADATION_NOTE = (
    "工具不可用時的降級：行情/指標抓取失敗則報告降級為規則式樣板並留下錯誤；"
    "文件搜尋未核准或未設定 adapter 時整段略過並保留來源缺口；"
    "輿情分類改用本地詞典，不呼叫模型。"
)


class PlanError(ValueError):
    """Deterministic fail-closed base error for plan construction/validation."""


class PlanNotApprovedError(PlanError):
    """A plan containing high-cost/external steps ran without approval."""


class BudgetExceededError(PlanError):
    """Actual usage exceeded the plan's declared budget."""


class ToolSpec(BaseModel):
    """Registry entry for one tool: what it is, what it may touch, what it costs."""

    model_config = ConfigDict(frozen=True)

    name: str
    input_schema_hint: str
    sensitivity: Sensitivity = "public"
    cost_weight: float = 1.0
    side_effect: SideEffect = "read_only"


TOOL_REGISTRY: Mapping[str, ToolSpec] = {
    spec.name: spec
    for spec in (
        ToolSpec(
            name="market_data",
            input_schema_hint="(symbol: str, period: str) -> OHLCV DataFrame",
            sensitivity="public",
            cost_weight=1.0,
            side_effect="read_only",
        ),
        ToolSpec(
            name="indicators",
            input_schema_hint="(symbol: str, df: DataFrame) -> TechnicalReport",
            sensitivity="public",
            cost_weight=0.5,
            side_effect="none",
        ),
        ToolSpec(
            name="backtest",
            input_schema_hint=(
                "(symbol: str, df: DataFrame, score_threshold: int) -> BacktestReport"
            ),
            sensitivity="public",
            cost_weight=2.0,
            side_effect="read_only",
        ),
        ToolSpec(
            name="sentiment",
            input_schema_hint="(symbol: str, posts: list[dict]) -> SentimentReport",
            sensitivity="public",
            cost_weight=4.0,
            side_effect="external_call",
        ),
        ToolSpec(
            name="fundamental",
            input_schema_hint="(symbol: str) -> FundamentalReport",
            sensitivity="public",
            cost_weight=1.0,
            side_effect="read_only",
        ),
        ToolSpec(
            name="chips_analysis",
            input_schema_hint="(symbol: str) -> ChipsReport",
            sensitivity="public",
            cost_weight=1.0,
            side_effect="read_only",
        ),
        ToolSpec(
            name="event_monitor",
            input_schema_hint="(symbol: str) -> EventReport",
            sensitivity="public",
            cost_weight=1.0,
            side_effect="read_only",
        ),
        ToolSpec(
            name="document_search",
            input_schema_hint="(query: str, policy: PolicyConfig) -> DocumentBundle",
            sensitivity="public",
            cost_weight=3.0,
            side_effect="external_call",
        ),
    )
}


def _valid_tool_names() -> str:
    return ", ".join(sorted(TOOL_REGISTRY))


class PlanStep(BaseModel):
    """One planned tool invocation with its justification."""

    model_config = ConfigDict(frozen=True)

    tool_name: str
    reason: str = Field(min_length=1)
    data_period: str | None = None
    evidence_kind: EvidenceKind | None = None
    # Tool registry details for execution governance
    permissions: tuple[str, ...] = Field(default_factory=tuple)
    timeout_seconds: float | None = None
    retry_policy: dict | None = None
    sensitivity: Sensitivity = "public"
    side_effect: SideEffect = "read_only"

    @field_validator("tool_name")
    @classmethod
    def _tool_must_be_registered(cls, value: str) -> str:
        if value not in TOOL_REGISTRY:
            raise ValueError(f"unknown tool '{value}'; valid tools: {_valid_tool_names()}")
        return value


class ResearchPlan(BaseModel):
    """Schema-valid, explainable execution plan for one research run."""

    model_config = ConfigDict(frozen=True)

    plan_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    objective: str
    steps: tuple[PlanStep, ...] = Field(min_length=1)
    estimated_llm_calls: int = Field(ge=0)
    cost_budget_usd: float = Field(gt=0)
    degradation: str = DEGRADATION_NOTE
    created_at: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))

    @property
    def tool_names(self) -> tuple[str, ...]:
        return tuple(step.tool_name for step in self.steps)

    @property
    def needs_approval(self) -> bool:
        """True when any step calls an external service (paid model or web search).

        Purely local read-only tools (行情/指標/回測/開源資料) never need
        approval — 未核准 plan 不執行外部搜尋或高成本模型.
        """
        return any(
            TOOL_REGISTRY[step.tool_name].side_effect == "external_call" for step in self.steps
        )


def build_plan(state: ResearchState) -> ResearchPlan:
    """Deterministic routing: same request in, same plan steps out.

    Technical questions (the default) get exactly market_data + indicators +
    backtest. Event/news phrasing or ``required_evidence`` containing
    ``documents`` adds document_search. Sentiment/fundamental run only when
    explicitly required. Unknown evidence kinds fail closed.
    """
    required = tuple(dict.fromkeys(state.required_evidence))
    unknown = [kind for kind in required if kind not in EVIDENCE_KINDS]
    if unknown:
        raise PlanError(
            f"unknown required_evidence {unknown}; valid kinds: "
            f"{', '.join(EVIDENCE_KINDS)}; valid tools: {_valid_tool_names()}"
        )

    steps = [
        PlanStep(
            tool_name="market_data",
            reason="取得個股 OHLCV，作為技術證據與回測的共同基礎",
            data_period=MARKET_DATA_PERIOD,
            evidence_kind="market",
        ),
        PlanStep(
            tool_name="indicators",
            reason="計算技術因子評分，產生當次訊號",
            evidence_kind="market",
        ),
        PlanStep(
            tool_name="backtest",
            reason="對同一訊號做歷史回測問責，避免無帳證結論",
            evidence_kind="market",
        ),
    ]

    question = f"{state.request_objective or ''} {state.question}"
    if "documents" in required or any(keyword in question for keyword in DOCUMENT_KEYWORDS):
        steps.append(
            PlanStep(
                tool_name="document_search",
                reason="問題涉及事件/新聞/法說，需外部文件證據並保留可驗證來源",
                evidence_kind="documents",
            )
        )
    if "sentiment" in required:
        steps.append(
            PlanStep(
                tool_name="sentiment",
                reason="需求明確要求輿情證據；以 LLM 分類快取貼文",
                evidence_kind="sentiment",
            )
        )
    if "fundamental" in required:
        steps.append(
            PlanStep(
                tool_name="fundamental",
                reason="需求明確要求基本面/籌碼證據",
                evidence_kind="fundamental",
            )
        )

    estimated_llm_calls = 1 + sum(1 for step in steps if step.tool_name == "sentiment")
    return ResearchPlan(
        objective=state.request_objective or state.question or f"{state.symbol} 波段評估",
        steps=tuple(steps),
        estimated_llm_calls=estimated_llm_calls,
        cost_budget_usd=state.max_cost_usd
        if state.max_cost_usd is not None
        else DEFAULT_COST_BUDGET_USD,
    )


def validate_plan(plan: ResearchPlan, *, approved: bool, actual_llm_calls: int = 0) -> None:
    """Fail closed on unapproved high-cost plans and over-budget runs."""
    if plan.needs_approval and not approved:
        external = sorted(
            {
                step.tool_name
                for step in plan.steps
                if TOOL_REGISTRY[step.tool_name].side_effect == "external_call"
            }
        )
        raise PlanNotApprovedError(
            f"plan {plan.plan_id} 未核准：包含外部/高成本步驟 {external}，"
            "不得執行；請核准計畫（CLI --approve-plan）或移除相關需求"
        )
    if actual_llm_calls > plan.estimated_llm_calls:
        raise BudgetExceededError(
            f"實際 LLM 呼叫 {actual_llm_calls} 次超過計畫估計 "
            f"{plan.estimated_llm_calls} 次（budget US${plan.cost_budget_usd}）"
        )


DEFAULT_PLAN_STORE_PATH = Path("runs") / "plans.jsonl"


class PlanStore:
    """Append-only JSONL store of schema-valid plans (PLAN.md M5.1).

    Follows the :class:`stock_agent.reviews.ReviewStore` conventions: an
    injectable root path, corrupt lines skipped (recorded in ``warnings``) so
    a single bad write cannot break plan lookup, and retrieval by id.
    """

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path is not None else DEFAULT_PLAN_STORE_PATH
        self.warnings: list[str] = []

    def append(self, plan: ResearchPlan) -> ResearchPlan:
        """Persist one plan; duplicate plan_id is rejected."""
        for existing in self._read_file():
            if existing.plan_id == plan.plan_id:
                raise ValueError(f"duplicate plan_id: {plan.plan_id}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(plan.model_dump(mode="json"), ensure_ascii=False) + "\n")
        return plan

    def get(self, plan_id: str) -> ResearchPlan:
        """Return the stored plan with this id; KeyError when absent."""
        for plan in self._read_file():
            if plan.plan_id == plan_id:
                return plan
        raise KeyError(f"plan not found: {plan_id}")

    def _read_file(self) -> list[ResearchPlan]:
        if not self.path.exists():
            return []
        plans: list[ResearchPlan] = []
        for lineno, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                plans.append(ResearchPlan.model_validate(json.loads(line)))
            except Exception:  # noqa: BLE001 - corrupt lines must not break plan lookup.
                self.warnings.append(f"{self.path.name}:{lineno}: skipped corrupt plan line")
        return plans
