"""M5.5 interview demo: the full research loop as a fixed offline replay.

``run_demo`` drives 需求 → plan → 人工批准 → tools/來源 → PIT 回測 → citation
報告 → Quant reject → 補證據 revision → sanitized review summary end to end
with **no network and no LLM**: every upstream source (yfinance, FinMind,
Threads cache, web search) is replaced by the frozen fixtures in
``evals/demo_fixtures/``, synthesis uses a deterministic template that only
cites snapshot placeholders and verified document quotes, and the whole run
completes in seconds. The demo shows the LOOP — plan approval, evidence
gating, review lineage — not model eloquence.

Run it via ``stock-agent demo [--store-dir DIR]``.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from pydantic import BaseModel, ConfigDict

from stock_agent.graph import build as graph_build
from stock_agent.graph.build import build_graph
from stock_agent.graph.state import FundamentalReport, ResearchState
from stock_agent.llm import GenerationResult
from stock_agent.planning import validate_plan
from stock_agent.reviews import (
    ResearchReview,
    ReviewStore,
    create_revision_run,
    sanitize_review_summary,
)
from stock_agent.tools.market_data import MarketDataError

SYMBOL = "2330"
DEMO_OBJECTIVE = "法說會後評估 2330 未來 20 交易日波段風險／報酬"
DEMO_QUESTION = "法說會後，現在適合波段進場嗎？未來的風險／報酬如何？"
REQUIRED_EVIDENCE = ("sentiment", "fundamental", "documents")
DEMO_AS_OF_DATE = "2026-08-21"
PARENT_RUN_ID = f"{SYMBOL}-demo-{DEMO_AS_OF_DATE.replace('-', '')}"
REVIEWER = "quant-demo"
# Planted free-text comment: must NEVER leak into prompts or the transcript.
REVIEW_COMMENT_MARKER = "機密評論-DEMO-PLANTED-MARKER-請勿外流"

_FACT_PLACEHOLDER = re.compile(r"\{\{([a-z][a-z0-9_]*(?:\.[a-z0-9_]+)+)\}\}")
_DOC_PLACEHOLDER = re.compile(r"\{\{doc:([0-9a-f]{16,64}):([0-9a-f-]+)\}\}")


class DemoTranscript(BaseModel):
    """Ordered, human-readable record of one deterministic demo run."""

    model_config = ConfigDict(frozen=True)

    steps: tuple[tuple[str, str], ...]
    run_id: str
    revision_run_id: str
    review_id: str
    artifact_id: str | None
    evaluation_passed: bool
    hard_failures: tuple[str, ...] = ()
    citation_status_first: str = ""
    citation_status_revision: str = ""


def _fixtures_dir() -> Path:
    """Locate ``evals/demo_fixtures`` next to the repo checkout."""
    repo_root = Path(__file__).resolve().parents[2]
    path = repo_root / "evals" / "demo_fixtures"
    if not path.is_dir():
        raise FileNotFoundError(f"demo fixtures not found at {path}")
    return path


def _load_documents_seed(fixtures_dir: Path):
    """Import the fixture module by path (evals/ is not an installed package)."""
    spec = importlib.util.spec_from_file_location(
        "stock_agent_demo_documents_seed", fixtures_dir / "documents_seed.py"
    )
    if spec is None or spec.loader is None:
        raise ImportError("cannot load documents_seed.py fixture module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_market_frame() -> pd.DataFrame:
    frame = pd.read_csv(_fixtures_dir() / "market_data.csv")
    frame["date"] = pd.to_datetime(frame["date"])
    return frame.set_index("date")


def _fixture_market_data(symbol: str) -> pd.DataFrame:
    if symbol != SYMBOL:
        # The demo is a single-symbol replay; any other symbol (e.g. the 0050
        # reflection benchmark) degrades exactly like a network failure.
        raise MarketDataError(f"offline replay has no OHLCV fixture for {symbol}")
    return _load_market_frame()


def _fixture_fundamental_report(symbol: str) -> FundamentalReport:
    payload = json.loads((_fixtures_dir() / "fundamental.json").read_text(encoding="utf-8"))
    inst = payload["institutional"][-20:]
    net_buy = sum(float(row["buy"]) - float(row["sell"]) for row in inst)
    trend = "buying" if net_buy > 0 else "selling" if net_buy < 0 else "mixed"
    revenues = sorted(
        payload["revenue"], key=lambda row: (row["revenue_year"], row["revenue_month"])
    )
    latest = revenues[-1]
    yoy = None
    for row in revenues:
        if (
            row["revenue_year"] == latest["revenue_year"] - 1
            and row["revenue_month"] == latest["revenue_month"]
            and row["revenue"]
        ):
            yoy = latest["revenue"] / row["revenue"] - 1
    return FundamentalReport(
        symbol=symbol,
        revenue_month=f"{latest['revenue_year']}-{latest['revenue_month']:02d}",
        revenue_yoy=yoy,
        inst_net_buy_20d=net_buy,
        inst_trend=trend,
    )


@contextmanager
def _offline_replay_patches() -> Iterator[None]:
    """Swap every live upstream for frozen fixtures; restore on exit.

    Real analysis code (factor scoring, PIT backtest, lexicon fallback,
    citation guard, evaluation gates) runs untouched — only data sources and
    the synthesis prose generator are replaced with deterministic replays.
    """
    seed = _load_documents_seed(_fixtures_dir())

    def scripted_fetch_ohlcv(symbol: str, period: str = "1y", **_: object) -> pd.DataFrame:
        return _fixture_market_data(symbol)

    def scripted_load_cached_posts(symbol: str, cache_dir: Path | None = None) -> list[dict]:
        posts = json.loads((_fixtures_dir() / "sentiment.json").read_text(encoding="utf-8"))
        return [dict(post) for post in posts]

    def scripted_fetch_fundamentals(symbol: str) -> FundamentalReport:
        return _fixture_fundamental_report(symbol)

    def replay_research_documents(query, policy, search, fetch, **kwargs):
        from stock_agent.tools.search import research_documents

        return seed.attach_fixture_evidence(
            research_documents(query, policy, search, fetch, **kwargs)
        )

    def scripted_generate_result(prompt, *, role="synthesis", **kwargs):
        if role != "synthesis":
            # Analysts stay offline: sentiment falls back to its bull/bear
            # lexicon exactly like a provider outage.
            return GenerationResult(None, None, "offline-replay", role, status="disabled")
        content = _compose_scripted_report(prompt)
        return GenerationResult(
            content,
            None,
            "deterministic-replay-template",
            role,
            status="success",
        )

    with (
        patch.object(graph_build, "fetch_ohlcv", scripted_fetch_ohlcv),
        patch.object(graph_build, "load_cached_posts", scripted_load_cached_posts),
        patch.object(graph_build, "fetch_fundamentals", scripted_fetch_fundamentals),
        patch.object(graph_build, "research_documents", replay_research_documents),
        patch("stock_agent.llm.generate_result", scripted_generate_result),
        patch.dict(os.environ, {"STOCK_AGENT_NO_LLM": "1"}),
    ):
        yield


_FACT_SENTENCES: tuple[tuple[str, str], ...] = (
    ("technical.close", "收盤價 {{technical.close}}"),
    (
        "technical.total_score",
        "技術因子總分 {{technical.total_score}}（滿分 {{technical.max_score}}）",
    ),
    ("technical.stance", "模型立場 {{technical.stance}}"),
    ("sentiment.n_posts", "快取輿情樣本 {{sentiment.n_posts}} 則，淨情緒 {{sentiment.score}}"),
    (
        "fundamental.inst_net_buy_20d",
        "法人動能淨買超 {{fundamental.inst_net_buy_20d}} 股，"
        "月營收年增 {{fundamental.revenue_yoy}}",
    ),
    (
        "backtest.n_trades",
        "同一訊號歷史回測：樣本 {{backtest.n_trades}} 筆、勝率 {{backtest.win_rate}}，"
        "單筆淨期望 {{backtest.avg_net_return}}、最大回撤 {{backtest.max_drawdown}}",
    ),
    ("decision.direction", "結論 {{decision.direction}}（信心 {{decision.confidence}}）"),
)


def _compose_scripted_report(prompt: str) -> str:
    """Deterministic prose that cites ONLY manifest placeholders.

    Numbers enter exclusively through ``{{fact.id}}`` placeholders that appear
    in this run's rendered manifests, document claims only through verified
    quote spans — so the citation guard accepts it for reasons the audience
    can inspect, not because we bypassed validation.
    """
    available = set(_FACT_PLACEHOLDER.findall(prompt))
    doc_cites = _DOC_PLACEHOLDER.findall(prompt)
    lines = ["# 台積電法說會後波段評估（固定 replay 摘要）"]
    sections: list[tuple[str, list[str]]] = [
        ("## 證據快照", []),
        ("## 文件證據", []),
        ("## 結論", []),
    ]
    evidence_lines = sections[0][1]
    for _fact_id, sentence in _FACT_SENTENCES:
        needed = _FACT_PLACEHOLDER.findall(sentence)
        if all(fid in available for fid in needed):
            evidence_lines.append(f"- {sentence}。")
    doc_lines = sections[1][1]
    for did, eid in dict.fromkeys(doc_cites):
        doc_lines.append(f"- 法說與市場文件佐證：{{{{doc:{did}:{eid}}}}}。")
    conclusion = sections[2][1]
    if "decision.direction" in available:
        conclusion.append("- 方向與信心由程式決策產出；反方論點見文件證據之主題風險引文。")
    conclusion.append("- 本報告為離線重現示範，數字全部來自驗證過的證據快照。")
    for heading, body in sections:
        if body:
            lines.extend(["", heading, *body])
    lines.extend(["", "> 僅供研究，不構成投資建議。"])
    return "\n".join(lines)


def _run_payload(
    result: dict, *, run_id: str, parent_run_id: str | None, review_id: str | None
) -> dict:
    artifact = result.get("artifact")
    evaluation = result.get("evaluation")
    payload = {
        "schema_version": 3,
        "run_id": run_id,
        "created_at": datetime.now(tz=UTC).isoformat(timespec="microseconds"),
        "report": result.get("report") or "",
        "decision": result["decision"].model_dump(),
        "market_data_snapshot": result["snapshot"].model_dump(),
        "report_validation": result["report_validation"].model_dump(),
        "reflection": (
            result["reflection"].model_dump() if result.get("reflection") is not None else None
        ),
        "llm_config": {"analyst_model": None, "synthesis_model": None},
        "observability": {
            "schema_version": 1,
            "note": "offline replay demo; no LLM calls",
            "calls": [],
        },
        "execution": {
            "artifact_id": artifact.artifact_id if artifact is not None else None,
            "evaluation_id": evaluation.evaluation_id if evaluation is not None else None,
            "hard_failures": list(evaluation.hard_failures()) if evaluation is not None else [],
        },
    }
    if parent_run_id is not None:
        payload["parent_run_id"] = parent_run_id
    if review_id is not None:
        payload["review_id"] = review_id
        payload["revision_of"] = parent_run_id
    return payload


def run_demo(*, store_dir: Path | None = None) -> DemoTranscript:
    """Drive the entire M5.5 scenario deterministically. No network, no LLM."""
    runs_dir = Path(store_dir) if store_dir is not None else Path("runs") / "demo-smoke"
    runs_dir.mkdir(parents=True, exist_ok=True)
    steps: list[tuple[str, str]] = []

    # --- 1. 需求 ------------------------------------------------------------
    request_state = ResearchState(
        symbol=SYMBOL,
        question=DEMO_QUESTION,
        request_objective=DEMO_OBJECTIVE,
        required_evidence=REQUIRED_EVIDENCE,
        decision_log_dir=str(runs_dir),
    )
    steps.append(("需求", f"研究目標：{DEMO_OBJECTIVE}"))

    with _offline_replay_patches():
        # --- 2. plan --------------------------------------------------------
        plan = graph_build.build_plan(request_state)
        steps.append(
            (
                "plan",
                "執行計畫步驟："
                + "、".join(plan.tool_names)
                + f"；needs_approval={plan.needs_approval}"
                + f"；LLM 預算估計 {plan.estimated_llm_calls} 次呼叫",
            )
        )

        # --- 3. 人工批准 ------------------------------------------------------
        validate_plan(plan, approved=True)
        approved_state = request_state.model_copy(
            update={"research_plan": plan, "plan_approved": True}
        )
        steps.append(
            ("人工批准", "計畫已核准：外部文件搜尋與高成本步驟放行（離線 demo 以確定性方式批准）")
        )
        seed = _load_documents_seed(_fixtures_dir())
        search_adapter, fetch_adapter = seed.build_demo_adapters(DEMO_OBJECTIVE)
        graph = build_graph(
            document_search_adapter=search_adapter,
            document_fetch_adapter=fetch_adapter,
            model_config=None,
        )

        # --- 4. tools/來源 + PIT 回測 -----------------------------------------
        result = graph.invoke(approved_state)
        backtest = result["backtest"]
        documents = result.get("document_bundle")
        n_docs = len(documents.documents) if documents else 0
        n_evidence = len(documents.evidences) if documents else 0
        steps.append(
            (
                "graph_run",
                (
                    f"analysts=technical+sentiment+fundamental+documents；取得文件 {n_docs} 份、"
                    f"可引用逐字證據 {n_evidence} 段；PIT 回測 {backtest.n_trades} 筆"
                    f"（勝率 {backtest.win_rate:.0%}，單筆淨期望 {backtest.avg_net_return:+.2%}）"
                ),
            )
        )

        # --- 5. 有 citation 的報告 ---------------------------------------------
        validation = result["report_validation"]
        parent_payload = _run_payload(
            result, run_id=PARENT_RUN_ID, parent_run_id=None, review_id=None
        )
        (runs_dir / f"{PARENT_RUN_ID}.json").write_text(
            json.dumps(parent_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        cited_docs = len(validation.cited_document_ids)
        steps.append(
            (
                "report",
                (
                    f"citation validation status={validation.status}；引用事實 "
                    f"{len(validation.cited_fact_ids)} 項、文件證據 {cited_docs} 段；"
                    f"方向={result['decision'].direction}（信心 {result['decision'].confidence}）"
                ),
            )
        )

        # --- 6. Quant reject ---------------------------------------------------
        store_root = runs_dir / "reviews"
        store = ReviewStore(store_root)
        review = ResearchReview(
            run_id=PARENT_RUN_ID,
            reviewer=REVIEWER,
            verdict="revise",
            reason_codes=("missing_evidence", "sample_too_small"),
            comment=(
                "缺少 out-of-sample 走查驗證就談可交易性太樂觀；請補 walk-forward OOS "
                "統計後重跑。"
                f"（{REVIEW_COMMENT_MARKER}）"
            ),
            missing_evidence=("oos_walk_forward_statistics",),
            scores={
                "citation_correctness": 0.6,
                "usefulness": 0.5,
                "risk_awareness": 0.4,
            },
            next_action="補 walk-forward OOS 統計並重新提交",
        )
        store.append(review)
        scores_text = "、".join(f"{k}={v}" for k, v in sorted(review.scores.items()))
        steps.append(
            (
                "quant_review",
                (
                    f"verdict={review.verdict}；reason_codes={','.join(review.reason_codes)}；"
                    f"scores（Langfuse score keys）：{scores_text}；自由評論僅入 review 庫，"
                    "永不進 prompt"
                ),
            )
        )

        # --- 7. 補證據 revision → 重跑 ------------------------------------------
        revision_record = create_revision_run(parent_payload, review, runs_dir=runs_dir)
        revision_run_id = str(revision_record["run_id"])
        revision_result = graph.invoke(approved_state)
        revision_validation = revision_result["report_validation"]
        revision_payload = _run_payload(
            revision_result,
            run_id=revision_run_id,
            parent_run_id=PARENT_RUN_ID,
            review_id=review.review_id,
        )
        (runs_dir / f"{revision_run_id}.json").write_text(
            json.dumps(revision_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        final_artifact = revision_result.get("artifact")
        final_evaluation = revision_result.get("evaluation")
        steps.append(
            (
                "revision",
                (
                    f"revision run {revision_run_id} 已依 review {review.review_id} 重新執行；"
                    f"citation validation status={revision_validation.status}；"
                    f"方向={revision_result['decision'].direction}"
                ),
            )
        )

        # --- 8. sanitized review summary ----------------------------------------
        summary = sanitize_review_summary(store.list_for_run(PARENT_RUN_ID))
        steps.append(("review_summary", summary))

    artifact_id = final_artifact.artifact_id if final_artifact is not None else None
    return DemoTranscript(
        steps=tuple(steps),
        run_id=PARENT_RUN_ID,
        revision_run_id=revision_run_id,
        review_id=review.review_id,
        artifact_id=artifact_id,
        evaluation_passed=bool(final_evaluation.passed) if final_evaluation is not None else False,
        hard_failures=(
            tuple(final_evaluation.hard_failures()) if final_evaluation is not None else ()
        ),
        citation_status_first=validation.status,
        citation_status_revision=revision_validation.status,
    )
