"""StateGraph assembly.

Topology (M5/M7): supervisor → planning → five analysts plus the documents
node all fan out in the SAME superstep — latency is max(branches), not sum.
Technical feeds the backtest and matured-decision reflection nodes; the join
edge ["documents", "reflection", "sentiment", "fundamental", "chips",
"events"] → synthesis waits for all branches. Synthesis output then passes
through the deterministic evaluation_gate before END. The backtest node is on
by default — an LLM conclusion that hasn't been replayed against history and
gated is an opinion, not research.

NOTE: the join edge lists every branch node explicitly; if the fan-out subset
changes, the join MUST change with it or the graph deadlocks.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
from langgraph.graph import END, StateGraph

from stock_agent import llm
from stock_agent.execution.contracts import StrategyArtifact
from stock_agent.graph.nodes.approval_gate import ApprovalDispatcher, approval_gate
from stock_agent.graph.nodes.execution_gate import evaluate_artifact
from stock_agent.graph.state import (
    Decision,
    LLMCall,
    MarketDataSnapshot,
    ReflectionReport,
    ReportValidation,
    ResearchState,
)
from stock_agent.planning import build_plan
from stock_agent.tools.backtest import backtest_score_strategy
from stock_agent.tools.chips import run_chips_analyst
from stock_agent.tools.events import run_events_monitor
from stock_agent.tools.fundamental import fetch_fundamentals
from stock_agent.tools.indicators import score_technicals
from stock_agent.tools.market_data import MarketDataError, fetch_ohlcv
from stock_agent.tools.price_policy import build_price_plan
from stock_agent.tools.reflection import build_reflection_report, load_decision_log
from stock_agent.tools.search import (
    FetchAdapter,
    PolicyConfig,
    SearchAdapter,
    research_documents,
)
from stock_agent.tools.sentiment import analyze_sentiment_with_trace, load_cached_posts
from stock_agent.tools.snapshot import (
    build_market_data_snapshot,
    render_document_manifest,
    render_evidence_manifest,
    validate_and_render_report,
)

ANALYSTS = ["technical", "sentiment", "fundamental", "chips", "events"]


def _llm_call(generation: llm.GenerationResult, purpose: str) -> LLMCall:
    return LLMCall(
        role=generation.role,
        purpose=purpose,
        provider=generation.provider,
        model=generation.model,
        reported_model=generation.reported_model,
        status=generation.status,
        latency_ms=generation.latency_ms,
        input_tokens=generation.usage.input_tokens,
        output_tokens=generation.usage.output_tokens,
        cache_read_input_tokens=generation.usage.cache_read_input_tokens,
        cache_creation_input_tokens=generation.usage.cache_creation_input_tokens,
        cost_usd=generation.cost_usd,
        attempts=[
            {
                "provider": attempt.provider,
                "status": attempt.status,
                "latency_ms": attempt.latency_ms,
                "reason": attempt.reason,
                "error_type": attempt.error_type,
            }
            for attempt in generation.attempts
        ],
    )


def supervisor(state: ResearchState) -> dict:
    # All analysts for now; the join edge below waits on every branch, so an
    # LLM-routed subset (M3) must also rewire the join before trimming this.
    return {"analysts": ANALYSTS}


def technical_analyst(state: ResearchState) -> dict:
    try:
        df = fetch_ohlcv(state.symbol, period="2y")
    except MarketDataError as exc:
        return {"errors": [str(exc)]}
    return {
        "technical": score_technicals(state.symbol, df),
        "market_data": df,
    }


def sentiment_analyst(state: ResearchState, model_config: llm.ModelConfig | None = None) -> dict:
    posts = load_cached_posts(state.symbol)
    report, generation = analyze_sentiment_with_trace(
        state.symbol, posts, model_config=model_config
    )
    calls = [_llm_call(generation, "sentiment_classification")] if generation else []
    return {"sentiment": report, "llm_calls": calls}


def fundamental_analyst(state: ResearchState) -> dict:
    return {"fundamental": fetch_fundamentals(state.symbol)}


def chips_analyst(state: ResearchState) -> dict:
    return run_chips_analyst(state.symbol)


def events_analyst(state: ResearchState) -> dict:
    return run_events_monitor(state.symbol)


def planning_node(state: ResearchState) -> dict:
    """M5.1: schema-valid deterministic plan BEFORE any analyst executes."""
    return {"research_plan": build_plan(state)}


def documents_node(
    state: ResearchState,
    search_adapter: SearchAdapter | None,
    fetch_adapter: FetchAdapter | None,
) -> dict:
    """M5.2 verifiable document sources.

    Runs only when the approved plan includes document_search; unapproved
    plans and unset adapters degrade into visible source gaps, never into
    model-filled prose.
    """
    plan = state.research_plan
    if plan is None or "document_search" not in plan.tool_names:
        return {}
    if not state.plan_approved:
        return {"errors": ["計畫未核准：已略過外部文件搜尋（來源缺口保留）"]}
    if search_adapter is None or fetch_adapter is None:
        return {"errors": ["文件搜尋未設定 adapter，已降級略過（來源缺口保留）"]}
    query = state.request_objective or state.question or f"{state.symbol} 法說會 新聞"
    bundle = research_documents(query, PolicyConfig(), search_adapter, fetch_adapter)
    return {"document_bundle": bundle}


def backtest_node(state: ResearchState) -> dict:
    df = state.market_data
    if state.technical is None or df is None:
        return {}
    threshold = max(15, int(state.technical.max_score * 0.45))
    return {"backtest": backtest_score_strategy(state.symbol, df, score_threshold=threshold)}


def reflection_node(state: ResearchState) -> dict:
    decisions, notes = load_decision_log(state.symbol, Path(state.decision_log_dir))
    if not decisions:
        return {
            "reflection": ReflectionReport(symbol=state.symbol, notes=notes or ["尚無舊決策可反思"])
        }
    asset_df = state.market_data
    if asset_df is None:
        return {
            "reflection": ReflectionReport(
                symbol=state.symbol, notes=notes + ["缺少個股行情，無法重算舊決策"]
            )
        }
    try:
        benchmark_df = asset_df if state.symbol == "0050" else fetch_ohlcv("0050", period="2y")
        report = build_reflection_report(
            state.symbol,
            decisions,
            asset_df,
            benchmark_df,
            notes=notes,
        )
    except (MarketDataError, ValueError, KeyError) as exc:
        report = ReflectionReport(
            symbol=state.symbol,
            notes=notes + [f"決策反思降級：{exc}"],
        )
    return {"reflection": report}


def build_decision(
    state: ResearchState,
    *,
    as_of: str | None = None,
    market_data: pd.DataFrame | None = None,
) -> Decision | None:
    """Build the deterministic decision shared by live research and historical evals.

    ``as_of`` is injectable so an eval never stamps a historical decision with
    today's date. Live graph runs intentionally keep the Taipei-local default.
    """
    tech, bt, senti, fund = state.technical, state.backtest, state.sentiment, state.fundamental
    if tech is None:
        return None
    score_ratio = tech.total_score / tech.max_score
    win = bt.win_rate if bt and bt.n_trades else None
    # Confidence blends today's signal strength with its historical hit rate;
    # missing or thin backtest data caps confidence instead of inflating it.
    confidence = round(score_ratio * 0.5 + (win if win is not None else 0.25) * 0.5, 2)
    if bt and bt.warnings:
        confidence = min(confidence, 0.5)
    direction = (
        "buy_candidate"
        if score_ratio >= 0.5 and (win or 0) >= 0.5 and bt and bt.avg_net_return > 0
        else "avoid"
        if score_ratio == 0
        else "watch"
    )

    reasons = [f"{s.name}: {s.detail}" for s in tech.signals if s.triggered]
    counter_parts = [f"{s.name} 未觸發（{s.detail}）" for s in tech.signals if not s.triggered]

    if senti and senti.n_posts:
        target = reasons if senti.score > 0.2 else counter_parts if senti.score < -0.2 else None
        if target is not None:
            lean = "偏多" if senti.score > 0 else "偏空"
            target.append(f"輿情{lean}（{senti.n_posts} 則，score={senti.score}）")
    if fund:
        if fund.inst_trend == "buying":
            reasons.append(f"三大法人近{20}日偏買（淨買超 {fund.inst_net_buy_20d:,.0f} 股）")
        elif fund.inst_trend == "selling":
            sold = abs(fund.inst_net_buy_20d or 0)
            counter_parts.append(f"三大法人近{20}日偏賣（淨賣超 {sold:,.0f} 股）")
        if fund.revenue_yoy is not None:
            (reasons if fund.revenue_yoy > 0 else counter_parts).append(
                f"{fund.revenue_month} 月營收 YoY {fund.revenue_yoy:+.1%}"
            )
    if bt:
        if bt.avg_net_return <= 0:
            counter_parts.append(
                f"同款訊號歷史回測扣除成本後期望值為負（{bt.avg_net_return:.2%}/筆）"
            )
        counter_parts.extend(bt.warnings)

    price_plan = build_price_plan(market_data, direction) if market_data is not None else None

    return Decision(
        symbol=tech.symbol,
        as_of=as_of or datetime.now(tz=ZoneInfo("Asia/Taipei")).date().isoformat(),
        direction=direction,
        confidence=confidence,
        technical_score=tech.total_score,
        backtest_win_rate=win,
        backtest_expectancy=bt.avg_net_return if bt and bt.n_trades else None,
        price_plan=price_plan,
        key_reasons=reasons or ["無觸發訊號"],
        counterpoint="；".join(counter_parts) or "反方論點不足，需人工補充",
    )


def _build_prompt(state: ResearchState) -> str:
    snapshot = state.snapshot or build_market_data_snapshot(state, state.market_data)
    prompt = (
        "你是台股研究員。只能根據下方 verified evidence snapshot，綜合技術面、輿情、"
        "法人籌碼/營收，以及『同款訊號的歷史回測』"
        "產出研究摘要（繁體中文），必須包含：結論、依據、回測數據如何支持或削弱結論、"
        "以及一段反方論點（devil's advocate）。回測期望值為負時嚴禁給出樂觀結論。"
        "歷史決策反思只是過往結果，不是當次未來資料；若過去方向未命中，"
        "必須說明當次如何降低過度自信或校正理由。"
        "不構成投資建議。\n\n"
        "數值輸出契約：不得自行輸出阿拉伯數字、日期、百分比或中文數量詞。"
        "需要引用數值時，只能原樣輸出 snapshot 中的 {{fact.id}} placeholder；"
        "系統會在驗證後展開真值。不要使用數字編號清單。任何裸數字或未知 placeholder"
        "都會使整份輸出被拒絕。\n\n"
        f"Verified evidence snapshot（snapshot_id={snapshot.snapshot_id}）：\n"
        f"{render_evidence_manifest(snapshot)}"
    )
    if state.document_bundle is not None:
        prompt += (
            "\n\n"
            "文件引用契約：外部文件內容只能透過下方 manifest 的 {{doc:...}} "
            "placeholder 引用（quote 必須逐字來自文件），不可自行轉述或補寫。\n\n"
            f"Verified document manifest：\n{render_document_manifest(state.document_bundle)}"
        )
    prompt += f"\n\n使用者問題：{state.question or '（無，做一般波段評估）'}"
    return prompt


def _template_report(state: ResearchState) -> str:
    tech, bt, dec = state.technical, state.backtest, state.decision
    senti, fund = state.sentiment, state.fundamental
    if tech is None:
        return "資料不足，無法產出報告。錯誤：" + "; ".join(state.errors)
    lines = [
        f"# {tech.symbol} 研究快報（規則式，未經 LLM 潤飾）",
        (
            f"收盤 {tech.close:.2f}｜評分 {tech.total_score}/{tech.max_score}｜"
            f"結論 **{dec.direction if dec else tech.stance}**"
            f"（信心 {dec.confidence if dec else '—'}）"
        ),
        "",
        "## 技術面",
        *[f"- {'✅' if s.triggered else '⬜'} {s.name}（{s.detail}）" for s in tech.signals],
    ]
    if senti:
        lines += [
            "",
            "## 輿情",
            (
                f"- {senti.n_posts} 則貼文｜多 {senti.positive}／空 {senti.negative}"
                f"／中性 {senti.neutral}｜score {senti.score:+.2f}（{senti.method}）"
                if senti.n_posts
                else "- 無快取輿情資料（用 threads-scraper 預抓後放入 data/sentiment/）"
            ),
        ]
    if fund:
        lines += ["", "## 籌碼與營收"]
        if fund.inst_net_buy_20d is not None:
            lines.append(
                f"- 三大法人近 20 日淨買賣超：{fund.inst_net_buy_20d:+,.0f} 股（{fund.inst_trend}）"
            )
        if fund.revenue_yoy is not None:
            lines.append(f"- {fund.revenue_month} 月營收 YoY：{fund.revenue_yoy:+.1%}")
        lines += [f"- ⚠️ {n}" for n in fund.notes]
    if bt:
        fees = f"含手續費 {bt.fee_rate:.4%}×2 + 證交稅 {bt.tax_rate:.2%}"
        lines += [
            "",
            f"## 回測問責（{bt.period_start} ~ {bt.period_end}，{fees}）",
            f"- 規則：{bt.entry_rule}，持有 {bt.hold_days} 日",
            (
                f"- {bt.n_trades} 筆｜勝率 {bt.win_rate:.0%}｜單筆期望值 {bt.avg_net_return:.2%}｜"
                f"累積 {bt.total_return:.1%}｜最大回撤 {bt.max_drawdown:.1%}"
            ),
            *[f"- ⚠️ {w}" for w in bt.warnings],
        ]
    if state.reflection:
        reflection = state.reflection
        lines += ["", "## 歷史決策反思"]
        if reflection.reflections:
            lines.extend(
                (
                    f"- {item.decision_as_of} {item.direction}｜"
                    f"實現 {item.realized_net_return:+.1%}｜0050 {item.benchmark_net_return:+.1%}｜"
                    f"alpha {item.alpha:+.1%}｜alpha 方向"
                    f"{'命中' if item.alpha_correct else '未命中'}"
                )
                for item in reflection.reflections
            )
        else:
            lines.append("- 尚無已滿觀察期的舊決策")
        lines.extend(f"- ⚠️ {note}" for note in reflection.notes)
    if dec and dec.price_plan:
        plan = dec.price_plan
        lines += ["", "## 價格政策（程式化，非 LLM 產生）"]
        if plan.status == "actionable":
            lines.append(
                f"- 參考價 {plan.reference_price:.2f}｜止損 {plan.stop_loss:.2f}｜"
                f"目標 {plan.target_price:.2f}｜風報比 {plan.risk_reward_ratio:.1f}R"
            )
            lines.append("- 規則：訊號日 ATR(14) 凍結，次一交易日開盤進場；非成交價保證")
        else:
            lines.append(f"- {plan.status}；本次不產生可執行目標價或止損價")
    if dec:
        lines += ["", "## 反方論點", dec.counterpoint]
    lines += [
        "",
        "> 僅供研究，不構成投資建議。"
        "設定 ANTHROPIC_API_KEY 或安裝 claude CLI 可產出 LLM 研究摘要。",
    ]
    return "\n".join(lines)


def _build_strategy_artifact(
    state: ResearchState, snapshot: MarketDataSnapshot
) -> StrategyArtifact:
    """Content-address M7.1 artifact for the deterministic strategy this run used.

    The 'code' is the frozen rule text (atr_2r_v1 price policy + entry rule),
    not arbitrary Python: the evaluation gate scans it with a static policy.
    Out-of-sample walk-forward numbers are only added when actually available;
    gates that lack evidence fail closed downstream.
    """
    parameters: dict[str, str | int | float | bool | None] = {
        "price_policy": "atr_2r_v1",
    }
    code_lines = [
        f"symbol = {state.symbol!r}",
        "strategy = 'deterministic factor threshold + atr_2r_v1 exits'",
    ]
    if state.backtest is not None:
        parameters["hold_days"] = int(state.backtest.hold_days)
        code_lines.append(f"entry_rule = {state.backtest.entry_rule!r}")
        code_lines.append(f"hold_days = {int(state.backtest.hold_days)}")
    metadata: dict[str, str | int | float | bool | None] = {"point_in_time": True}
    return StrategyArtifact.create(
        code="\n".join(code_lines),
        parameters=parameters,
        universe=(state.symbol,),
        data_snapshot_id=snapshot.snapshot_id,
        metadata=metadata,
    )


def synthesis(state: ResearchState, model_config: llm.ModelConfig | None = None) -> dict:
    market_data = state.market_data if isinstance(state.market_data, pd.DataFrame) else None
    decision = build_decision(state, market_data=market_data)
    state = state.model_copy(update={"decision": decision})
    snapshot = build_market_data_snapshot(state, market_data)
    state = state.model_copy(update={"snapshot": snapshot})
    # M5.1 defense-in-depth: CLI/API block unapproved plans before invoking the
    # graph; this guard also holds inside the graph — an unapproved high-cost
    # plan never reaches the model.
    plan_blocked = bool(
        state.research_plan is not None
        and state.research_plan.needs_approval
        and not state.plan_approved
    )
    generation = (
        None
        if plan_blocked
        else llm.generate_result(_build_prompt(state), role="synthesis", config=model_config)
    )
    # The negative-expectancy rule is a product invariant, not a prompt hint.
    # A provider can ignore instructions, so never surface its prose when it
    # could contradict the deterministic backtest-accountable decision.
    negative_expectancy = bool(
        state.backtest and state.backtest.n_trades and state.backtest.avg_net_return <= 0
    )
    validation: ReportValidation
    errors: list[str] = []
    report: str
    if generation is None:
        report = _template_report(state)
        validation = ReportValidation(
            status="not_applicable",
            violations=["plan_not_approved"],
        )
    elif generation.content and not negative_expectancy:
        verified_report, validation = validate_and_render_report(
            generation.content, snapshot, state.document_bundle
        )
        if verified_report is None:
            report = _template_report(state)
            errors.append("LLM 報告未通過 snapshot citation 驗證，已改用規則式報告")
        else:
            report = verified_report
    elif negative_expectancy and generation.content:
        report = _template_report(state)
        validation = ReportValidation(
            status="fallback",
            violations=["negative_backtest_expectancy"],
        )
    else:
        report = _template_report(state)
        validation = ReportValidation(
            status="not_applicable",
            violations=["llm_output_unavailable"],
        )
    calls = [_llm_call(generation, "research_synthesis")] if generation else []
    artifact = _build_strategy_artifact(state, snapshot)
    return {
        "decision": decision,
        "snapshot": snapshot,
        "report_validation": validation,
        "report": report,
        "artifact": artifact,
        "llm_calls": calls,
        "errors": errors,
    }


def build_graph(
    model_config: llm.ModelConfig | None = None,
    document_search_adapter: SearchAdapter | None = None,
    document_fetch_adapter: FetchAdapter | None = None,
    checkpointer: Any | None = None,
    approval_dispatcher: ApprovalDispatcher | None = None,
):
    g = StateGraph(ResearchState)
    g.add_node("supervisor", supervisor)
    g.add_node("planning", planning_node)
    g.add_node("technical", technical_analyst)
    g.add_node("sentiment", lambda state: sentiment_analyst(state, model_config))
    g.add_node("fundamental", fundamental_analyst)
    g.add_node("chips", chips_analyst)
    g.add_node("events", events_analyst)
    g.add_node(
        "documents",
        lambda state: documents_node(state, document_search_adapter, document_fetch_adapter),
    )
    g.add_node("backtest", backtest_node)
    g.add_node("reflection", reflection_node)
    g.add_node("synthesis", lambda state: synthesis(state, model_config))
    # Deterministic hard gates after synthesis; LLM/reviewer can never flip
    # a fail to pass (M7.1).
    g.add_node("evaluation_gate", evaluate_artifact)
    g.set_entry_point("supervisor")
    g.add_edge("supervisor", "planning")
    # Returning a list of node names dispatches every listed analyst in the
    # same superstep — parallel fan-out, not a serial chain. documents self-
    # guards on the approved plan, so it is always dispatched.
    g.add_conditional_edges(
        "planning",
        lambda s: [*s.analysts, "documents"],
        {name: name for name in [*ANALYSTS, "documents"]},
    )
    g.add_edge("technical", "backtest")
    g.add_edge("backtest", "reflection")
    # Fan-in: synthesis waits for every branch. Keep in sync with the
    # dispatch list above.
    g.add_edge(
        ["documents", "reflection", "sentiment", "fundamental", "chips", "events"],
        "synthesis",
    )
    g.add_edge("synthesis", "evaluation_gate")
    if approval_dispatcher is not None:
        # M7.2 wire-in: evaluation passed → interrupt → ApprovalDecision →
        # Gateway dispatch. Requires a checkpointer (interrupts are
        # checkpoint-based); without one LangGraph raises at runtime.
        g.add_node(
            "approval_gate",
            lambda state: approval_gate(state, dispatcher=approval_dispatcher),
        )
        g.add_edge("evaluation_gate", "approval_gate")
        g.add_edge("approval_gate", END)
    else:
        g.add_edge("evaluation_gate", END)
    return g.compile(checkpointer=checkpointer)
