"""StateGraph assembly.

Topology (M1): supervisor fans out to technical / sentiment / fundamental in
the SAME superstep — latency is max(analysts), not sum. Technical feeds the
backtest and matured-decision reflection nodes; the join edge
["reflection", "sentiment", "fundamental"] → synthesis waits for all branches.
The backtest node is on by default — an LLM
conclusion that hasn't been replayed against history is an opinion, not
research.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from langgraph.graph import END, StateGraph

from stock_agent import llm
from stock_agent.graph.state import (
    Decision,
    LLMCall,
    ReflectionReport,
    ReportValidation,
    ResearchState,
)
from stock_agent.tools.backtest import backtest_score_strategy
from stock_agent.tools.fundamental import fetch_fundamentals
from stock_agent.tools.indicators import score_technicals
from stock_agent.tools.market_data import MarketDataError, fetch_ohlcv
from stock_agent.tools.price_policy import build_price_plan
from stock_agent.tools.reflection import build_reflection_report, load_decision_log
from stock_agent.tools.sentiment import analyze_sentiment_with_trace, load_cached_posts
from stock_agent.tools.snapshot import (
    build_market_data_snapshot,
    render_evidence_manifest,
    validate_and_render_report,
)

ANALYSTS = ["technical", "sentiment", "fundamental"]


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


def sentiment_analyst(
    state: ResearchState, model_config: llm.ModelConfig | None = None
) -> dict:
    posts = load_cached_posts(state.symbol)
    report, generation = analyze_sentiment_with_trace(
        state.symbol, posts, model_config=model_config
    )
    calls = [_llm_call(generation, "sentiment_classification")] if generation else []
    return {"sentiment": report, "llm_calls": calls}


def fundamental_analyst(state: ResearchState) -> dict:
    return {"fundamental": fetch_fundamentals(state.symbol)}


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
            target.append(f"輿情{'偏多' if senti.score > 0 else '偏空'}（{senti.n_posts} 則，score={senti.score}）")
    if fund:
        if fund.inst_trend == "buying":
            reasons.append(f"三大法人近{20}日偏買（淨買超 {fund.inst_net_buy_20d:,.0f} 股）")
        elif fund.inst_trend == "selling":
            counter_parts.append(f"三大法人近{20}日偏賣（淨賣超 {abs(fund.inst_net_buy_20d or 0):,.0f} 股）")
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
    return (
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
        f"{render_evidence_manifest(snapshot)}\n\n"
        f"使用者問題：{state.question or '（無，做一般波段評估）'}"
    )


def _template_report(state: ResearchState) -> str:
    tech, bt, dec = state.technical, state.backtest, state.decision
    senti, fund = state.sentiment, state.fundamental
    if tech is None:
        return "資料不足，無法產出報告。錯誤：" + "; ".join(state.errors)
    lines = [
        f"# {tech.symbol} 研究快報（規則式，未經 LLM 潤飾）",
        (
            f"收盤 {tech.close:.2f}｜評分 {tech.total_score}/{tech.max_score}｜"
            f"結論 **{dec.direction if dec else tech.stance}**（信心 {dec.confidence if dec else '—'}）"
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
                f"- {senti.n_posts} 則貼文｜多 {senti.positive}／空 {senti.negative}／中性 {senti.neutral}"
                f"｜score {senti.score:+.2f}（{senti.method}）"
                if senti.n_posts
                else "- 無快取輿情資料（用 threads-scraper 預抓後放入 data/sentiment/）"
            ),
        ]
    if fund:
        lines += ["", "## 籌碼與營收"]
        if fund.inst_net_buy_20d is not None:
            lines.append(f"- 三大法人近 20 日淨買賣超：{fund.inst_net_buy_20d:+,.0f} 股（{fund.inst_trend}）")
        if fund.revenue_yoy is not None:
            lines.append(f"- {fund.revenue_month} 月營收 YoY：{fund.revenue_yoy:+.1%}")
        lines += [f"- ⚠️ {n}" for n in fund.notes]
    if bt:
        lines += [
            "",
            f"## 回測問責（{bt.period_start} ~ {bt.period_end}，含手續費 {bt.fee_rate:.4%}×2 + 證交稅 {bt.tax_rate:.2%}）",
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
    lines += ["", "> 僅供研究，不構成投資建議。設定 ANTHROPIC_API_KEY 或安裝 claude CLI 可產出 LLM 研究摘要。"]
    return "\n".join(lines)


def synthesis(state: ResearchState, model_config: llm.ModelConfig | None = None) -> dict:
    market_data = state.market_data if isinstance(state.market_data, pd.DataFrame) else None
    decision = build_decision(state, market_data=market_data)
    state = state.model_copy(update={"decision": decision})
    snapshot = build_market_data_snapshot(state, market_data)
    state = state.model_copy(update={"snapshot": snapshot})
    generation = llm.generate_result(
        _build_prompt(state), role="synthesis", config=model_config
    )
    # The negative-expectancy rule is a product invariant, not a prompt hint.
    # A provider can ignore instructions, so never surface its prose when it
    # could contradict the deterministic backtest-accountable decision.
    negative_expectancy = bool(
        state.backtest
        and state.backtest.n_trades
        and state.backtest.avg_net_return <= 0
    )
    validation: ReportValidation
    errors: list[str] = []
    if generation.content and not negative_expectancy:
        verified_report, validation = validate_and_render_report(generation.content, snapshot)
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
    calls = [_llm_call(generation, "research_synthesis")]
    return {
        "decision": decision,
        "snapshot": snapshot,
        "report_validation": validation,
        "report": report,
        "llm_calls": calls,
        "errors": errors,
    }


def build_graph(model_config: llm.ModelConfig | None = None):
    g = StateGraph(ResearchState)
    g.add_node("supervisor", supervisor)
    g.add_node("technical", technical_analyst)
    g.add_node("sentiment", lambda state: sentiment_analyst(state, model_config))
    g.add_node("fundamental", fundamental_analyst)
    g.add_node("backtest", backtest_node)
    g.add_node("reflection", reflection_node)
    g.add_node("synthesis", lambda state: synthesis(state, model_config))
    g.set_entry_point("supervisor")
    # Returning a list of node names dispatches every listed analyst in the
    # same superstep — parallel fan-out, not a serial chain.
    g.add_conditional_edges(
        "supervisor",
        lambda s: s.analysts,
        {name: name for name in ANALYSTS},
    )
    g.add_edge("technical", "backtest")
    g.add_edge("backtest", "reflection")
    # Fan-in: synthesis waits for every branch.
    g.add_edge(["reflection", "sentiment", "fundamental"], "synthesis")
    g.add_edge("synthesis", END)
    return g.compile()
