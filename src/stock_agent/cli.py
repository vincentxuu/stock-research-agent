"""CLI entry: `stock-agent research 2330 [--question "..."]`."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import typer
from rich.console import Console
from rich.markdown import Markdown

from stock_agent import llm
from stock_agent.config import load_project_env
from stock_agent.graph.build import build_graph
from stock_agent.graph.state import ResearchState
from stock_agent.observability import export_langfuse, export_review_scores, summarize_cost
from stock_agent.planning import PlanError, build_plan
from stock_agent.reviews import (
    REASON_CODES,
    SCORE_KEYS,
    ResearchReview,
    ReviewStore,
    sanitize_review_summary,
)
from stock_agent.tools.market_data import fetch_ohlcv
from stock_agent.tools.walk_forward import WalkForwardConfig, walk_forward_run, write_run_card

app = typer.Typer(no_args_is_help=True, add_completion=False)
console = Console()

SYMBOL_ARG = typer.Argument(..., help="台股代號，例如 2330")
QUESTION_OPT = typer.Option("", "--question", "-q", help="自然語言問題")
OBJECTIVE_OPT = typer.Option(None, "--objective", help="研究目標（寫入執行計畫）")
REQUIRE_EVIDENCE_OPT = typer.Option(
    [],
    "--require-evidence",
    help="需要的證據類型，可重複：market / documents / sentiment / fundamental",
)
MAX_COST_OPT = typer.Option(None, "--max-cost", help="成本上限（USD）")
APPROVE_PLAN_OPT = typer.Option(
    False,
    "--approve-plan",
    help="核准執行計畫；含外部搜尋或高成本模型的計畫未核准時會拒絕執行",
)
RUNS_DIR_OPT = typer.Option(Path("runs"), "--runs-dir", help="決策紀錄輸出目錄")
CARDS_DIR_OPT = typer.Option(Path("run_cards"), "--output-dir", help="Run card 輸出目錄")
ANALYST_MODEL_OPT = typer.Option(None, "--analyst-model", help="LLM analyst 快速模型")
SYNTHESIS_MODEL_OPT = typer.Option(None, "--synthesis-model", help="LLM synthesis 深思考模型")
TRACE_RUN_ARG = typer.Argument(..., exists=True, dir_okay=False)


@app.callback()
def main() -> None:
    """台股 multi-agent 研究 CLI。"""


@app.command()
def research(
    symbol: str = SYMBOL_ARG,
    question: str = QUESTION_OPT,
    objective: str | None = OBJECTIVE_OPT,
    require_evidence: list[str] = REQUIRE_EVIDENCE_OPT,
    max_cost: float | None = MAX_COST_OPT,
    approve_plan: bool = APPROVE_PLAN_OPT,
    runs_dir: Path = RUNS_DIR_OPT,
    analyst_model: str | None = ANALYST_MODEL_OPT,
    synthesis_model: str | None = SYNTHESIS_MODEL_OPT,
) -> None:
    """對單一個股執行 multi-agent 研究流程，決策以結構化 JSON 落盤。"""
    load_project_env()
    env_config = llm.ModelConfig.from_env()
    model_config = llm.ModelConfig(
        analyst_model=analyst_model or env_config.analyst_model,
        synthesis_model=synthesis_model or env_config.synthesis_model,
    )
    request_state = ResearchState(
        symbol=symbol,
        question=question,
        request_objective=objective,
        required_evidence=tuple(require_evidence),
        max_cost_usd=max_cost,
        plan_approved=approve_plan,
        decision_log_dir=str(runs_dir),
    )
    # M5.1: deterministic fail closed at the boundary — build the plan first,
    # refuse unapproved high-cost runs before any tool or model executes.
    try:
        plan = build_plan(request_state)
    except PlanError as exc:
        console.print(f"[red]無法建立執行計畫（fail closed）：{exc}[/red]")
        raise typer.Exit(code=2) from exc
    if plan.needs_approval and not approve_plan:
        console.print("[red]此研究計畫包含外部搜尋或高成本模型步驟，計畫未核准，已拒絕執行。[/red]")
        console.print_json(plan.model_dump_json(indent=2))
        console.print("確認無誤後加上 --approve-plan 重新執行以核准此計畫。")
        raise typer.Exit(code=3)
    graph = build_graph(model_config)
    result = graph.invoke(request_state.model_copy(update={"research_plan": plan}))
    console.print(Markdown(result["report"]))
    if result["errors"]:
        console.print(f"[yellow]警告：{'; '.join(result['errors'])}[/yellow]")

    decision = result.get("decision")
    if decision is not None:
        runs_dir.mkdir(parents=True, exist_ok=True)
        created_at = datetime.now(tz=ZoneInfo("Asia/Taipei")).isoformat(timespec="microseconds")
        timestamp = "".join(character for character in created_at if character.isdigit())
        out = runs_dir / f"{decision.symbol}-{decision.as_of}-{timestamp}.json"
        calls = result.get("llm_calls", [])
        cost_summary = summarize_cost(calls)
        langfuse_export = export_langfuse(
            symbol=decision.symbol,
            direction=decision.direction,
            calls=calls,
            cost_summary=cost_summary,
        )
        snapshot = result.get("snapshot")
        report_validation = result.get("report_validation")
        # M7.1: persist the execution-contract chain (ids only — the
        # artifact/evaluation objects stay in the audit trail, and no
        # ApprovalDecision ever reaches the graph).
        run_artifact = result.get("artifact")
        run_evaluation = result.get("evaluation")
        payload = {
            "schema_version": 3,
            "created_at": created_at,
            "decision": decision.model_dump(),
            "market_data_snapshot": snapshot.model_dump() if snapshot is not None else None,
            "report_validation": report_validation.model_dump()
            if report_validation is not None
            else None,
            "reflection": result.get("reflection").model_dump()
            if result.get("reflection") is not None
            else None,
            "llm_config": {
                "analyst_model": model_config.analyst_model,
                "synthesis_model": model_config.synthesis_model,
            },
            "observability": {
                "schema_version": 1,
                "llm_config": {
                    "analyst_model": model_config.analyst_model,
                    "synthesis_model": model_config.synthesis_model,
                },
                "calls": [call.model_dump() for call in calls],
                "cost": cost_summary,
                "langfuse": langfuse_export,
            },
            "report": result["report"],
            "execution": {
                "artifact_id": run_artifact.artifact_id if run_artifact is not None else None,
                "evaluation_id": run_evaluation.evaluation_id
                if run_evaluation is not None
                else None,
                "hard_failures": list(run_evaluation.hard_failures())
                if run_evaluation is not None
                else None,
            },
        }
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        console.print(f"[dim]決策已落盤：{out}[/dim]")
        if langfuse_export["status"] == "exported":
            console.print(
                "[dim]Langfuse trace："
                f"{langfuse_export.get('trace_url') or langfuse_export['trace_id']}[/dim]"
            )
        elif langfuse_export["enabled"]:
            console.print(
                f"[yellow]Langfuse 上傳未完成：{langfuse_export['status']}"
                f" {langfuse_export.get('error_type', '')}[/yellow]"
            )
        if cost_summary["completeness"] == "complete":
            console.print(f"[dim]LLM 成本：US${cost_summary['total_cost_usd']:.6f}[/dim]")
        elif cost_summary["completeness"] in {"partial", "unknown"}:
            console.print(
                f"[yellow]LLM 成本不完整：{cost_summary['completeness']}"
                f"（已知 US${cost_summary['known_cost_usd']:.6f}）[/yellow]"
            )


@app.command("walk-forward")
def walk_forward(
    symbol: str = SYMBOL_ARG,
    output_dir: Path = CARDS_DIR_OPT,
    period: str = typer.Option("5y", help="Yahoo 歷史資料區間"),
    train_sessions: int = typer.Option(252, min=80),
    test_sessions: int = typer.Option(63, min=21),
    step_sessions: int = typer.Option(63, min=21),
) -> None:
    """Rolling train 選參數、non-overlap OOS test，並落盤 run card。"""
    data = fetch_ohlcv(symbol, period=period)
    config = WalkForwardConfig(
        train_sessions=train_sessions,
        test_sessions=test_sessions,
        step_sessions=step_sessions,
    )
    card = walk_forward_run(symbol, data, config, data_source="yfinance:auto_adjust=true")
    path = write_run_card(card, output_dir)
    console.print(
        f"[bold]{symbol} walk-forward[/bold]：{len(card.folds)} folds｜"
        f"OOS {card.out_of_sample_n_trades} 筆｜"
        f"勝率 {card.out_of_sample_win_rate:.0%}｜"
        f"期望值 {card.out_of_sample_avg_net_return:.2%}"
    )
    for warning in card.warnings:
        console.print(f"[yellow]警告：{warning}[/yellow]")
    console.print(f"[dim]Run card 已落盤：{path}[/dim]")


@app.command("trace")
def trace(run_file: Path = TRACE_RUN_ARG) -> None:
    """Display the sanitized local LLM trace and cost summary for a decision run."""
    payload = json.loads(run_file.read_text(encoding="utf-8"))
    observability = payload.get("observability")
    if not observability:
        raise typer.BadParameter("run artifact has no observability trace")
    console.print(f"[bold]Trace[/bold] {run_file}")
    for call in observability.get("calls", []):
        provider = call.get("provider") or "none"
        cost = call.get("cost_usd")
        cost_text = f"US${cost:.6f}" if cost is not None else "unknown"
        console.print(
            f"- {call['purpose']} [{call['role']}] {call['status']}｜"
            f"{provider}/{call['reported_model'] or call['model']}｜"
            f"{call['latency_ms']} ms｜{cost_text}"
        )
        for attempt in call.get("attempts", []):
            detail = attempt.get("reason") or attempt.get("error_type") or ""
            console.print(
                f"  [dim]└ {attempt['provider']}: {attempt['status']} "
                f"{attempt['latency_ms']} ms {detail}[/dim]"
            )
    cost = observability["cost"]
    console.print(
        f"[bold]Cost[/bold] {cost['completeness']}｜"
        f"known US${cost['known_cost_usd']:.6f}｜"
        f"total {cost['total_cost_usd'] if cost['total_cost_usd'] is not None else 'unknown'}"
    )
    exporter = observability["langfuse"]
    console.print(f"[bold]Langfuse[/bold] {exporter['status']}")


STORE_DIR_OPT = typer.Option(Path("runs") / "reviews", "--store-dir", help="Review JSONL 儲存目錄")
REASON_OPT = typer.Option([], "--reason", help=f"原因碼，可重複：{REASON_CODES}")
INVALID_FACT_OPT = typer.Option([], "--invalid-fact", help="無效 fact id，可重複")
MISSING_EVIDENCE_OPT = typer.Option([], "--missing-evidence", help="缺少的證據，可重複")
SCORE_OPT = typer.Option([], "--score", help="name=value（0..1），可重複")


def _parse_scores(pairs: list[str]) -> dict[str, float]:
    scores: dict[str, float] = {}
    for pair in pairs:
        key, separator, raw_value = pair.partition("=")
        if not separator or key not in SCORE_KEYS:
            raise typer.BadParameter(f"--score 需 name=value，name ∈ {SCORE_KEYS}")
        try:
            scores[key] = float(raw_value)
        except ValueError as exc:
            raise typer.BadParameter(f"--score {pair} 不是數字") from exc
    return scores


@app.command("review")
def review(
    run_file: Path = TRACE_RUN_ARG,
    reviewer: str = typer.Option(..., "--reviewer", help="審查者名稱"),
    verdict: str = typer.Option(..., "--verdict", help="accept / revise / reject"),
    reason: list[str] = REASON_OPT,
    comment: str = typer.Option("", "--comment", help="自由文字意見（僅存 review，不進 prompt）"),
    invalid_fact: list[str] = INVALID_FACT_OPT,
    missing_evidence_opt: list[str] = MISSING_EVIDENCE_OPT,
    score: list[str] = SCORE_OPT,
    parent_run: str | None = typer.Option(
        None, "--parent-run", help="上游 run id（revision lineage）"
    ),
    store_dir: Path = STORE_DIR_OPT,
) -> None:
    """對已落盤的 run JSON 建立人工審查紀錄；不覆寫原始報告。"""
    load_project_env()
    try:
        json.loads(run_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise typer.BadParameter(f"run artifact 不是合法 JSON：{exc}") from exc
    try:
        review_obj = ResearchReview(
            run_id=run_file.stem,
            parent_run_id=parent_run,
            reviewer=reviewer,
            verdict=verdict,
            reason_codes=tuple(reason),
            comment=comment,
            invalid_fact_ids=tuple(invalid_fact),
            missing_evidence=tuple(missing_evidence_opt),
            scores=_parse_scores(score),
        )
    except Exception as exc:
        console.print(f"[red]審查欄位驗證失敗：{exc}[/red]")
        raise typer.Exit(code=1) from exc
    stored = ReviewStore(store_dir).append(review_obj)
    langfuse_result = export_review_scores(None, stored)
    console.print(f"[green]已記錄審查[/green] review_id={stored.review_id}")
    if langfuse_result.get("enabled"):
        console.print(
            f"[dim]Langfuse review scores：{langfuse_result.get('status')}"
            + (f" trace={langfuse_result['trace_id']}" if langfuse_result.get("trace_id") else "")
            + "[/dim]"
        )
    if stored.parent_run_id:
        console.print(
            f"[dim]Lineage：run={stored.run_id} ← parent_run={stored.parent_run_id}[/dim]"
        )
    else:
        console.print(f"[dim]Lineage：run={stored.run_id}（root）[/dim]")


@app.command("reviews")
def reviews(
    run_id: str = typer.Argument(..., help="Run id（run JSON 檔名主檔名）"),
    store_dir: Path = STORE_DIR_OPT,
) -> None:
    """列出某 run 的審查紀錄與 sanitized summary。"""
    store = ReviewStore(store_dir)
    found = store.list_for_run(run_id)
    for item in found:
        reasons = ",".join(item.reason_codes) or "-"
        scores_text = " ".join(f"{k}={v:.2f}" for k, v in sorted(item.scores.items())) or "-"
        console.print(
            f"- {item.review_id}｜{item.verdict}｜{item.reviewer}｜reasons={reasons}｜{scores_text}"
        )
        if item.comment:
            console.print(f"  [dim]comment：{item.comment}[/dim]")
    console.print(sanitize_review_summary(found))
    for warning in store.warnings:
        console.print(f"[yellow]警告:{warning}[/yellow]")


DEMO_STORE_DIR_OPT = typer.Option(
    None, "--store-dir", help="Demo run 與 review 紀錄輸出目錄（預設 runs/demo-smoke）"
)


@app.command("demo")
def demo(
    store_dir: Path | None = DEMO_STORE_DIR_OPT,
) -> None:
    """M5.5 固定離線 replay demo：需求→plan→人工批准→來源→PIT 回測→citation 報告
    →Quant reject→補證據 revision。

    全程不連網、不呼叫 LLM（使用 evals/demo_fixtures/ 的固定資料快照），
    適合現場演示：上游 API 不穩也不會影響結果。
    """
    from stock_agent.demo import run_demo

    transcript = run_demo(store_dir=store_dir)
    for name, summary in transcript.steps:
        console.print(f"[bold cyan]== {name} ==[/bold cyan]")
        console.print(summary)
        console.print()
    console.print("[bold]Lineage 與 gate 狀態[/bold]")
    console.print(
        f"[dim]run={transcript.run_id} ← review={transcript.review_id}"
        f" → revision={transcript.revision_run_id}[/dim]"
    )
    if transcript.evaluation_passed:
        gate_state = "passed"
    else:
        gate_state = "hard gates 未過（fail-closed，僅能經 revision 清除）：" + ", ".join(
            transcript.hard_failures
        )
    console.print(f"[dim]evaluation gate：{gate_state}[/dim]")
    console.print(
        f"[dim]citation：{transcript.citation_status_first} → "
        f"{transcript.citation_status_revision}｜artifact_id={transcript.artifact_id}[/dim]"
    )


if __name__ == "__main__":
    app()
