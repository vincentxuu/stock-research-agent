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
from stock_agent.observability import export_langfuse, summarize_cost
from stock_agent.tools.market_data import fetch_ohlcv
from stock_agent.tools.walk_forward import WalkForwardConfig, walk_forward_run, write_run_card

app = typer.Typer(no_args_is_help=True, add_completion=False)
console = Console()

SYMBOL_ARG = typer.Argument(..., help="台股代號，例如 2330")
QUESTION_OPT = typer.Option("", "--question", "-q", help="自然語言問題")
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
    graph = build_graph(model_config)
    result = graph.invoke(
        ResearchState(
            symbol=symbol,
            question=question,
            decision_log_dir=str(runs_dir),
        )
    )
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
        }
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        console.print(f"[dim]決策已落盤：{out}[/dim]")
        if langfuse_export["status"] == "exported":
            console.print(
                f"[dim]Langfuse trace：{langfuse_export.get('trace_url') or langfuse_export['trace_id']}[/dim]"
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


if __name__ == "__main__":
    app()
