<div align="center">

# Stock Research Agent

**A backtest-accountable research agent for Taiwan equities.**

[![CI](https://github.com/vincentxuu/stock-research-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/vincentxuu/stock-research-agent/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Status](https://img.shields.io/badge/status-M3_done_M4_in_progress-orange.svg)

[Quick start](#quick-start) · [Deploy](#deploy-to-cloudflare) · [Capabilities](#capabilities-at-a-glance) · [Architecture](#how-it-works) · [Backtest discipline](#why-backtests-lie-and-how-this-project-guards-against-it) · [Docs](#documentation)

[English](README.md) · [繁體中文](README.zh-TW.md)

</div>

A LangGraph multi-agent research system for Taiwan stocks: a supervisor fans out
technical / sentiment / fundamentals analysts **in parallel**, and synthesis
aggregates their findings with mandatory counter-arguments — but every LLM
conclusion must first survive a historical backtest of the same signal. A
conclusion that history has not validated is an opinion, not research.

> [!IMPORTANT]
> This project is for research and education only and is not investment advice.
> Price data comes from Yahoo and is re-pulled after the fact — it is not a PIT
> vintage snapshot. When a walk-forward fold has fewer than 10 trades, the run
> card explicitly marks the statistics as not representative.

## Measured baselines

- **Single research run** (2330, 2 years of data): 12 backtested trades from the
  same factor signals, 67% win rate, 3.14% expectancy per trade (net of costs),
  max drawdown -8.4%; only 1 of 3 signals fired that day → verdict `watch`
  (confidence 0.47).
- **Golden eval baseline** (10 historical Taiwan-market cut points): 5/10 (50%);
  all 10 static labels reconcile with recomputed Yahoo prices. This is an honest
  pre-improvement baseline, not a post-tuning performance claim.
- **Walk-forward baseline** (2330, 5 years): 15 folds, 8 OOS trades, 50% win
  rate, -0.44% expectancy per trade (net of costs). With fewer than 10 trades,
  the run card explicitly flags the statistics as not representative.

![Public API and Langfuse demo](docs/demo.gif)

## Capabilities at a glance

| Node | What it does | Current execution path |
| --- | --- | --- |
| technical | Multi-factor technical scoring with ATR risk levels | Programmatic snapshot; no LLM call |
| sentiment | Threads sentiment classification | Offline cache `data/sentiment/{symbol}.json`, never crawled live; LLM-backed lexicon classification |
| fundamental | Institutional flows / monthly revenue | FinMind open data; failures degrade into report notes |
| backtest | Point-in-time replay of the same signals | Causal factors, next-open entry, Taiwan cost model |
| reflection | Realized-return review (stock vs 0050) | Only evaluates past decisions that already have 20 future trading days |
| synthesis | Direction / confidence / rationale + mandatory counter-arguments | LLM (role: synthesis); numbers may only be cited via `{{fact.id}}` |

## Quick start

Requirements: Python 3.12+ and [uv](https://docs.astral.sh/uv/). The LLM layer
can be skipped entirely for offline runs.

```bash
git clone https://github.com/vincentxuu/stock-research-agent.git
cd stock-research-agent
uv sync
```

Run your first research report (offline rule-based path, no LLM spend):

```bash
STOCK_AGENT_NO_LLM=1 uv run stock-agent research 2330
```

When LLMs are enabled they are layered by role: LLM-backed analyst calls default
to `claude-haiku-4-5` and final synthesis defaults to `claude-sonnet-5`.
Technical, fundamental, and backtest remain programmatic snapshots — no extra
LLM calls just to be "multi-agent".

Every role walks the same provider chain and drops one level when a layer is
missing:

1. `ANTHROPIC_API_KEY` → Anthropic API
2. Local Claude Code CLI (`claude --print`, headless, tools disabled)
3. Analysts degrade to lexicons; synthesis degrades to a rule-based report

Model precedence: CLI flags → `STOCK_AGENT_ANALYST_MODEL` /
`STOCK_AGENT_SYNTHESIS_MODEL` → legacy `STOCK_AGENT_MODEL` → role defaults.
`STOCK_AGENT_NO_LLM=1` forces the offline path. Every decision JSON records the
resolved config and the provider/model/role that actually succeeded; a provider
failure never pretends to be a successful call.

### HTTP API and live demo

```bash
uv run uvicorn stock_agent.api:app --reload
```

Endpoints: `GET /health`, `POST /research`, interactive docs at `GET /docs`.
Cloudflare Containers live health check:
[`stock-research-agent.vincent-xu-work.workers.dev/health`](https://stock-research-agent.vincent-xu-work.workers.dev/health).
`/research` requires a Bearer token; the public service currently runs with
`STOCK_AGENT_NO_LLM=1` to avoid unexpected LLM spend. Docker and public
deployment boundaries are covered in [`docs/deployment.md`](docs/deployment.md).

## Deploy to Cloudflare

The public deployment targets Cloudflare Workers + Containers; health checks,
auth boundaries, and build details are documented in
[`docs/deployment.md`](docs/deployment.md). To verify the container locally:

```bash
docker build -t stock-research-agent .
docker run --rm -p 8080:8080 stock-research-agent
curl http://localhost:8080/health
```

## LLM trace and per-run cost

Decision artifact schema v3 records every logical LLM call's role/purpose/model,
provider attempts, sanitized failure type, latency, input/output/cache tokens,
and provider-reported cost. Failure messages, prompts, API keys, and
authorization headers never enter the trace.

Measured on 2026-08-22, default 2330 research run (no sentiment posts, so only
the synthesis call fired):

- provider/model: Claude CLI / `claude-sonnet-5`
- latency: 36.387s
- provider-reported usage: input 2, cache creation 1,419, output 2,151 tokens
- provider-reported total cost: **US$0.029088**
- [Langfuse trace (sanitized metadata)](https://jp.cloud.langfuse.com/project/cmqq0p2u9000aad0eqb0bvvfb/traces/3d98a4a1873f40f6b5f3beff86e53a6b)

This is one real execution sample, not a fixed-pricing promise. Inspect local
traces with:

```bash
uv run stock-agent trace runs/observability-smoke/<decision>.json
```

The Langfuse exporter uploads sanitized symbol/direction/call metadata,
usage, and cost — never prompts or report bodies. Set `LANGFUSE_PUBLIC_KEY` and
`LANGFUSE_SECRET_KEY` in the execution environment; self-hosted setups also set
`LANGFUSE_BASE_URL`. Missing credentials are logged as `credentials_missing`
and never block research. Locally you can put these in an ignored `.env`; the
CLI and FastAPI auto-load it without overriding same-named shell variables.
Credentials are validated against the host/project before upload; on success
the CLI prints the Langfuse trace URL and the artifact keeps `trace_id` and
`trace_url`.

Optional data sources:

- Sentiment: pre-fetch posts with threads-scraper into
  `data/sentiment/{symbol}.json` (`[{"text": ...}, ...]`)
- Flows/revenue: FinMind open data works without a token; set `FINMIND_TOKEN`
  for higher rate limits

## Why this project?

- **Three side projects converge into one agent tool ecosystem**:
  [swing-screener](https://github.com/vincentxuu) (Taiwan multi-factor technical
  scoring → `tools/indicators.py`), threads-scraper (Threads scraping →
  `tools/sentiment.py`), and pool / Signal Lottery (homegrown backtest engine →
  `tools/backtest.py`).
- **The Taiwan niche is deliberate**: US-stock LLM agent projects are saturated
  (TradingAgents has nearly 100k stars) while Taiwan equities remain empty on
  GitHub; institutional flows, margin trading, and disposition-stock regimes are
  depth a generic framework cannot provide.
- **Agent conclusions must be held accountable by backtests**: synthesis is
  forbidden from optimistic verdicts when expectancy is negative — this project
  is a systematic answer to the classic quant interview question "the backtest
  looks great but live trading loses money."

See `docs/similar-projects.md` for benchmarking against similar projects;
`docs/architecture.md` records the design decisions including "hand-written
agent loop vs LangGraph" trade-offs, trust boundaries, and current limitations.

## Run modes

| Mode | Best for | Entry point |
| --- | --- | --- |
| Local uv | Development and evaluation | [Quick start](#quick-start) |
| Docker | Single-container verification | `docker build -t stock-research-agent .` |
| Cloudflare Containers | Public demo / API | [Deploy to Cloudflare](#deploy-to-cloudflare) |

## How it works

```text
supervisor ─┬─▶ technical ──▶ backtest ──▶ reflection ─┐
            ├─▶ sentiment ──────────────┼─▶ synthesis ─▶ report + append-only runs/
            └─▶ fundamental ────────────┘  (counter-args)  (structured decision on disk)
            (three analysts fan out in parallel)
```

- **Parallel fan-out**: the three analysts execute in the same superstep, so
  latency is max() not sum() — contrast with TradingAgents' serial analyst chain
  (verifiable in its `graph/setup.py`).
- **Structured output**: every analyst returns a Pydantic model; the final
  decision (direction/confidence/rationale/counter-arguments) lands as
  timestamped append-only JSON under `runs/`, so the agent's judgments can be
  audited later.
- **Backtest accountability**: technical signals are replayed point-in-time
  before synthesis; when expectancy is negative, synthesis is forbidden from an
  optimistic verdict.
- **Price policy stays out of the LLM**: only a `buy_candidate` gets a 2-ATR
  stop and 2R target derived from signal-day ATR(14); the formula and policy ID
  land together on disk and can be replayed historically with identical rules.
- **Number citation stays out of the LLM**: the program first builds trusted
  structured scalars into an evidence snapshot with SHA-256 IDs; the LLM may
  only reference `{{fact.id}}` and an output guard expands ground truth. Bare
  numbers, unknown citations, or Chinese quantifiers reject the entire LLM prose
  in favor of the rule-based report, with validation results returned through
  the artifact and API.

## Why backtests lie (and how this project guards against it)

| Pitfall | Consequence | This project's handling |
|---|---|---|
| Look-ahead bias | Uses data impossible to know at signal time; inflated performance | All factors are causal series; close signals enter at the **next day's open** |
| Ignoring transaction costs | High-frequency strategies profit on paper, lose live | Built-in Taiwan cost model: fee 1.425‰ × 2 + securities transaction tax 3‰ on sells |
| Overlapping positions | The same price move counted repeatedly; inflated trade count and win rate | Positions never overlap; new signals during a holding period are ignored |
| Small-sample overconfidence | An "80% win rate" over 5 trades means nothing | Fewer than 10 trades raises an explicit warning and caps decision confidence |

## Walk-forward and run cards

`stock-agent walk-forward` uses a rolling 252-trading-day train window by
default, selects the score threshold inside train only by per-trade expectancy,
then freezes parameters and tests out-of-sample over 63 trading days. Test
windows do not overlap; signals must enter at the next open and complete their
full holding period within the same fold — truncated tail trades are never
counted short.

Each run produces a unique JSON in `run_cards/` containing the data SHA-256,
cost/window parameters, per-fold train/test metrics, OOS trade dates, and
summary warnings. Yahoo adjusted prices are re-pulled after the fact, not a PIT
vintage snapshot — the run card preserves that boundary too.

## Decision log and realized-return reflection

Research decisions land as timestamped append-only JSON; re-running the same
day never overwrites. On the next research run for the same symbol, the
reflection node evaluates only old decisions that already have 20 future trading
days: next-open entry, exit at the close of the 20th future session, with
identical entry/exit dates and Taiwan costs applied to both the stock and 0050.

Reports show net stock return, net 0050 return, alpha, and whether the original
`buy_candidate/watch/avoid` verdict was correct in absolute and alpha terms.
These are past results only; synthesis may use them to temper overconfidence
but must never treat them as current-period future data.

## Market scope

Focusing on Taiwan cash equities is a deliberate positioning choice, not a
technical limitation. The graph and backtest layers are market-agnostic; the
Taiwan futures extension (FinMind TaiwanFutures + futures cost model: futures
transaction tax 0.002%, no securities tax, margin leverage) is on the roadmap —
what is missing is a data source and cost model, not architectural change.

## Project status

- Current version: `0.1.0`; M0–M3 done, M4 in progress.
- Implemented: parallel three-analyst graph, backtest accountability node,
  deterministic ATR target/stop policy, golden eval, walk-forward/run cards,
  realized-return reflection, dual-model provider chain, Langfuse traces/cost,
  FastAPI, public Cloudflare Containers deployment, hash-addressed evidence
  snapshot, and numeric citation guard (artifact schema v3).
- Next: beyond the job-hunt mainline, the M4 backlog covers a Taiwan-specialized
  analyst, Taiwan futures extension, and a small LoRA project.

| Milestone | Status | Contents |
|---|---|---|
| M0 skeleton | ✅ | LangGraph graph + CLI + yfinance Taiwan data (`.TW`/`.TWO` fallback) |
| M1 three analysts in parallel | ✅ | technical / sentiment / fundamental fan out in one superstep, join edge fan-in |
| M2 backtest accountability | ✅ | Backtest node, Taiwan costs, PIT, decision persistence, deterministic ATR target/stop policy |
| M3 polish | ✅ | Eval, walk-forward, reflection, dual models, Langfuse traces/cost, FastAPI, public Cloudflare Containers deployment, and demo all complete |
| M4 trustworthy output | 🟨 | Hash-addressed evidence snapshot and numeric citation guard done; Taiwan events/flows deepening and Taiwan futures remain optional |

Detailed milestones and planning live in [PLAN.md](PLAN.md).

## Documentation

- [Architecture (design decisions and trust boundaries)](docs/architecture.md)
- [Deployment (Docker and Cloudflare boundaries)](docs/deployment.md)
- [Similar projects (benchmarking)](docs/similar-projects.md)
- [PLAN.md (milestones and backlog)](PLAN.md)

## Development

```bash
uv run pytest        # indicators, backtest/PIT eval, graph/API, risk policy, LLM trace/cost, prices, sentiment, flows
uv run ruff check .
STOCK_AGENT_NO_LLM=1 uv run python evals/run_eval.py
```

The golden runner re-pulls fixed historical ranges from Yahoo by default and
writes results to `evals/results/latest.json`; pass `--data-dir` with one OHLCV
CSV per symbol for fully offline reproduction.

## License

This project is licensed under the [MIT License](LICENSE).
