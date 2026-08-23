<div align="center">

# Stock Research Agent

**A backtest-accountable research agent for Taiwan equities.**

[![CI](https://github.com/vincentxuu/stock-research-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/vincentxuu/stock-research-agent/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Status](https://img.shields.io/badge/status-M4_done_M5%2FM7_in_progress-orange.svg)

[Quick start](#quick-start) · [Deploy](#deploy-to-cloudflare) · [Capabilities](#capabilities-at-a-glance) · [Architecture](#how-it-works) · [Backtest discipline](#why-backtests-lie-and-how-this-project-guards-against-it) · [Execution boundary](#research-to-paper-execution-boundary-m7) · [Docs](#documentation)

[English](README.md) · [繁體中文](README.zh-TW.md)

</div>

A LangGraph multi-agent research system for Taiwan stocks: a supervisor fans out
technical / sentiment / fundamental / chips / events analysts **in parallel**, and synthesis
reasons in English but emits Traditional Chinese only (OpenCC s2twp post-pass) with mandatory
counter-arguments — but every LLM conclusion must first survive a historical backtest of the
same signal. A conclusion that history has not validated is an opinion, not research.

On top of that, the project is evolving into a **Quant Research Copilot loop**:
research request → plan approval → verifiable sources → backtest
accountability → human review feedback — with immutable execution contracts
binding every approval to a content-addressed strategy hash. The Research
Agent never holds trading credentials.

> [!IMPORTANT]
> This project is for research and education only and is not investment advice.
> Price data comes from Yahoo and is re-pulled after the fact — it is not a PIT
> vintage snapshot. When a walk-forward fold has fewer than 10 trades, the run
> card explicitly marks the statistics as not representative. The execution
> contract chain allows paper environments only — any live approval is rejected
> at construction (`PromotionForbiddenError`); platform credentials live only in
> the Execution Gateway and never enter the Research Agent's context.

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
| planning | Research request → schema-valid execution plan | Deterministic routing; unapproved plans run no external search or high-cost models |
| technical | Multi-factor technical scoring with ATR risk levels | Programmatic snapshot; no LLM call |
| sentiment | Threads sentiment classification | Offline cache `data/sentiment/{symbol}.json`, never crawled live; LLM-backed lexicon classification |
| fundamental | Institutional flows / monthly revenue | FinMind open data; failures degrade into report notes |
| documents | External document evidence (earnings calls / news) | Fetched only when an approved plan asks; snippets are candidates, quote spans are verified before citation |
| backtest | Point-in-time replay of the same signals | Causal factors, next-open entry, Taiwan cost model (equity and index futures) |
| reflection | Realized-return review (stock vs 0050) | Only evaluates past decisions that already have 20 future trading days |
| synthesis | Direction / confidence / rationale + mandatory counter-arguments | LLM (role: synthesis); numbers may only be cited via `{{fact.id}}` |
| evaluation_gate | Eight hard gates over the strategy artifact | Pure rules, fail-closed; no LLM may write a gate boolean |
| approval_gate | Human approval interrupt before any platform dispatch | Only wired when an execution dispatcher is configured; resume must be a paper-only `ApprovalDecision` bound to this run's artifact + evaluation ids |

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

With a research objective and an execution plan (plans containing external
search or high-cost models are refused at the boundary without
`--approve-plan`):

```bash
STOCK_AGENT_NO_LLM=1 uv run stock-agent research 2330 \
  --objective "assess swing risk over the next 20 sessions" \
  --max-cost 0.5 --approve-plan
```

The Quant review loop — score a persisted run and list its review history:

```bash
uv run stock-agent review runs/2330-<timestamp>.json \
  --reviewer quant --verdict accept --score citation_correctness=1.0
uv run stock-agent reviews <run_id>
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

Endpoints: `GET /health`, `POST /research`, the review loop at
`POST /research/{run_id}/reviews` and `GET /research/{run_id}/reviews`,
interactive docs at `GET /docs`. Cloudflare Containers live health check:
[`stock-research-agent.vincent-xu-work.workers.dev/health`](https://stock-research-agent.vincent-xu-work.workers.dev/health).
`/research` requires a Bearer token; the public service currently runs with
`STOCK_AGENT_NO_LLM=1` to avoid unexpected LLM spend. Docker and public
deployment boundaries are covered in [`docs/deployment.md`](docs/deployment.md).

## Demo: three run modes (M5.5)

| Mode | What runs | When to use |
| --- | --- | --- |
| Live data demo | Real LLM + live yfinance / FinMind / web search via `stock-agent research` | Daily research; needs network, credentials, and stable upstream APIs |
| **Fixed replay demo** | The full loop offline: frozen `2026-08-21` data snapshot, deterministic template synthesis, zero LLM spend | Interviews / stage demos — upstream flakiness cannot break it |
| Public no-LLM deployment | Cloudflare Containers with `STOCK_AGENT_NO_LLM=1` | Public API visitors get rule-based reports only |

The fixed replay demo walks 需求 → plan → 人工批准 → tools／來源 → PIT 回測 →
citation 報告 → Quant reject → 補證據 revision → sanitized review summary in
seconds, fully deterministic:

```bash
uv run stock-agent demo --store-dir /tmp/demo-smoke
```

Every step prints a section header; fixtures live in `evals/demo_fixtures/`,
and review comments stay in the append-only store — never in prompts.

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
- Taiwan index futures: FinMind TaiwanFuturesDaily near-month contracts,
  including open interest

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
- **Collaboration and execution need contracts, not prompts**: plans require
  approval, sources must be verifiable, reviews leave an audit trail, and
  trading capability plus credentials never reach the agent — all enforced by
  structured contracts, not prompt suggestions.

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
supervisor ─▶ planning ─┬─▶ technical ──▶ backtest ──▶ reflection ─┐
                        ├─▶ sentiment ──────────────────┼─▶ synthesis ─▶ evaluation_gate ─┬─▶ report + append-only runs/
                        ├─▶ chips ──────────────────────┤  (counter-args)   (8 hard gates, │
                        ├─▶ events ─────────────────────┘                    fail-closed)  │
                        └─▶ documents (external fetch only if the approved plan asks)        ▼
                        (analysts fan out in parallel)          approval_gate — M7.2, only when an
                                                                execution dispatcher is wired: human
                                                                interrupt → ApprovalDecision → dispatch
```

- **Parallel fan-out**: the five analysts plus the documents node execute in the same superstep, so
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
- **Unapproved plans spend nothing**: the planning node builds the plan and
  checks its budget before any analyst runs; plans containing external search or
  high-cost models fail closed at the boundary without `--approve-plan`, with
  the reason recorded through the error channel.

## Research plans and the human review loop (M5)

- **Execution-plan contract**: every run first produces a schema-valid
  `ResearchPlan` — the tools it will run, why, the data period, the estimated
  LLM budget, and degradation paths. Routing is deterministic: only questions
  that need event/news evidence schedule document search; a technical question
  never invokes sentiment or fundamentals tools for no reason. Unknown tools,
  over-budget runs, and unapproved plans all fail closed at the boundary.
- **Verifiable document sources**: search snippets are candidates only; a
  source enters a report only after a full fetch recorded as a content-addressed
  `ResearchDocument` (including failures — gaps stay visible, never filled in
  by the model). Document text is always treated as untrusted: only verbatim
  quote spans verified against the source may reach LLM-visible output, with
  SSRF and prompt-injection boundaries enforced in the adapter layer.
- **Append-only reviews**: a quant grades any run via `stock-agent review` or
  the API with accept/revise/reject plus reason codes and scores; original
  reports are never overwritten and revisions chain lineage through
  `parent_run_id`/`review_id`. The next research run for the same symbol reads
  only sanitized aggregates (verdict distribution, common reject reasons) —
  free-text feedback is never promoted into system instructions.
- **Agent eval harness**: golden cases expand from "direction hit" into five
  categories — tool routing, citation validity, number groundedness, failure
  recovery, usefulness. Citation/permission/negative-expectancy invariants must
  pass 100%; regressions may not hide behind an average score.

## Research-to-Paper execution boundary (M7)

The goal is to demonstrate the full
`Research Agent → deterministic validation → human review → paper execution →
monitoring` chain while execution capability and credentials **never enter the
Research Agent**:

```text
StrategyArtifact ──(artifact_id)──▶ ApprovalDecision ──(environment)──▶ ExecutionGateway
       \                                /
        \──── (EvaluationReport.evaluation_id) ────/
```

- **Content addressing**: any change to a `StrategyArtifact`'s code /
  parameters / universe / data snapshot / dependencies produces a new SHA-256 —
  approvals pointing at the old hash die immediately, and the Gateway re-verifies
  both hashes before every dispatch.
- **Hard gates, fail-closed**: eight gates (citation, PIT, OOS, cost realism,
  sample size, drawdown, reproducibility, code policy) are judged by a
  deterministic evaluator. Insufficient evidence equals fail; neither the LLM
  nor a reviewer can flip a fail to pass — the only legal path is revision and
  re-evaluation.
- **Paper-only**: in M7.1, constructing any `live` approval raises
  `PromotionForbiddenError` — paper→live promotion is structurally impossible
  and requires a fresh dual-review flow. Paper grants are short-lived (≤24h),
  strictly capability-scoped, and pinned to the evaluation/approval hashes.
- **Capability boundary**: the Research Agent holds exactly
  compile/backtest/read; deploy_paper / stop / cancel_orders / liquidate are
  gateway-only. Platform credentials exist only in the Execution Gateway;
  timeouts go to reconciliation, never blind retry.
- **Platform adapters**: the first `QuantConnectAdapter` supports compile and
  backtest only (backtest records land under `runs/qc/`, credential-free), plus
  a PaperMonitor for paper-vs-backtest envelope comparison;
  `ShioajiSimulationAdapter` uses an SDK seam (shioaji is not a dependency),
  callback-only quotes/fills, independent ledger reconciliation, and
  credential/error redaction. The limitations of QuantConnect paper (no
  slippage by default, market orders fill instantly and completely) are spelled
  out in [`docs/quantconnect-api-notes.md`](docs/quantconnect-api-notes.md).

Contract details live in [`docs/m7.1-contracts.md`](docs/m7.1-contracts.md).

## Why backtests lie (and how this project guards against it)

| Pitfall | Consequence | This project's handling |
|---|---|---|
| Look-ahead bias | Uses data impossible to know at signal time; inflated performance | All factors are causal series; close signals enter at the **next day's open** |
| Ignoring transaction costs | High-frequency strategies profit on paper, lose live | Built-in Taiwan cost model: fee 1.425‰ × 2 + securities transaction tax 3‰ on sells; futures use a both-sides tax of 0.002% |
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

Focusing on Taiwan is a deliberate positioning choice, not a technical
limitation. The graph and backtest layers are market-agnostic: the Taiwan
futures extension is complete — a FinMind TaiwanFuturesDaily near-month data
source plus a futures cost model (both-sides transaction tax of 0.002%, no
securities tax, TXF=200/MXF=50 contract multipliers, margin-leveraged return
labeling) — while the equity backtest path remains byte-for-byte unchanged.

## Project status

- Current version: `0.1.0`; M0–M4 done, the M5 Copilot loop and M7 execution
  boundary are in progress.
- Implemented: parallel five-analyst graph (+ documents), backtest accountability node,
  deterministic ATR target/stop policy, golden eval, walk-forward/run cards,
  realized-return reflection, dual-model provider chain, Langfuse traces/cost,
  FastAPI, public Cloudflare Containers deployment, hash-addressed evidence
  snapshot, numeric citation guard (schema v3), Taiwan futures data source and
  cost model, execution-plan contract with approval gate, verifiable document
  sources, append-only review loop, agent eval harness, M7.1 execution
  contracts + evaluation gate, the M7.2 human-approval interrupt wired into the
  graph (`approval_gate`: sanitized interrupt → hash-bound paper-only
  ApprovalDecision → Gateway dispatch behind an injected seam), QuantConnect
  compile/backtest adapter + paper grant/monitor, and a first Shioaji simulation
  adapter.
- Next: a manual walkthrough of the QuantConnect platform flow (see
  `docs/dispatch-platform-setup.md`).

| Milestone | Status | Contents |
|---|---|---|
| M0 skeleton | ✅ | LangGraph graph + CLI + yfinance Taiwan data (`.TW`/`.TWO` fallback) |
| M1 three analysts in parallel | ✅ | technical / sentiment / fundamental fan out in one superstep, join edge fan-in |
| M2 backtest accountability | ✅ | Backtest node, Taiwan costs, PIT, decision persistence, deterministic ATR target/stop policy |
| M3 polish | ✅ | Eval, walk-forward, reflection, dual models, Langfuse traces/cost, FastAPI, public Cloudflare Containers deployment, and demo all complete |
| M4 trustworthy output + futures + TW-native analysts | ✅ | Hash-addressed evidence snapshot, numeric citation guard (schema v3); FinMind TaiwanFuturesDaily + futures cost model; chips analyst (institutional flows / margin / borrow) + event monitor (disposition / dividend / conference) wired as parallel analysts; synthesis reasons in English and emits Traditional-Chinese-only reports with an OpenCC s2twp post-pass |
| M5 Copilot loop | ✅ | Execution-plan contract, verifiable document sources, review loop, agent eval harness, offline demo scenario, and the two-phase plan/execute API — responses now also carry the chips/events analysts, document bundle, and the artifact + 8-gate evaluation verdict |
| M7 execution boundary | 🟨 | M7.1 contracts + evaluation gate done; QuantConnect and Shioaji simulation adapters at first version |

Detailed milestones and planning live in [PLAN.md](PLAN.md).

## Documentation

- [Architecture (design decisions and trust boundaries)](docs/architecture.md)
- [M7.1 Execution contracts (contract details)](docs/m7.1-contracts.md)
- [QuantConnect API notes (paper limitations and semantics)](docs/quantconnect-api-notes.md)
- [Dispatch platform setup (QC / Shioaji 申請與憑證)](docs/dispatch-platform-setup.md)
- [Deployment (Docker and Cloudflare boundaries)](docs/deployment.md)
- [Similar projects (benchmarking)](docs/similar-projects.md)
- [PLAN.md (milestones and backlog)](PLAN.md)

## Development

```bash
uv run pytest        # indicators, backtest/PIT eval, graph/API, risk policy, LLM trace/cost, prices, sentiment, flows, futures, planning/reviews/execution contracts
uv run ruff check .
STOCK_AGENT_NO_LLM=1 uv run python evals/run_eval.py
```

The golden runner re-pulls fixed historical ranges from Yahoo by default and
writes results to `evals/results/latest.json`; pass `--data-dir` with one OHLCV
CSV per symbol for fully offline reproduction.

## License

This project is licensed under the [MIT License](LICENSE).
