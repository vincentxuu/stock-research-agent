# QuantConnect Cloud API — Research Notes for Adapter Implementation

Researched 2026-08-23 from QuantConnect's official documentation (site + its public source repo
[QuantConnect/Documentation](https://github.com/QuantConnect/Documentation), `master` branch).
All endpoint shapes below are quoted from the official API Reference pages.

Base URL: `https://www.quantconnect.com/api/v2/` — all operations are **HTTP POST** with JSON bodies
(the official lean-cli client uses GET for some read calls; POST works for all documented endpoints).
Source: https://www.quantconnect.com/docs/v2/cloud-platform/api-reference/authentication

## 1. Authentication

Source: https://www.quantconnect.com/docs/v2/cloud-platform/api-reference/authentication

Every request is authenticated with **Basic auth over a time-stamped SHA-256 hash of the API token**
(no raw token ever sent). Credentials come from https://www.quantconnect.com/settings/ (`QC_USER_ID`, `QC_API_TOKEN`).

```
timestamp = int(unix_seconds)
hash      = sha256(f"{API_TOKEN}:{timestamp}").hexdigest()
auth      = base64(f"{USER_ID}:{hash}")
headers   = { "Authorization": f"Basic {auth}", "Timestamp": str(timestamp) }
```

- 401 response = key missing, invalid, **or timestamp too old** ("nonce" behavior; keep client clock in sync).
- Verification endpoint: **POST `/authenticate`** — empty body `{}`; success → `{"success": true}`.
  (Docs name it `/authenticate`; older references call it `/authentication` — UNVERIFIED which alias actually responds.)
- Everything below is API-only (no browser session/cookies involved). Browser-only surfaces: IDE,
  results viewer web pages, reports rendering.

## 2. Project lifecycle

Sources: https://www.quantconnect.com/docs/v2/cloud-platform/api-reference/project-management ,
https://www.quantconnect.com/docs/v2/cloud-platform/projects

**Create — POST `/projects/create`**

```json
// request
{ "name": "string", "language": "Py", "organizationId": "<optional; defaults to preferred org>" }
```
`language` enum: `'C#' | 'Py'` only (Python = `"Py"`). Response: `{ projects: [Project], versions: [LeanVersion], success, errors }`.
Key `Project` fields: `projectId` (int, e.g. 23456789), `organizationId`, `name`, `language`, `created`, `modified`,
`leanVersionId`, `parameters`, `libraries`, `description`.

**Read/list — POST `/projects/read`**
```json
{ "projectId": 23456789 }        // one project
{ "start": 0, "end": 100 }       // or a paged list (omit projectId)
```

**Update — POST `/projects/update`** (name/description/etc.), **Delete — POST `/projects/delete`** `{ projectId }`.
Organization constraint: projects live inside an organization; create defaults to your *preferred* organization.
Free tier has 1 organization; multiple orgs require paid tiers (https://www.quantconnect.com/docs/v2/cloud-platform/organizations).

Files must be pushed before compiling: POST `/files/create|read|update|delete|patch`
(https://www.quantconnect.com/docs/v2/cloud-platform/api-reference/file-management).

## 3. Compile

Sources: https://www.quantconnect.com/docs/v2/cloud-platform/api-reference/compiling-code

**Create job — POST `/compile/create`**
```json
// request
{ "projectId": 23456789 }
// response
{ "compileId": "5d1f2cba...-173e04...", "state": "InQueue", "parameters": [...], "success": true, "errors": [] }
```
`state` enum: `InQueue | BuildSuccess | BuildError`. Asynchronous — always poll.

**Poll — POST `/compile/read`**
```json
// request
{ "projectId": 23456789, "compileId": "5d1f2cba..." }
// response
{ "compileId": "...", "state": "BuildSuccess", "logs": ["string"], "success": true, "errors": [] }
```
Compile errors/logs come back in the **`logs` string array** of `/compile/read` when `state == BuildError`;
request-level failures surface via top-level `success:false` + `errors[]`. Poll until state is terminal.

## 4. Backtest

Sources: https://www.quantconnect.com/docs/v2/cloud-platform/api-reference/backtest-management

**Create — POST `/backtests/create`**
```json
{ "projectId": 23456789, "compileId": "5d1f2cba...",
  "backtestName": "New Backtest",
  "parameters": { "key": 0 } }
```
Requires a successful compileId. Parameters are passed per-backtest as a JSON object.
Response contains the full `BacktestResult` object (see Read).

**Poll status — POST `/backtests/read`** `{ projectId, backtestId }`
Returns `backtest: BacktestResult` including:
- `status` (string, e.g. `"Completed."`, `"In Queue..."`, `"In Progress..."`, `"Runtime Error"`),
  `completed` (bool), `progress` (0–1), `error`, `stacktrace`, `hasInitializeError`
- `statistics` — final summary metrics dict (strings): Sharpe/Sortino/PSR, Alpha/Beta, Compounding Annual Return,
  Drawdown, Net Profit, Win/Loss Rate, Total Fees, Estimated Strategy Capacity, Portfolio Turnover, ...
- `runtimeStatistics` — live-updating dict (Equity, Fees, Holdings, Net Profit, Return, Volume, ...)
- `totalPerformance.tradeStatistics` / `.portfolioStatistics` — typed numeric stats
- `charts` — chart names present (fetch series via chart endpoint)

**Equity curve / charts — POST `/backtests/chart/read`**
```json
{ "projectId": ..., "backtestId": ..., "name": "Strategy Equity",
  "count": 100, "start": 1717801200, "end": 1743462000 }   // unix seconds, count = #points
```
Response either `{ progress, status: "loading", success: true }` (still generating) or
`ReadChartResponse { chart: { name, chartType, series: { name, unit, index, values, seriesType, ... } }, success }`.
Series `values` are in ascending time order. Chart `"Strategy Equity"` gives the equity curve.

**Orders — POST `/backtests/orders/read`**
```json
{ "start": 0, "end": 100, "projectId": ..., "backtestId": ... }   // end-start <= 100 (paged)
```
Response `{ orders: [Order], length, ... }`; each order has fills in `events[]`
(status/fillPrice/fillQuantity/orderFeeAmount), `type`/`status` numeric enums (documented on page).

**Closed trades — POST `/backtests/trades/read`** — same paging shape;
returns `trades[]` with entry/exit price & time, profitLoss, totalFees, mae/mfe, orderIds.

**List — POST `/backtests/list`** `{ projectId, includeStatistics }` → summaries incl. sharpeRatio, drawdown,
netProfit, status, progress, parameterSet.
**Update — POST `/backtests/update`** (name/note only); **Delete — POST `/backtests/delete`**.

Versioning: backtests pin the project's LEAN version at compile time via the project's `leanVersionId`
(see `/lean/versions/read` for available versions). No documented per-backtest data-version pinning — UNVERIFIED beyond this.

Backtest logs: **no documented REST endpoint returns backtest runtime logs** (only compile logs and live logs exist).
Runtime errors come via `error`/`stacktrace` fields. UNVERIFIED whether an undocumented log endpoint exists.

## 5. Paper trading (summary — later phases)

Sources: https://www.quantconnect.com/docs/v2/cloud-platform/api-reference/live-management ,
https://www.quantconnect.com/docs/v2/cloud-platform/live-trading/brokerages/quantconnect-paper-trading

Deploying paper trading = creating a **live algorithm** with the QuantConnect paper brokerage:

**POST `/live/create`** requires `versionId` ("-1" = master), `projectId`, `compileId`, `nodeId` (a live node),
`brokerage` config, `dataProviders`. Paper brokerage settings:
```json
{ "id": "QuantConnectBrokerage", "holdings": [], "cash": [{ "amount": 100000, "currency": "USD" }] }
```
Fills are simulated by LEAN (DefaultBrokerageModel if no model set in code); market orders fill immediately,
bid/ask spread used when available. Requires a live-trading node allocation (paid tier).

Reading (all POST): `/live/read` (stats/portfolio/orders/trades/insights/charts variants),
`/live/logs/read` `{ format:"json", projectId, algorithmId (deployId "L-…"), startLine, endLine, deploymentLogs }`
→ `{ logs[], length, deploymentOffset }`; `/live/list` → running deployments w/ status, equity, launched/stopped, error.
Stop/liquidate: `/live/update/stop`, `/live/update/liquidate`. Commands: `/live/commands/create|broadcast`.
Heartbeat: no dedicated heartbeat endpoint documented — liveness inferred from `/live/list` status / `/live/read` — UNVERIFIED.

Paper trading only exists for assets with a live data provider; **DefaultBrokerageModel applies no slippage**
in backtests or paper trading unless a slippage model is set in algorithm code.

## 6. Rate limits & quotas

Sources: https://www.quantconnect.com/docs/v2/cloud-platform/organizations/resources ,
https://www.quantconnect.com/docs/v2/cloud-platform/organizations/resources#12-Project-Workspace-Quotas

- Concurrency is bounded by the org's **backtesting node count**: more nodes = more concurrent backtests.
  First org includes one free B-MICRO node: **20-second launch delay** + **200 backtests/day cap**
  (lifted on paid tiers). CPU nodes are fair-use; GPU nodes shared max 3 members.
- Live deployments need one live-trading node each (paper trading included).
- Project workspace storage quota by tier: Free 1 GB … Institution 100 GB (logs/backtest results count toward it).
- **No published numeric request rate limit on api/v2 itself** — UNVERIFIED; etiquette from official tooling:
  lean-cli polls backtest status every ~10 s (lean-cli `cloud_runner.py`). Poll `/compile/read` and
  `/backtests/read` on multi-second intervals; respect the timestamp-nonce auth (don't reuse timestamps).

## 7. What the API does NOT offer (as far as docs show)

- **Direct Taiwan broker connectivity**: supported cloud brokerages are QC Paper Trading, IB, TradeStation,
  Tastytrade, Public, Alpaca, Schwab, Webull, Binance*, Bybit, Tradier, Kraken, Coinbase, Bitfinex, dYdX,
  Terminal Link, Bloomberg FIX, SSC Eze, TT, Wolverine, Oanda (+ Samco/Zerodha models) — no TW broker
  (Yuanta/Fubon/KGI/SinoPac etc.) appears anywhere in the supported lists
  (https://www.quantconnect.com/docs/v2/cloud-platform/live-trading/brokerages ;
  new brokerages accepted only via contact: .../brokerages/unsupported-brokerages).
- **Backtest runtime logs over REST** (only compile logs + live logs endpoints exist — see §4).
- **Slippage in paper trading by default**: DefaultBrokerageModel applies zero slippage; slippage modeling
  must be configured in algorithm code (SetSlippageModel), not via API/deployment options.
- No synchronous execution mode: compile and backtest are async-only; no websocket/streaming API documented.

## Adapter implications

1. **Auth transport**: implement the timestamped-hash Basic header helper exactly as §1 (stateless, no login
   round-trip); refresh timestamp per request; treat 401 as clock-skew/bad-token signal. Verify with `/authenticate`
   at startup.
2. **Operation mapping**:
   - `create_project` → `/projects/create` (language `"Py"`) ; `list_projects` → `/projects/read` (paged).
   - `push_code` → `/files/create|update` then `compile` → `/compile/create` + poll `/compile/read` until terminal state.
   - `run_backtest` → `/backtests/create` (with parameters dict) ; `poll` → `/backtests/read` (`completed`/`progress`);
     `read_results` → statistics from `/backtests/read` + equity via `/backtests/chart/read` ("Strategy Equity")
     + orders via `/backtests/orders/read` (page by 100).
3. Polling: 5–10 s intervals like lean-cli; cap daily backtests on free tier (200/day, 20 s launch delay).
4. Open questions: exact `/authenticate` vs `/authentication` path; whether backtest logs are retrievable
   through an undocumented endpoint; effective api/v2 request-rate ceiling; per-backtest LEAN version pinning
   semantics (project-level `leanVersionId` only).
