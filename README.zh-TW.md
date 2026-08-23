<div align="center">

# Stock Research Agent

**A backtest-accountable research agent for Taiwan equities.**

[![CI](https://github.com/vincentxuu/stock-research-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/vincentxuu/stock-research-agent/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Status](https://img.shields.io/badge/status-M4_done_M5%2FM7_in_progress-orange.svg)

[快速開始](#quick-start) · [部署](#部署到-cloudflare) · [核心能力](#核心能力一覽) · [架構](#運作方式) · [回測紀律](#為什麼回測會騙人以及本專案如何防) · [執行邊界](#research-to-paper-執行邊界m7) · [文件](#documentation)

[English](README.md) · [繁體中文](README.zh-TW.md)

</div>

LangGraph multi-agent 台股研究系統：Supervisor **平行**派遣技術面 / 輿情 / 基本面 / 籌碼 / 事件五位
analyst，Synthesis 以英文內部推理、輸出繁體中文報告（OpenCC s2twp 後處理）並強制產生
反方論點——而每個 LLM 結論都要先過「同款訊號的歷史回測」這一關。沒被歷史驗證
過的結論只是意見，不是研究。

在此之上，本專案正朝 **Quant Research Copilot 閉環**演進：研究需求 → 執行計畫人工
批准 → 可驗證來源 → 回測問責 → 人工審查回饋；並以不可變的執行契約把「批准」綁到
內容定址的 strategy hash 上——但 Research Agent 永遠不持有下單憑證。

> [!IMPORTANT]
> 本專案僅供研究與教學，不構成投資建議。行情取自 Yahoo 事後重拉，不是 PIT vintage
> snapshot；walk-forward 交易數低於 10 時 run card 會明確標示「統計不具代表性」。
> 執行契約鏈僅允許 paper 環境——任何 live approval 在建構時即被拒絕
> （`PromotionForbiddenError`）；平台憑證只存在於 Execution Gateway，永不進入
> Research Agent 的 context。

## 實測基準

- **單次研究**（2330，2 年資料）：同款因子訊號回測 12 筆、勝率 67%、單筆期望值
  3.14%（含成本）、最大回撤 -8.4%；當日僅觸發 1/3 訊號 → 結論 `watch`（信心 0.47）。
- **Golden eval baseline**（10 個台股歷史切點）：5/10（50%）；10/10 靜態 labels 與
  Yahoo 行情重算一致。這是改進前的誠實基準，不是已調參後的績效宣稱。
- **Walk-forward baseline**（2330，5 年）：15 folds、OOS 8 筆、勝率 50%、單筆期望值
  -0.44%（含成本）。交易數低於 10，run card 會明確標示「統計不具代表性」。

![Public API and Langfuse demo](docs/demo.gif)

## 核心能力一覽

| 節點 | 做什麼 | 執行路徑 |
| --- | --- | --- |
| planning | 研究需求 → schema-valid 執行計畫 | deterministic routing；未核准計畫不執行外部搜尋或高成本模型 |
| technical | 台股多因子技術評分與 ATR 風險位態 | 程式化快照，不呼叫 LLM |
| sentiment | Threads 輿情分類 | 離線快取 `data/sentiment/{代號}.json`，絕不 live 爬；LLM-backed lexicon 分類 |
| fundamental | 法人籌碼／月營收 | FinMind 開放資料；失敗降級成 report notes |
| documents | 外部文件證據（法說／新聞） | 只在核准計畫要求時 fetch；snippet 只是候選，quote span 驗證後才可引用 |
| backtest | 同款訊號 point-in-time 重放 | causal 因子、次日開盤進場、台股成本模型（現貨與台指期） |
| reflection | 已實現報酬反思（個股 vs 0050） | 只評估已有 20 個未來交易日的舊決策 |
| synthesis | 方向／信心／理由＋強制反方論點 | LLM（role: synthesis），數字只能引用 `{{fact.id}}` |
| evaluation_gate | 8 道 hard gates 評估 strategy artifact | 純規則 fail-closed；LLM 不可寫 gate boolean |
| approval_gate | 平台 dispatch 前的人工批准 interrupt | 僅在接上 execution dispatcher 時接入圖；resume 必須是綁定此 run artifact＋evaluation id 的 paper-only `ApprovalDecision` |

## Quick start

需求：Python 3.12+ 與 [uv](https://docs.astral.sh/uv/)。LLM 層可完全離線跳過。

```bash
git clone https://github.com/vincentxuu/stock-research-agent.git
cd stock-research-agent
uv sync
```

跑第一次研究（離線規則式路徑，不花 LLM 費用）：

```bash
STOCK_AGENT_NO_LLM=1 uv run stock-agent research 2330
```

帶研究目標與執行計畫（計畫含外部搜尋或高成本模型時，未加 `--approve-plan`
會在邊界被拒絕執行）：

```bash
STOCK_AGENT_NO_LLM=1 uv run stock-agent research 2330 \
  --objective "評估未來 20 個交易日的波段風險" \
  --max-cost 0.5 --approve-plan
```

Quant 審查迴圈——對已落盤的 run 打分、列出審查紀錄：

```bash
uv run stock-agent review runs/2330-<timestamp>.json \
  --reviewer quant --verdict accept --score citation_correctness=1.0
uv run stock-agent reviews <run_id>
```

啟用 LLM 時依 role 分層：LLM-backed analyst call 預設 `claude-haiku-4-5`，
最終 synthesis 預設 `claude-sonnet-5`。技術面、基本面與回測仍是程式化快照，
不會為了「多 agent」而多呼叫 LLM。

每個 role 都走同一 provider chain，缺一層就降一層：

1. `ANTHROPIC_API_KEY` → Anthropic API
2. 本機 Claude Code CLI（`claude --print`，headless、工具停用）
3. analyst 降級 lexicon；synthesis 降級規則式報告

模型優先序是 CLI flags → `STOCK_AGENT_ANALYST_MODEL` / `STOCK_AGENT_SYNTHESIS_MODEL`
→ 舊版 `STOCK_AGENT_MODEL` → role defaults。`STOCK_AGENT_NO_LLM=1` 可強制離線路徑。
每份決策 JSON 都保留 resolved config 與實際成功的 provider/model/role，provider 失敗不會假裝成功呼叫。

### HTTP API 與線上 demo

```bash
uv run uvicorn stock_agent.api:app --reload
```

端點：`GET /health`、`POST /research`、審查迴圈 `POST /research/{run_id}/reviews`
與 `GET /research/{run_id}/reviews`、互動文件 `GET /docs`。Cloudflare Containers
線上健康檢查：
[`stock-research-agent.vincent-xu-work.workers.dev/health`](https://stock-research-agent.vincent-xu-work.workers.dev/health)。
`/research` 需要 Bearer token；公開服務目前以 `STOCK_AGENT_NO_LLM=1`
避免未預期的 LLM 費用。Docker 與公開部署邊界見
[`docs/deployment.md`](docs/deployment.md)。

## Demo：三種運行模式（M5.5）

| 模式 | 跑什麼 | 適用場景 |
| --- | --- | --- |
| Live data demo | 真 LLM＋即時 yfinance / FinMind / web search（`stock-agent research`） | 日常研究；需網路、憑證與上游 API 穩定 |
| **固定 replay demo** | 離線跑完整循環：凍結的 `2026-08-21` 資料快照、deterministic 模板 synthesis、零 LLM 費用 | 面試／現場演示——上游不穩也不會開天窗 |
| 公開 no-LLM 部署 | Cloudflare Containers＋`STOCK_AGENT_NO_LLM=1` | 公開 API 訪客只拿到規則式報告 |

固定 replay demo 在數秒內離線走完 需求 → plan → 人工批准 → tools／來源 → PIT 回測 →
citation 報告 → Quant reject → 補證據 revision → sanitized review summary，完全 deterministic：

```bash
uv run stock-agent demo --store-dir /tmp/demo-smoke
```

每一步都會印出區塊標頭；fixtures 在 `evals/demo_fixtures/`，
review 自由評論只進 append-only 儲存——永不進 prompt。

## 部署到 Cloudflare

公開部署走 Cloudflare Workers + Containers，健康檢查、auth 邊界與建置細節見
[`docs/deployment.md`](docs/deployment.md)。本機容器驗證：

```bash
docker build -t stock-research-agent .
docker run --rm -p 8080:8080 stock-research-agent
curl http://localhost:8080/health
```

## LLM trace 與單次成本

決策 artifact schema v3 保留每個 logical LLM call 的 role/purpose/model、provider attempts、
sanitized failure type、latency、input/output/cache tokens 與 provider-reported cost。失敗訊息、
prompt、API keys 與 authorization 不會被放進 trace。

2026-08-22 實測 2330 預設研究（無輿情貼文，因此僅有 synthesis call）：

- provider/model：Claude CLI / `claude-sonnet-5`
- latency：36.387s
- provider-reported usage：input 2、cache creation 1,419、output 2,151 tokens
- provider-reported total cost：**US$0.029088**
- [Langfuse trace（sanitized metadata）](https://jp.cloud.langfuse.com/project/cmqq0p2u9000aad0eqb0bvvfb/traces/3d98a4a1873f40f6b5f3beff86e53a6b)

這是一次實際執行樣本，不是固定定價承諾。可用下列指令查看本地 trace：

```bash
uv run stock-agent trace runs/observability-smoke/<decision>.json
```

Langfuse exporter 已接線，會上傳 sanitized symbol/direction/call metadata/usage/cost，不上傳
prompt 或報告內文。需在執行環境設定 `LANGFUSE_PUBLIC_KEY`、`LANGFUSE_SECRET_KEY`，
自建環境另設 `LANGFUSE_BASE_URL`。未設 credentials 時會明確記錄
`credentials_missing`，不會阻斷研究。
本機可將變數寫入已忽略的 `.env`；CLI 與 FastAPI 會自動載入，但不會覆蓋
同名的 shell 環境變數。
上傳前會先驗證 host/project credentials；成功時 CLI 直接印出 Langfuse
trace URL，artifact 也會保留 `trace_id` 與 `trace_url`。

選配資料源：

- 輿情：用 threads-scraper 預抓貼文，存成 `data/sentiment/{代號}.json`（`[{"text": ...}, ...]`）
- 籌碼/營收：FinMind 開放資料，免 token 可用，設 `FINMIND_TOKEN` 提高流量上限
- 台指期：FinMind TaiwanFuturesDaily 近月契約，含未平倉量

## 為什麼有這個專案？

- **收斂三個 side project 成 agent 工具生態系**：
  [swing-screener](https://github.com/vincentxuu)（台股多因子技術評分 → `tools/indicators.py`）、
  threads-scraper（Threads 輿情抓取 → `tools/sentiment.py`）、
  pool / Signal Lottery（自建回測引擎經驗 → `tools/backtest.py`）。
- **台股利基是刻意定位**：美股 LLM agent 專案已飽和（TradingAgents 近 10 萬星），
  台股在 GitHub 上仍是空白；法人籌碼、融資融券、處置股制度是通用框架給不了的深度。
- **agent 的結論必須被回測問責**：期望值為負時 synthesis 被禁止給出樂觀結論——
  這是對「回測很好但實盤虧損」這道量化面試經典題的系統性回答。
- **協作與執行要有契約，不是靠提示詞**：計畫要批准、來源要可驗證、審查要留痕、
  下單能力與憑證永遠不進 agent——這些都以結構化契約強制，不是 prompt 建議。

對標分析見 `docs/similar-projects.md`；完整設計決策文件 `docs/architecture.md`
已記錄「自寫 agent loop vs LangGraph」的取捨、trust boundaries 與目前限制。

## Run modes

| 模式 | 適合 | 進入點 |
| --- | --- | --- |
| 本機 uv | 開發與 eval | [Quick start](#quick-start) |
| Docker | 單一容器驗證 | `docker build -t stock-research-agent .` |
| Cloudflare Containers | 公開 demo / API | [部署到 Cloudflare](#部署到-cloudflare) |

## 運作方式

```text
supervisor ─▶ planning ─┬─▶ technical ──▶ backtest ──▶ reflection ─┐
                        ├─▶ sentiment ──────────────────┼─▶ synthesis ─▶ evaluation_gate ─┬─▶ report + append-only runs/
                        ├─▶ chips ──────────────────────┤（含反方論點）  （8 hard gates，  │
                        ├─▶ events ─────────────────────┘                 fail-closed）   │
                        └─▶ documents（核准計畫才對外抓取）                                                ▼
                        （analyst 平行 fan-out）              approval_gate——M7.2，僅在接上 execution
                                                              dispatcher 時：人工 interrupt →
                                                              ApprovalDecision → Gateway dispatch
```

- **平行 fan-out**：五位 analyst 加 documents 節點在同一 superstep 執行，延遲是 max()
  不是 sum()——對比 TradingAgents 的串行分析師鏈（其 `graph/setup.py` 可證）。
- **結構化輸出**：每個 analyst 回傳 Pydantic model；最終決策（方向/信心/理由/反方論點）
  以 timestamped JSON append-only 落盤 `runs/`，agent 的判斷紀錄可回頭檢驗。
- **回測問責**：技術訊號在 synthesis 之前先被 point-in-time 重放，期望值為負時
  synthesis 被禁止給出樂觀結論。
- **價格 policy 不交給 LLM**：只有 `buy_candidate` 會以訊號日 ATR(14) 產生
  2 ATR 止損與 2R 目標，公式和 policy ID 一起落盤，可以用相同規則歷史重放。
- **數字引用不交給 LLM**：程式先把可信 structured scalar 建成帶 SHA-256 ID 的 evidence
  snapshot；LLM 只能引用 `{{fact.id}}`，由 output guard 展開真值。裸數字、未知 citation 或
  中文數量詞會使整份 LLM prose 被拒絕，改用規則式報告，驗證結果隨 artifact/API 回傳。
- **未核准計畫不花錢**：planning node 在任何 analyst 執行前建構計畫並驗算 budget；
  含外部搜尋或高成本模型的計畫未經 `--approve-plan` 即 fail closed，原因隨錯誤通道記錄。

## 研究計畫與人工審查迴圈（M5）

- **執行計畫契約**：每次 run 先產生 schema-valid `ResearchPlan`——列出預定工具、
  使用理由、資料期間、預估 LLM 成本與降級路徑。routing 是 deterministic 的：
  只有需要事件／新聞證據的問題才排入 document search，技術面問題不會無故呼叫
  輿情或基本面工具。未知工具、超過 budget、未核准計畫都在邊界 deterministic 失敗。
- **可驗證文件來源**：搜尋 snippet 只是候選；進得了報告的來源必須完整 fetch 成
  內容定址的 `ResearchDocument`（含失敗——缺口保留可見，不由模型補寫）。文件文字
  一律視為 untrusted：只有對照原文驗證過的 verbatim quote span 能進 LLM 可見輸出，
  SSRF 與 prompt-injection 邊界在 adapter 層強制。
- **append-only 審查**：Quant 用 `stock-agent review` 或 API 對任一 run 給
  accept/revise/reject＋原因碼＋評分；原始報告不被覆寫，revision 以
  `parent_run_id`/`review_id` 串 lineage。下一次同標的研究只讀 sanitize 後的
  聚合統計（verdict 分布、常見 reject 原因）——自由文字 feedback 永不直接升格為
  system instruction。
- **Agent eval harness**：golden cases 從「方向命中」擴為 tool routing、citation
  validity、數字 groundedness、failure recovery、usefulness 五類；citation／權限／
  negative-expectancy invariant 必須 100% 通過，不允許被平均分數掩蓋退化。

## Research-to-Paper 執行邊界（M7）

目標是展示完整的
`Research Agent → deterministic validation → human review → paper execution → monitoring`
鏈路，而 execution capability 與憑證**永遠不進 Research Agent**：

```text
StrategyArtifact ──(artifact_id)──▶ ApprovalDecision ──(environment)──▶ ExecutionGateway
       \                                /
        \──── (EvaluationReport.evaluation_id) ────/
```

- **內容定址**：`StrategyArtifact` 的 code／parameter／universe／data snapshot／
  dependency 任一改動都產生新 SHA-256——指向舊 hash 的 approval 立即失效，
  Gateway 每次派遣前都重算驗證。
- **Hard gates fail-closed**：citation、PIT、OOS、成本合理性、樣本數、drawdown、
  reproducibility、code policy 八道閘由 deterministic evaluator 判定。證據不足＝fail；
  LLM 或 reviewer 都不能把 fail 改成 pass，唯一合法路徑是 revision 後重跑。
- **Paper-only**：M7.1 建構任何 `live` approval 直接 raise
  `PromotionForbiddenError`——paper→live 升級在結構上不可能，只能重新走完整
  dual-review 流程。paper grant 短效（≤24h）、嚴格限定 capability 並綁定
  evaluation/approval hash。
- **Capability 邊界**：Research Agent 只持有 compile/backtest/read；
  deploy_paper／stop／cancel_orders／liquidate 是 gateway-only，平台憑證只在
  Execution Gateway，timeout 走 reconciliation 不 blind retry。
- **平台 adapters**：`QuantConnectAdapter` 第一版僅支援 compile/backtest
  （backtest record 落盤 `runs/qc/`，無憑證）＋PaperMonitor 做 paper-vs-backtest
  envelope 比對；`ShioajiSimulationAdapter` 走 SDK seam（shioaji 不入依賴）、
  callback-only 行情/成交、獨立 ledger reconciliation、憑證與錯誤內容 redaction。
  QuantConnect paper 預設無 slippage、market order 立即全成的限制已在
  [`docs/quantconnect-api-notes.md`](docs/quantconnect-api-notes.md) 明示。

契約細節見 [`docs/m7.1-contracts.md`](docs/m7.1-contracts.md)。

## 為什麼回測會騙人（以及本專案如何防）

| 陷阱 | 後果 | 本專案的處理 |
|---|---|---|
| 前視偏差（look-ahead） | 用了訊號當下不可能拿到的資料，績效虛高 | 因子全部是 causal 序列；收盤訊號**次日開盤**才進場 |
| 忽略交易成本 | 高頻進出的策略紙上賺錢、實盤虧損 | 內建台股成本模型：手續費 1.425‰×2 + 賣出證交稅 3‰；台指期為期交稅十萬分之 2 雙邊 |
| 重疊持倉灌水 | 同一段行情被重複計入，交易數與勝率虛胖 | 持倉不重疊，持有期間的新訊號一律忽略 |
| 小樣本過度自信 | 5 筆交易的「80% 勝率」毫無意義 | 交易數 < 10 明確標警告，並壓低決策信心上限 |

## Walk-forward 與 run card

`stock-agent walk-forward` 預設用 rolling 252 交易日 train window，僅在 train
中以單筆期望值選擇 score threshold，再凍結參數跑 63 交易日 OOS test。
Test windows 不重疊；訊號必須次日開盤進場且在同 fold 完成整段持有期，
尾端不完整交易不會被縮短計入。

每次執行都會在 `run_cards/` 產生唯一 JSON，含資料 SHA-256、成本/切窗參數、
每 fold train/test 指標、OOS 交易日期與總結警告。Yahoo adjusted 行情是事後重拉，
不是 PIT vintage snapshot，run card 也會保留這個邊界。

## 決策日誌與已實現報酬反思

Research 決策以 timestamped JSON append-only 落盤，同日重跑不會再覆寫。下次研究同檔時，
reflection node 只評估已有 20 個未來交易日的舊決策：次日開盤進場、第 20 個
未來 session 收盤出場，個股與 0050 用完全相同的進出日期與台股成本。

報告會同時顯示個股淨報酬、0050 淨報酬、alpha，以及當初 `buy_candidate/watch/avoid`
在絕對與 alpha 方向上是否命中。這些只是過往結果；synthesis 可用來降低過度自信，
但不得把它當成當次未來資料。

## 市場範圍

聚焦台股是刻意的定位選擇，不是技術限制。graph 與回測層 market-agnostic：
台指期擴充已完成——FinMind TaiwanFuturesDaily 近月契約資料源＋期貨成本模型
（期交稅十萬分之 2 雙邊、無證交稅、TXF=200/MXF=50 合約乘數、保證金槓桿報酬標註），
且 equity 回測路徑位元級不變。

## 專案現況

- 目前版本：`0.1.0`；M0–M4 完成，M5 Copilot 閉環與 M7 執行邊界進行中。
- 已實現：平行五 analyst graph（＋documents）、回測問責節點、deterministic ATR 目標／止損 policy、
  golden eval、walk-forward/run card、報酬反思、雙模型 provider chain、
  Langfuse trace/成本、FastAPI、Cloudflare Containers 公開部署、
  hash-addressed evidence snapshot 與數字引用護欄（schema v3）、台指期資料源與
  成本模型、執行計畫契約與 approval gate、可驗證文件來源、append-only review loop、
  agent eval harness、M7.1 execution contracts＋evaluation gate、
  M7.2 人工批准 interrupt 接上 graph（`approval_gate`：sanitize interrupt → hash 綁定
  paper-only ApprovalDecision → 注入 seam 後的 Gateway dispatch）、
  QuantConnect compile/backtest adapter＋paper grant/monitor、
  Shioaji simulation adapter 第一版。
- 下一步：QuantConnect 平台流程手動走查（見 `docs/dispatch-platform-setup.md`）。

| 里程碑 | 狀態 | 內容 |
|---|---|---|
| M0 骨架 | ✅ | LangGraph graph + CLI + yfinance 台股資料（`.TW`/`.TWO` fallback） |
| M1 三 analyst 平行 | ✅ | technical / sentiment / fundamental 同一 superstep 平行 fan-out，join edge fan-in |
| M2 回測問責 | ✅ | 回測節點、台股成本、PIT、決策落盤、deterministic ATR 目標／止損 policy |
| M3 打磨 | ✅ | eval、walk-forward、反思、雙模型、Langfuse trace/成本、FastAPI、Cloudflare Containers 公開部署與 demo 均完成 |
| M4 可信輸出＋台指期＋台股特化分析師 | ✅ | hash-addressed evidence snapshot、數字引用護欄（schema v3）；FinMind TaiwanFuturesDaily＋期貨成本模型；籌碼分析師（分類法人／融資融券／借券）與事件監控（處置／除權息／法說會）以平行 analyst 接入 graph；synthesis 英文內部推理、報告僅輸出繁中並經 OpenCC s2twp 後處理 |
| M5 Copilot 閉環 | ✅ | 執行計畫契約、可驗證文件來源、review loop、agent eval harness、離線 demo scenario、plan/execute 兩階段 API 全落地——回應現也帶 chips/events 分析師、document bundle 與 artifact＋8 道 gate 評估結果 |
| M7 執行邊界 | 🟨 | M7.1 contracts＋evaluation gate 完成；M7.2 人工批准 interrupt 已接上圖；QuantConnect 與 Shioaji simulation adapter 第一版完成；剩 QC 手動走查 |

詳細里程碑與規劃見 [PLAN.md](PLAN.md)。

## Documentation

- [Architecture（設計決策與 trust boundaries）](docs/architecture.md)
- [M7.1 Execution contracts（契約細節）](docs/m7.1-contracts.md)
- [QuantConnect API notes（paper 限制與語意）](docs/quantconnect-api-notes.md)
- [Dispatch platform setup（QC／Shioaji 申請與憑證設定）](docs/dispatch-platform-setup.md)
- [Deployment（Docker 與 Cloudflare 邊界）](docs/deployment.md)
- [Similar projects（對標分析）](docs/similar-projects.md)
- [PLAN.md（里程碑與 backlog）](PLAN.md)

## 開發

```bash
uv run pytest        # 指標、回測/PIT eval、graph/API、risk policy、LLM trace/cost、行情、輿情、籌碼、台指期、計畫/審查/執行契約
uv run ruff check .
STOCK_AGENT_NO_LLM=1 uv run python evals/run_eval.py
```

Golden runner 預設以 Yahoo 重拉固定歷史區間，並將結果寫入
`evals/results/latest.json`；也可用 `--data-dir` 指定每檔一份 OHLCV CSV，做完全離線重現。

## License

本專案以 [MIT License](LICENSE) 授權。
