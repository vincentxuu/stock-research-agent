# Stock Research Agent

**A backtest-accountable research agent for Taiwan equities.**

LangGraph multi-agent 台股研究系統：Supervisor **平行**派遣技術面 / 輿情 / 籌碼營收三位
analyst，Synthesis 彙整並強制產生反方論點——而每個 LLM 結論都要先過「同款訊號的歷史
回測」這一關。沒被歷史驗證過的結論只是意見，不是研究。

> 僅供研究與教學，不構成投資建議。

## 現況（2026-08-22）

| 里程碑 | 狀態 | 內容 |
|---|---|---|
| M0 骨架 | ✅ | LangGraph graph + CLI + yfinance 台股資料（`.TW`/`.TWO` fallback） |
| M1 三 analyst 平行 | ✅ | technical / sentiment / fundamental 同一 superstep 平行 fan-out，join edge fan-in |
| M2 回測問責 | ✅ | 回測節點、台股成本、PIT、決策落盤、deterministic ATR 目標／止損 policy |
| M3 打磨 | ✅ | eval、walk-forward、反思、雙模型、Langfuse trace/成本、FastAPI、Cloudflare Containers 公開部署與 demo 均完成 |
| M4 可信輸出 | 🟨 | hash-addressed evidence snapshot 與數字引用護欄已完成；台股事件／籌碼深化與台指期仍為選配 |

實測（2330，2 年資料）：同款因子訊號回測 12 筆、勝率 67%、單筆期望值 3.14%（含成本）、
最大回撤 -8.4%；當日僅觸發 1/3 訊號 → 結論 `watch`（信心 0.47）。

Golden eval baseline（10 個台股歷史切點）：5/10（50%）；10/10 靜態 labels 與 Yahoo
行情重算一致。這是改進前的誠實基準，不是已調參後的績效宣稱。

![Public API and Langfuse demo](docs/demo.gif)

Walk-forward baseline（2330，5 年）：15 folds、OOS 8 筆、勝率 50%、單筆期望值
-0.44%（含成本）。交易數低於 10，run card 會明確標示「統計不具代表性」。

## 為什麼有這個專案

把三個既有 side project 收斂成 agent 工具生態系：

- [swing-screener](https://github.com/vincentxuu) — 台股多因子技術評分 → `tools/indicators.py`
- threads-scraper — Threads 輿情抓取 → `tools/sentiment.py`（離線快取，絕不 live 爬）
- pool / Signal Lottery — 自建回測引擎經驗 → `tools/backtest.py` 驗證節點

對標分析見 `docs/similar-projects.md`；完整設計決策文件 `docs/architecture.md`
已記錄「自寫 agent loop vs LangGraph」的取捨、trust boundaries 與目前限制。

## Quick start

```bash
uv sync
uv run stock-agent research 2330
uv run stock-agent research 2330 -q "現在適合波段進場嗎？"
uv run stock-agent research 2330 --analyst-model claude-haiku-4-5 --synthesis-model claude-sonnet-5
uv run stock-agent walk-forward 2330
uv run uvicorn stock_agent.api:app --reload
```

HTTP API：`GET /health`、`POST /research`與 `GET /docs`。Docker 與公開部署邊界見
[`docs/deployment.md`](docs/deployment.md)。Cloudflare Containers 線上健康檢查：
[`stock-research-agent.vincent-xu-work.workers.dev/health`](https://stock-research-agent.vincent-xu-work.workers.dev/health)。
`/research` 需要 Bearer token；公開服務目前以 `STOCK_AGENT_NO_LLM=1` 避免未預期的 LLM 費用。

LLM 以 role 分層：輿情分類這類 LLM-backed analyst call 預設
`claude-haiku-4-5`，最終 synthesis 預設 `claude-sonnet-5`。技術面、基本面與回測仍是
程式化快照，不會為了「多 agent」而多呼叫 LLM。

每個 role 都走同一 provider chain，缺一層就降一層：

1. `ANTHROPIC_API_KEY` → Anthropic API
2. 本機 Claude Code CLI（`claude --print`，headless、工具停用）
3. analyst 降級 lexicon；synthesis 降級規則式報告

模型優先序是 CLI flags → `STOCK_AGENT_ANALYST_MODEL` / `STOCK_AGENT_SYNTHESIS_MODEL`
→ 舊版 `STOCK_AGENT_MODEL` → role defaults。`STOCK_AGENT_NO_LLM=1` 可強制離線路徑。
每份決策 JSON 都保留 resolved config 與實際成功的 provider/model/role，provider 失敗不會假裝成功呼叫。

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

## 架構

```
supervisor ─┬─▶ technical ──▶ backtest ──▶ reflection ─┐
            ├─▶ sentiment ──────────────┼─▶ synthesis ─▶ report + append-only runs/
            └─▶ fundamental ────────────┘  （含反方論點）  （結構化決策落盤）
            （三 analyst 平行 fan-out）
```

- **平行 fan-out**：三位 analyst 在同一 superstep 執行，延遲是 max() 不是 sum()——
  對比 TradingAgents 的串行分析師鏈（其 `graph/setup.py` 可證）。
- **結構化輸出**：每個 analyst 回傳 Pydantic model；最終決策（方向/信心/理由/反方論點）
  以 timestamped JSON append-only 落盤 `runs/`，agent 的判斷紀錄可回頭檢驗。
- **回測問責**：技術訊號在 synthesis 之前先被 point-in-time 重放，期望值為負時
  synthesis 被禁止給出樂觀結論。
- **價格 policy 不交給 LLM**：只有 `buy_candidate` 會以訊號日 ATR(14) 產生
  2 ATR 止損與 2R 目標，公式和 policy ID 一起落盤，可以用相同規則歷史重放。
- **數字引用不交給 LLM**：程式先把可信 structured scalar 建成帶 SHA-256 ID 的 evidence
  snapshot；LLM 只能引用 `{{fact.id}}`，由 output guard 展開真值。裸數字、未知 citation 或
  中文數量詞會使整份 LLM prose 被拒絕，改用規則式報告，驗證結果隨 artifact/API 回傳。

## 為什麼回測會騙人（以及本專案如何防）

| 陷阱 | 後果 | 本專案的處理 |
|---|---|---|
| 前視偏差（look-ahead） | 用了訊號當下不可能拿到的資料，績效虛高 | 因子全部是 causal 序列；收盤訊號**次日開盤**才進場 |
| 忽略交易成本 | 高頻進出的策略紙上賺錢、實盤虧損 | 內建台股成本模型：手續費 1.425‰×2 + 賣出證交稅 3‰ |
| 重疊持倉灌水 | 同一段行情被重複計入，交易數與勝率虛胖 | 持倉不重疊，持有期間的新訊號一律忽略 |
| 小樣本過度自信 | 5 筆交易的「80% 勝率」毫無意義 | 交易數 < 10 明確標警告，並壓低決策信心上限 |

（這也是量化面試經典題「回測很好但實盤虧損的可能原因」——本專案就是照著答案設計的。）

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

聚焦台股現貨是刻意的定位選擇，不是技術限制：美股的 LLM agent 專案已經飽和
（TradingAgents 近 10 萬星），台股利基在 GitHub 上仍是空白，且台股的在地資料
（法人籌碼、融資融券、處置股制度）是通用框架給不了的深度。graph 與回測層本身
market-agnostic；台指期擴充（FinMind TaiwanFutures＋期貨成本模型：期交稅 0.002%、
無證交稅、保證金槓桿）在 roadmap 上，缺的只是資料源與成本模型，不是架構改動。

## 開發

```bash
uv run pytest        # 指標、回測/PIT eval、graph/API、risk policy、LLM trace/cost、行情、輿情、籌碼
uv run ruff check .
STOCK_AGENT_NO_LLM=1 uv run python evals/run_eval.py
```

Golden runner 預設以 Yahoo 重拉固定歷史區間，並將結果寫入
`evals/results/latest.json`；也可用 `--data-dir` 指定每檔一份 OHLCV CSV，做完全離線重現。

里程碑與規劃見 [PLAN.md](PLAN.md)。
