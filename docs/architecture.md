# Architecture

本文件描述目前 repository 中已實作的行為，不把 roadmap 或第三方服務的能力寫成既成事實。
系統的核心不是讓多個 LLM 彼此辯論，而是讓程式化資料與可重播回測約束最後的研究敘事。

## 設計目標

- 對單一台股代號產出結構化、可落盤、可事後驗證的研究決策。
- 技術面、基本面與回測使用程式化計算；只在輿情分類和最終摘要需要時呼叫 LLM。
- 資料或 LLM provider 故障時降級，而不是把整次研究變成全有或全無。
- 把 provider fallback、延遲、token usage 與 provider 回報成本留在本地 artifact。
- 對歷史績效保持 point-in-time 紀律，並明確標示目前做不到的資料版本保證。

系統不執行下單。只有 `buy_candidate` 會依訊號日行情產生程式化 ATR 目標／止損；
LLM 不能填寫這些價格。這些是可重播的研究水位，不是成交保證或投資建議。

## 執行資料流

```text
CLI / FastAPI research(symbol, question, model config)
        │
        ▼
    supervisor ─▶ planning ─┬── technical ── backtest ── reflection ──┐
                            ├── sentiment ────────────────────────────┤
                            ├── fundamental ──────────────────────────┤
                            ├── chips ────────────────────────────────┤
                            ├── events ───────────────────────────────┤
                            └── documents（核准計畫才對外抓取）─────┤
                                （analyst 平行 fan-out）              ▼
                                                                synthesis
                                                                     │
                                ┌────────────────────────────────────┼───────────────┐
                                ▼                                    ▼               ▼
                         Markdown report                    Decision model     LLMCall trace
                                └────────────────────────────────────┼───────────────┘
                                                                     ▼
                                                      evaluation_gate（8 hard gates，fail-closed）
                                                                     │（僅在接上 execution dispatcher 時）
                                                      approval_gate：人工 interrupt → ApprovalDecision
                                                                     ▼
                                                      append-only `runs/*.json`
                                                                     │
                                                optional sanitized Langfuse export
```

`stock-agent research` 解析 CLI flag 與環境變數後建立 `ModelConfig`，再以
`ResearchState` 呼叫編譯後的 LangGraph。graph 回傳 Pydantic 結構；CLI 顯示報告，並在有
`Decision` 時寫入 timestamped artifact。artifact schema v3 同時保存 decision、reflection、
hash-addressed market-data snapshot、report validation、resolved LLM config、observability trace
與最終報告。

同一天重跑會產生不同 timestamp 的檔案，不覆寫舊決策。reflection 讀取同日多份日誌時只採
最新有效決策進行績效反思，但原始檔仍保留。

FastAPI `POST /research` 共用同一個 graph 與 schema，可以 request-level 覆寫雙模型，
但不寫決策 artifact。`GET /health` 是不觸發行情或 LLM provider 的 liveness check。
FastAPI 已透過 Cloudflare Containers 公開部署；Worker 是認證邊界，公開 `/health` 與 `/docs`，
並以 Bearer token 保護 `/research`。容器與操作邊界見 `docs/deployment.md`。

## Agent 與 graph

### Supervisor 與平行分支

目前的 `supervisor` 是固定 dispatch，不是 LLM router；`planning` 節點（M5.1）先建構
schema-valid 的 `ResearchPlan`，之後 supervisor 每次都回傳 `technical`、
`sentiment`、`fundamental`、`chips`、`events` 五個 analyst，加上 documents 節點在同一
superstep fan-out。

- `technical`：從 yfinance 取得兩年日 OHLCV，計算多因子訊號及總分，並將 DataFrame 放入
  當次 `ResearchState`；同代號 concurrent run 不共用 mutable cache。
- `sentiment`：只讀 `data/sentiment/{symbol}.json` 離線快取。有貼文時嘗試一次 batched
  LLM 分類；沒有貼文則回傳 `method=none`，LLM 失敗或輸出格式不合法則改用詞典分類。
- `fundamental`：向 FinMind 讀取月營收與三大法人買賣超；各資料集可獨立失敗，錯誤會成為
  report notes。
- `chips`（M4 籌碼分析師）：FinMind 分類法人買賣超（外資及陸資／投信／自營商，20 日淨額）、
  融資融券餘額變化與借券賣出；失敗降級為 notes。
- `events`（M4 事件監控）：處置股、除權息（含 AnnouncementDate 的 PIT guard）、法說會；
  未來日期事件僅在公告日可驗證 ≤ as_of 時列入，否則降級為 notes。

技術分支依序進入 `backtest` 和 `reflection`。fan-in edge 等待 `reflection`、`sentiment`、
`fundamental`、`chips`、`events` 與 `documents` 六個分支完成後才執行 `synthesis`。`ResearchState.llm_calls`
和 `errors` 使用 reducer 合併平行節點的追加結果，其餘 analyst 輸出是各自獨立欄位。

### Backtest 與 reflection 為何在 synthesis 前

`backtest` 重播 technical analyst 使用的相同 factor score。`reflection` 再用已成熟的舊決策
計算實現報酬與 0050 alpha。兩者先於 synthesis，讓 LLM 只能解釋已存在的結構化證據，
而不是先寫結論再替它找理由。

`build_decision` 本身是 deterministic Python 規則，會綜合技術分數、歷史勝率、期望值、
輿情、籌碼與基本面。回測樣本太少時 confidence 有上限；只有訊號強度、勝率與正期望值都通過時
才可能得到 `buy_candidate`。Synthesis LLM 以英文內部推理（同等成本下推理品質較佳）、
僅輸出繁體中文研究摘要並加入反方論點，不負責改寫 direction；通過 citation 驗證後再經
OpenCC s2twp 後處理，簡體漂移強制轉為繁中（ASCII 數字與 fact placeholder 位元組不變）。
`buy_candidate` 另外使用 `atr_2r_v1` 價格政策：只用訊號當日以前的 OHLC 計算
ATR(14)，止損距離為 2 ATR，目標距離為 2R，進場規則是次一交易日開盤。
`watch` / `avoid` 不產生可執行價位。政策 ID、訊號日、參考價、ATR 與風報比都寫入
`Decision.price_plan`，因此 LLM 只能解讀，不能發明數字。

### Evidence snapshot 與數字引用護欄

Synthesis 前由程式把 technical、sentiment、fundamental、chips、events、backtest、reflection、decision 與
price policy 的可信 scalar 建成 canonical evidence manifest。每個 fact 有穩定 ID、來源欄位、
顯示值與分類；完整 manifest 和各來源內容分別計算 SHA-256。貼文 snippet、上游 error note、
technical free-text detail、decision reason 等文字不會進入可信 facts。

LLM 只能輸出 `{{fact.id}}` placeholder，不能自行寫阿拉伯數字、中文數量詞或未知 ID。
Output guard 驗證通過後才由程式原子展開 snapshot 值並附 fact ID；任何違規都丟棄整份 LLM
prose、回退到 deterministic template，並以 `ReportValidation` 記錄原因。這保證「被接受報告
裡的數字從何而來」可稽核；它不保證模型對定性語意或因果關係的解讀一定正確。

### 為什麼選 LangGraph，而不是自寫 loop

這個 graph 有明確的平行 fan-out、dependent chain 與 fan-in barrier。LangGraph 提供這些
排程語義和 typed state reducer，避免自寫 futures、join 計數與部分失敗狀態合併。Graph
topology 也讓「回測必須發生在 synthesis 前」成為結構，而不是 prompt 中的約定。

代價是框架本身不會自動保證研究品質：資料 PIT、成本模型、artifact schema、provider
fallback 與錯誤降級仍由專案自行實作。若工作流只有一個 LLM 加幾個循序工具，自寫 loop
會更簡單；目前的六分支 fan-out/fan-in 才是採用 LangGraph 的主要理由。

### Evaluation gate 與 approval gate（M7.1／M7.2）

synthesis 之後由 deterministic `evaluation_gate` 對 strategy artifact 判八道 hard gates
（citation、PIT、OOS、成本、樣本數、drawdown、可重播性、code policy），fail-closed：
證據不足一律 False，LLM 或 reviewer 不可把 fail 改成 pass，唯一路徑是 revision 後重評。

預設（研究-only）部署到 evaluation_gate 即結束。只有 backend 在 `build_graph(...,
approval_dispatcher=...)` 注入 dispatch seam 時，才接上 `approval_gate`：evaluation passed
時以僅含 ids/metrics 的 sanitize payload interrupt；resume 值必須是綁定此 artifact_id＋
evaluation_id 的 paper-only `ApprovalDecision`，否則 fail closed 不觸發 dispatch；通過後
state 只記 `approval_decision_id`，憑證留在注入的 dispatcher（Gateway）後面，永不進
graph context/prompt/trace。interrupt 需 checkpointer（如 `MemorySaver`）。

## LLM 分層與 fallback

只有 sentiment classification 使用 analyst role；technical、fundamental、backtest 和
reflection 都不呼叫 LLM。最終 report 使用 synthesis role。預設模型分別為
`claude-haiku-4-5` 與 `claude-sonnet-5`，解析優先序如下：

1. `--analyst-model` / `--synthesis-model`
2. `STOCK_AGENT_ANALYST_MODEL` / `STOCK_AGENT_SYNTHESIS_MODEL`
3. 相容舊設定的 `STOCK_AGENT_MODEL`
4. role default

每個 logical call 依序嘗試：

1. 有 `ANTHROPIC_API_KEY` 時呼叫 Anthropic API。
2. API 未設定或失敗時，若本機有 `claude`，使用 Claude Code CLI。
3. 兩者皆不可用時，sentiment 使用 lexicon，synthesis 使用規則式 template。

`STOCK_AGENT_NO_LLM=1` 會直接標示 logical call 為 `disabled`。Provider exception、timeout、
空輸出和 skip 都會轉成 sanitized attempt；不會把 exception message、stderr 或 credential
寫入 trace。

Claude CLI 執行在暫存目錄，以 print/JSON 模式啟動，停用 tools、session persistence、使用者
settings 與 MCP servers，並覆蓋成純文字生成用 system prompt。這降低 CLI 意外讀取 workspace
或啟動工具的範圍，但 CLI 仍是外部執行檔與遠端模型邊界，不能視為本地 sandbox。

## Observability 與成本

### 本地 trace 是主要紀錄

每個 `LLMCall` 保存 role、purpose、configured model、provider reported model、最終狀態、總
latency、input/output/cache token、provider-reported USD cost，以及依序發生的 provider
attempts。`stock-agent trace <run.json>` 可把 artifact 中的 sanitized trace 顯示成終端摘要。

成本彙總不使用本地猜測價格表，只加總 provider 有明確回報的 `cost_usd`：

- `complete`：所有成功 LLM calls 都有 provider-reported cost。
- `partial`：部分成功 calls 有成本，部分未知。
- `unknown`：有成功 call，但都沒有成本。
- `not_applicable`：沒有成功 LLM call。

因此未知成本不是 US$0。artifact 中的單次成本是該次 provider 回報值，不是固定模型定價
承諾；API adapter 目前能取得 usage，但沒有自行換算 API token 價格，所以其 cost 可為未知。

### Langfuse 是 optional post-hoc exporter

Langfuse credentials 不是產出研究結果的必要條件。設定 `LANGFUSE_PUBLIC_KEY` 與
`LANGFUSE_SECRET_KEY` 後，CLI 會在 graph 完成後、寫本地 artifact 前建立一個 agent
observation，並為每個 logical LLM call 建立 generation observation。自建服務可另設
`LANGFUSE_BASE_URL`，亦相容 `LANGFUSE_HOST`。

Exporter 只送出 symbol、direction、role、provider、model、status、latency、usage 與 cost
completeness；不送 prompt、完整 report、provider error message 或 credentials。缺 credentials
會記錄 `credentials_missing`；import、連線或 export 發生例外則只記 sanitized
`export_error`/exception type。Exporter 先以 blocking `auth_check` 驗證 host/project credentials；
驗證失敗記錄 `auth_failed`，成功後 artifact 保留 trace ID 與可直接開啟的 UI URL。
這些觀測失敗都不會使研究失敗。

目前沒有 LangSmith exporter。Langfuse remote export 已用真實 Claude CLI research run 驗證，
artifact 保存的 trace URL 可直接開啟 dashboard；README 記錄該次 sanitized trace 與成本樣本。
這項驗證不代表每個執行環境都已設定 credentials，沒有有效 credentials 時仍只保留本地 trace。

## 回測、walk-forward 與 eval

### 單次研究回測

因子在 signal day 收盤後才成立，因此回測在下一交易日開盤進場，將 entry session 計為第一
天並在第 20 個 future session 收盤出場。持有期間的新訊號被忽略，避免重疊交易重複計入。
預設成本為買賣各 1.425‰ 手續費，另於賣出收 3‰ 證交稅。少於 10 筆交易或歷史資料過短
會產生 warning。

### Walk-forward

`stock-agent walk-forward` 預設使用 rolling 252-session train、63-session test 和 63-session
step。只用 train window 比較 `[15, 20, 25, 30, 35]` thresholds，依 train 單筆淨期望值選參，
再凍結 threshold 跑 non-overlapping OOS window。訊號若不能在 test window 內完成完整持有期
就不納入。Run card schema v1 保存 config、每 fold 結果、OOS trades、資料來源、DataFrame
hash 與警告，讓同一份輸入可被辨識；hash 並不等於第三方資料源的歷史版本保證。

### Golden eval

Golden cases 固定 symbol、`as_of`、20-session horizon 與 expected outcome。決策端只看到
`as_of` 當日以前的 rows；label 端才使用次日開盤到 horizon close 的 realized net return。
`up/flat/down` 以 ±2% band 分類，並先檢查靜態 label 是否與行情重算一致。現有 artifact 是
10 個 valid cases、5 個正確、accuracy 50%，且 10/10 labels consistent；這是 baseline，
不是 production accuracy 宣稱。

### 已實現報酬反思

Reflection 對滿 20 個未來 sessions 的舊決策，以同一組進出日期計算個股與 0050 淨報酬、
alpha，以及 absolute/alpha direction 是否命中。尚未成熟、benchmark 缺日期或無效日誌會被
略過並留下 notes。反思結果只供校正當次信心，不可被當成未來資料。

## Trust boundaries

| 邊界 | 目前防護 | 剩餘風險 |
|---|---|---|
| yfinance OHLCV | `.TW` 失敗後 fallback `.TWO`；正規化 OHLCV；錯誤具體化 | Yahoo adjusted data 是事後重拉，不是 PIT vintage；外部 schema/availability 可變 |
| FinMind | timeout、HTTP/status 檢查；兩個 dataset 獨立降級 | live 基本面資料沒有 as-of snapshot；notes 可能含上游錯誤文字 |
| sentiment cache | 只讀本地 JSON；LLM 每則截到 200 字；輸出需符合固定 label array | 貼文是不可信文字，仍可能含 prompt injection；cache 沒有來源簽章或抓取時間 contract |
| Anthropic API / Claude CLI | 明確 provider chain；sanitized attempt；CLI tools/settings/MCP/session 停用 | prompt 會離開本機；model alias、provider 行為與可用性可能改變 |
| local run artifacts | timestamped append-only 命名；Pydantic decision；schema version | 檔案含完整 report，未加密、未簽章，也沒有跨 process 鎖 |
| Langfuse | opt-in credentials；post-hoc sanitized metadata；export failure 隔離 | 一旦啟用仍會傳 symbol、direction 和營運 metadata；remote retention 由部署方決定 |
| LLM 數字引用 | canonical snapshot、fact placeholder、deterministic output guard、違規 fallback | 護欄保證數字來源，不保證模型的定性解讀或因果推論正確 |
| 歷史評估 | causal factor、next-open entry、成本、non-overlap、完整 horizon | 資料 survivorship/corporate-action vintage、流動性、滑價與成交量衝擊尚未完整建模 |

Secret 只從環境變數讀取，不應放進 run artifact、sentiment cache 或測試 fixture。啟用任何 remote
provider/exporter 前，執行環境仍須自行管理 secret storage、egress 與 retention policy。

## 已知限制

- Supervisor 尚未依問題動態選 analyst；五個 analyst 每次固定 dispatch。
- 技術 OHLCV 隔離在單次 `ResearchState`，同 symbol concurrent research 有 regression test；
  snapshot 會隨 API/artifact 回傳，但仍不是可重抓的 vendor vintage archive。
- Live fundamental 資料沒有綁定研究日的 PIT snapshot；golden eval 因此只評估 deterministic
  technical/backtest decision，不重播歷史輿情或基本面。
- Yahoo adjusted history 可在日後重抓時改變。Run card hash 只能辨識本次 DataFrame，不能重建
  已消失的 vendor vintage。
- 回測固定費率，尚未包含 bid-ask spread、滑價、漲跌停無法成交、容量、股利現金流與個別券商
  折扣；最大回撤按已平倉交易 equity 計算，不是逐日 mark-to-market。
- ATR 價格 policy 尚未納入逐日 high/low 觸價回測，且沒有下單、portfolio sizing 或 risk budget。
- FastAPI 已透過 Cloudflare Containers 建立外部服務，Worker 以 Bearer token 保護 `/research`；
  目前仍沒有 rate limit、queue 或 request budget，因此公開部署維持 `STOCK_AGENT_NO_LLM=1`。
- API 路徑沒有 provider-reported USD cost 時只會顯示 unknown，沒有版本化定價表估算。
- Langfuse remote trace 已以真實 research run 完成 dashboard 驗證；其他環境仍需各自設定有效
  credentials，目前也沒有 LangSmith exporter。
- 只有 graph 產生 `Decision` 時 CLI 才寫 run artifact；technical branch 完全失敗的執行目前
  不會留下完整 local trace。
- Observability 是 post-hoc，且有 credentials 時 Langfuse export 發生在本地寫檔之前。若
  process 在寫檔前終止，或 exporter 長時間沒有返回，該次 trace 可能不會及時持久化。
- Artifact append-only 由命名慣例實現，沒有 filesystem immutability、簽章或集中式索引。

這些限制是輸出解讀的一部分。尤其是小樣本 OOS、非 vintage 行情和未知 LLM 成本，都不應在
demo 或面試敘事中被省略。
