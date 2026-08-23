# TW Stock Research Agent — 專案規劃

> 目標職缺：宏穩資本 AI Engineer（金融交易）——JD 已溯源，見 `docs/tw-quant-firms.md` §1
> 定位：**a backtest-accountable research agent for Taiwan equities**——LangGraph multi-agent 台股研究系統，每個 LLM 結論都要過回測驗證這一關。
> 對標定位：本專案之於台股 = TradingAgents-astock 之於 A股（台股利基全 GitHub 無人佔領，見 `docs/similar-projects.md` §五），但多了對標都沒有的「研究→回測」同圖閉環。
> 面試敘事：「TradingAgents 辯論完就輸出，我辯論完還要過回測關；它串行跑分析師（graph/setup.py 可證），我 Supervisor 平行派遣。」

## 一、為什麼這樣定位

JD 的四個核心（LLM Agent、量化合作、數據流程優化、回測效能）你手上已有對應資產：

| JD 要求 | 既有資產 | 新專案的角色 |
|---|---|---|
| LLM Agent 應用 | 無（缺口） | **LangGraph 編排層（本專案主體）** |
| 量化模型/交易情境 | swing-screener 多因子評分、pool 策略引擎 | 包成 agent tool |
| 數據流程 | swing-screener 的 twstock/yfinance/FinMind 管線 | 包成 data tool |
| 回測效能 | pool 自建回測引擎（TS） | Python 重寫精簡版或走 API 呼叫 |
| 輿情/另類數據 | threads-scraper | sentiment tool |

## 二、系統架構（LangGraph）

```
使用者輸入：股票代號 or 自然語言問題（例：「2330 現在適合波段進場嗎？」）
        │
        ▼
┌─ Supervisor（LangGraph StateGraph 入口）─────────────┐
│  解析意圖 → 決定要派哪些 analyst → 平行 fan-out       │
└──────┬──────────────┬──────────────┬────────────────┘
       ▼              ▼              ▼
 Technical Agent  Sentiment Agent  Fundamental Agent
 (呼叫 swing-     (呼叫 threads-   (FinMind 財報/
  screener 的      scraper 抓輿情   月營收/法人籌碼)
  多因子評分)      + LLM 情緒分類)
       │              │              │
       └──────────────┴──────────────┘
                      ▼
              Backtest Node（預設啟用）
       （同款因子訊號 point-in-time 重放，
         含台股成本模型，佐證或反駁結論）
                      ▼
       Reflection Node（已成熟舊決策 vs 0050 alpha）
                      ▼
              Synthesis Agent
       （彙整分析與回測，產出結構化決策 Decision
         ＋反方論點 devil's advocate）
                      ▼
   輸出：Markdown 研究報告 + timestamped append-only runs/ 決策落盤
```

設計亮點（面試可講的點）：
1. **Supervisor pattern + 平行 fan-out**：不是 linear chain，展示 LangGraph 的 conditional edges 和平行節點。
2. **Structured output**：每個 agent 回傳 Pydantic model，不是自由文字——這是 production agent 的關鍵習慣。
3. **回測驗證閉環**：LLM 說「可以買」不算數，要用回測數據驗證——直接回應 JD 的「評估模型」。
4. **Devil's advocate 節點**：強制產生反方論點，展示你理解 LLM 的過度自信問題。
5. **Eval**：留一個 `evals/` 目錄，用歷史案例做 golden dataset，測 agent 的判斷準確率。

## 三、技術選型

| 項目 | 選擇 | 理由 |
|---|---|---|
| 語言 | Python 3.12 + uv | JD 要求精通 Python；uv 與既有專案一致 |
| Agent 框架 | LangGraph | JD 點名 |
| LLM | claude-sonnet-5（主）+ 可切換 provider | swing-screener 已有多 provider 經驗可複用 |
| Schema | Pydantic v2 | structured output + state 定義 |
| 資料源 | FinMind（基本面/籌碼）、yfinance（OHLCV）、threads-scraper（輿情） | 全部是既有專案用過的 |
| 技術指標 | pandas-ta | 與 swing-screener 一致 |
| 回測 | 自寫精簡 vectorized backtest（pandas/numpy） | 比引 Backtrader 更能展示「精通資料結構與演算法」；pool 的引擎邏輯可參考移植 |
| CLI/介面 | Typer CLI 為主；行有餘力加 FastAPI endpoint | JD 加分項「將模型封裝成 API」 |
| 觀測 | LangSmith（免費額度）或 langfuse | 面試聊 agent observability 很加分 |
| 測試 | pytest + 針對 tool 層的單元測試 | |

## 四、Repo 結構

```
stock-research-agent/
├── PLAN.md                  # 本檔
├── README.md                # 架構圖 + demo GIF + 設計決策（面試官第一眼看的東西）
├── pyproject.toml           # uv 管理
├── src/
│   ├── graph/
│   │   ├── state.py         # Pydantic AgentState
│   │   ├── supervisor.py    # 意圖解析 + routing
│   │   ├── nodes/           # technical / sentiment / fundamental / synthesis / backtest
│   │   └── build.py         # StateGraph 組裝、conditional edges
│   ├── tools/
│   │   ├── market_data.py   # yfinance / FinMind 封裝（from swing-screener）
│   │   ├── indicators.py    # 多因子評分（移植 swing-screener 評分表）
│   │   ├── sentiment.py     # threads-scraper 封裝 + LLM 情緒分類
│   │   └── backtest.py      # vectorized 回測
│   ├── prompts/             # 各 agent 的 system prompt，獨立版本管理
│   └── cli.py               # typer 入口：`stock-agent research 2330`
├── evals/
│   ├── golden_cases.jsonl   # 歷史案例：日期+股票+已知後續走勢
│   └── run_eval.py          # agent 判斷 vs 實際走勢的準確率
├── tests/
└── docs/
    └── architecture.md      # 設計決策記錄（為什麼 supervisor、為什麼不用 AutoGen）
```

## 五、里程碑（對齊 4 週衝刺的第 1 週，之後持續迭代）

### M0：骨架跑通（Day 1–2）
- [x] `uv init` + LangGraph hello world：Supervisor → 一個 Technical Agent → 輸出
- [x] `tools/market_data.py`：輸入代號 → 回傳 OHLCV DataFrame（從 swing-screener 抄）
- [x] CLI 能跑：`stock-agent research 2330` 輸出最簡報告

### M1：三個 analyst 平行運作（Day 3–4）
- [x] 移植 swing-screener 多因子評分為 `indicators.py`
- [x] Sentiment Agent 接 threads-scraper（先用離線快取的貼文資料，避免 demo 時被反爬卡住）
- [x] Fundamental Agent 接 FinMind
- [x] 三個 agent 平行 fan-out，各自回傳 Pydantic 結構

### M2：合成與回測問責（Day 5–6）——專案核心主張，對準宏穩殺手題
- [x] Synthesis Agent + devil's advocate（講法：對比 TradingAgents 多輪辯論的 cost-aware trade-off，用回測補償驗證強度）
- [x] Backtest node（預設啟用，非可選）：勝率/期望值/最大回撤，**內建滑價與手續費模型**（台股千分之 1.425 手續費＋千分之 3 證交稅）
- [x] **Point-in-time 紀律**：回測只取 as-of 分析日之前的資料，README 明寫「為什麼回測會騙人、本專案如何防」（過擬合/前視偏差/滑價/regime——即宏穩面試題「回測好但實盤虧損的原因」）
- [x] 結構化決策 schema：方向/信心度/理由/反方摘要，落盤成可檢索歷史研報
- [x] 目標價/止損 schema：`atr_2r_v1` 只讀訊號日 OHLC/ATR(14)，2 ATR 止損、2R 目標、次日開盤進場；LLM 只解讀不產價
- [x] README 加架構圖＋對標差異段＋現況表（2026-08-22 更新）
- [x] demo 錄影/GIF：Cloudflare 公開 health、401/authorized research、Langfuse trace/cost，輸出 `docs/demo.gif` 與 `docs/demo.mp4`

### M3：打磨成面試武器（Day 7+，可與刷題週並行）
- [x] evals：10 個歷史案例 golden test（PIT 決策、次日開盤進場、20 交易日、含台股成本）；2026-08-22 baseline 5/10（50%），10/10 labels 與行情重算一致
- [x] Walk-forward 切窗＋每次回測產出 run card：rolling 252-session train 選 threshold、63-session non-overlap OOS test、完整持有期、交易明細/資料 hash/參數/指標/警告落盤；2026-08-22 2330 baseline 15 folds、OOS 8 筆、勝率 50%、期望值 -0.44%（小樣本）
- [x] 決策日誌＋已實現報酬反思：append-only 日誌；成熟舊決策以次日開盤→第 20 個未來 session 收盤重算，同日期 0050 淨報酬/alpha/absolute+alpha 方向命中注入 synthesis；壞檔/未成熟/基準缺資料均降級
- [x] 雙模型分層：LLM-backed analyst 預設 Haiku 4.5、synthesis 預設 Sonnet 5；role env 或 CLI flags 可切、舊 `STOCK_AGENT_MODEL` 相容、API 異常降級 CLI/template，決策 artifact 保留 configured + actual provider/model/role metadata
- [x] Trace/token/單次研究成本：artifact schema v3 + sanitized Langfuse exporter；2026-08-22 2330 synthesis 實測 Claude CLI/Sonnet 5、36.387s、provider-reported US$0.029088，Langfuse remote trace 已驗證
- [x] FastAPI endpoint：`POST /research {"symbol": "2330"}` + `GET /health`，支援 request-level 雙模型覆寫
- [x] docs/architecture.md：LangGraph 取捨、graph/data flow、fallback、observability、PIT/eval 與 trust boundaries
- [x] 可靠性：API → CLI → template/lexicon fallback；graph 成功/降級/負期望值/行情失敗契約測試
- [x] 部署基礎：FastAPI container、non-root runtime、`GET /health`、secret/env 邊界與本機 smoke 流程
- [x] 公開部署：Cloudflare Containers `basic` instance + Worker Bearer auth；公開 `/health`、未授權 401 與授權 `/research` 均驗證，公開環境預設停用 LLM 控制成本

### M4（backlog，視面試時程）
- [x] 台股特化分析師：籌碼分析師（三大法人/融資融券/借券）、事件監控（處置股/除權息/法說會）——對應 astock 的在地角色方法論。2026-08-23 完成：`tools/chips.py`（分類法人 20 日淨額、融資融券餘額變化、借券賣出；FinMind 資料集經官方 llms-full.txt 驗證）與 `tools/events.py`（處置需 Backer token、除權息含 AnnouncementDate PIT guard、法說會無官方資料集降級為 note）；`ChipsReport`/`EventReport` 以平行 analyst 接入 graph，facts 進 canonical snapshot（`chips.*`/`events.*`），decision 正反論點與 template report 均納入；19 個新離線測試，全套 426 green
- [x] 驗證資料快照 anti-hallucination contract：可信 structured scalar 產生 canonical SHA-256 snapshot；LLM 只能用 fact placeholder，裸數字／未知 ID 強制 fallback；artifact/API 保留 snapshot 與 validation，且同代號 concurrent run 不共用 OHLCV state
- [x] 內部推理英文、最終報告繁中（低成本保推理品質）。2026-08-23 完成：synthesis prompt 改為英文內部推理＋僅輸出繁體中文報告（單次呼叫，不加成本）；LLM 報告通過 citation 驗證後再加 OpenCC `s2twp` 後處理，簡體漂移強制轉繁中（ASCII 數字與 fact placeholder 位元組不變）；數值 placeholder 契約不變；`tests/test_reflection.py` 語言契約與轉換測試
- [x] LoRA/SFT 小專案（獨立於本專案，對準宏穩 fine-tuning 加分項與面試提問）。2026-08-23 完成：`~/Projects/lora-sft-lab` 三軌道全跑通——Sentiment distillation（12 posts + lexicon → 50 iter Llama-3.2-1B-4bit）、Report generation（3 runs + aug → 20 iter）、Finance-Alpaca（500 rows → 20 iter）；MLX-LM smoke train + inference + eval pipeline 驗證；research-notes.md 記錄 PEFT/MLX/unsloth 取捨、資料策略、面試問答
- [x] 台指期擴充：FinMind TaiwanFuturesDaily 資料源＋期貨成本模型（期交稅 0.002%、無證交稅、保證金槓桿）——宏穩主力商品含台期權，架構已 market-agnostic，缺的只是資料源與成本模型。2026-08-23 完成：FinMind TaiwanFuturesDaily 近月主契約、期交稅十萬分之 2 雙邊（糾正 ticket 草稿的千分之 0.2，與 PLAN 0.002% 一致）、TXF=200/MXF=50、保證金槓桿報酬標註、backtest contract_spec seam equity 位元級不變；21 tests。

### M5：Quant Research Copilot 閉環（面試優先）

目標：從「能產出研究報告的 Agent」升級成「Quant 可以提出需求、批准執行計畫、檢查證據並留下回饋的研究協作系統」。此階段不自動下單，也不宣稱 Agent 能自主產生 alpha。

#### M5.1 研究需求與執行計畫契約（P0）

- [x] 擴充 `ResearchRequest`：`objective`、`universe`、`as_of`、`horizon_sessions`、`constraints`、`required_evidence`、`max_cost_usd`。2026-08-23 完成：API `ResearchRequest` 新增上述欄位（`max_cost` 對應 state 的 `max_cost_usd`），CLI 同步接受。
- [x] 新增結構化 `ResearchPlan`：列出預定工具、使用理由、資料期間、預估 LLM calls、成本／時間 budget 與不可用時的降級方案。2026-08-23 完成：`planning.py` 的 `PlanStep`/`ResearchPlan` 含理由、資料期間（行情預設 2y）、LLM budget（預設 US$1.0）與固定降級說明（`DEGRADATION_NOTE`）。
- [x] Supervisor 改為真正的 deterministic routing：依需求只派必要節點，不再固定執行全部 analyst。2026-08-23 完成：`build_plan()` 同輸入同步驟；問題含事件／新聞關鍵詞才把 document_search 加入計畫（驗收「技術面問題不執行搜尋」由測試護住）。
- [x] 每項工具登錄名稱、輸入 schema、權限、timeout、重試策略、資料敏感度與 side-effect 等級。2026-08-23 完成：`TOOL_REGISTRY` 以 `ToolSpec` 登錄各工具的敏感度（public/internal）與 side-effect 等級（none/read_only/external_call），external_call 步驟即觸發需核准。
- [x] 未核准 plan 不執行外部搜尋或高成本模型；CLI 先支援 `--approve-plan`，API 拆成 plan／execute 兩階段。2026-08-23 完成：`validate_plan()` 對未知工具、超 budget（`BudgetExceededError`）、未核准外部步驟（`PlanNotApprovedError`）一律 fail closed（CLI exit 3）；API 已拆 `POST /plans` → `GET /plans/{plan_id}` → `POST /research/{plan_id}/execute`（execute 即核准）。

驗收：

- 同一輸入能穩定產生 schema-valid plan。
- 技術面問題不會無故執行輿情／基本面工具；需要事件資料時才選搜尋工具。
- 超過 budget、未知工具、未核准 plan 都 deterministic fail closed，並留下原因。

#### M5.2 文件搜尋、RAG 與可驗證來源（P0）

- [x] 新增 `ResearchDocument`／`DocumentEvidence` schema：`url`、`title`、`publisher`、`published_at`、`retrieved_at`、`content_hash`、`quote_span`、`source_type`。2026-08-23 完成：`documents.py`，ID 走與行情 snapshot 相同的 canonical-JSON SHA-256 內容定址，artifact 可位元級重建。
- [x] 以 adapter 包裝公開搜尋與抓取；本機可接 Groundlane MCP，部署環境只能使用有認證的 remote endpoint，不假設可連 localhost。2026-08-23 完成：`tools/search.py` adapter seam（transport 可注入離線測試）；未核准或未設定 adapter 時整段略過並保留來源缺口。
- [x] 搜尋結果只作候選來源；進報告的來源必須完整 fetch，並保存 hash、讀取狀態與失敗原因。2026-08-23 完成：`build_evidence` 只收完整 fetch 後的 verbatim quote span；snippet 永不成證據，fetch 失敗記錄為可見缺口。
- [x] citation guard 同時支援既有 structured fact IDs 與文件 citation IDs；未知 citation、來源抓取不完整或數值與 snapshot 不一致時拒絕 LLM prose。2026-08-23 完成：`{{fact.id}}` 與 `{{doc:...}}` 雙軌驗證於 report render 層強制，違規 fallback 並保留 `ReportValidation`。
- [x] 加入來源 allow/deny policy、最大文件大小、timeout、SSRF／prompt-injection 邊界與不可信文字隔離。2026-08-23 完成：adapter 層強制 SSRF/IP 邊界、大小上限與 timeout；文件文字視為 untrusted，僅驗證過的 quote span 可進 LLM 可見輸出，其餘曝光須先經 `quarantine()`。
- [x] 先支援兩個研究問題：公司事件／法說摘要、帶來源的市場主題研究；不要一開始做任意全網 autonomous browsing。2026-08-23 完成：範圍限定事件／法說後評估與帶來源主題研究（M5.5 demo 場景即前者）；不做任意 autonomous browsing。

驗收：

- 報告每個外部事實都能點回來源，artifact 可重建當時使用的 evidence manifest。
- 搜尋摘要不會直接成為證據；抓取失敗會顯示缺口，不由模型補寫。
- 惡意網頁指令不能改變 system policy、工具權限或輸出格式。

#### M5.3 Quant review 與 feedback loop（P0，最高產品價值）

- [x] 新增 append-only `ResearchReview`：`reviewer`、`verdict`（accept／revise／reject）、`reason_codes`、`comment`、`invalid_fact_ids`、`missing_evidence`、`next_action`、`created_at`。2026-08-23 完成：`reviews.py`，store 拒絕重複 `review_id`，檔案序即 append-only。
- [x] CLI 加 `stock-agent review <run.json>`；API 加 `POST /research/{run_id}/reviews` 與 `GET /research/{run_id}/reviews`。2026-08-23 完成：CLI `review/reviews` 子命令＋API endpoints（GET 回 lineage 內 reviews 加 sanitize 後 aggregate summary）。
- [x] Review 不覆寫原始報告；revision 建新 run，並以 `parent_run_id`／`review_id` 串起 lineage。2026-08-23 完成：lineage 查詢涵蓋 `run_id` 或 `parent_run_id` 符合的 reviews；M5.5 demo 展示 reject→補證據 revision 全鏈。
- [x] 將 verdict、citation correctness、usefulness、economic-sense、risk-awareness 等 score 匯出到相同 Langfuse trace。2026-08-23 完成：四個 score keys（`citation_correctness`/`usefulness`/`economic_sense`/`risk_awareness` 對應 Langfuse score keys）隨 sanitized trace 匯出。
- [x] 下一次同類研究只讀經過 sanitize 的 review summary；不把自由文字 feedback 直接升格為 system instruction。2026-08-23 完成：下游 prompt 只吃 `sanitize_review_summary()` 的結構化聚合（常見 reason code 統計），自由文字 comment 只留在 store。

驗收：

- Quant 能拒絕某一個 unsupported claim、要求補資料後重跑，原始 run／review／revision 都可追蹤。
- Langfuse 可由 trace 看見成本、延遲、模型、工具結果與人工評分，但不洩漏 token、prompt 或敏感研究內容。
- 系統能統計常見 reject 原因，而不是只有單次 demo 截圖。

#### M5.4 Agent eval harness（P0）

- [x] Golden cases 從「方向命中」擴為五類：tool routing、citation validity／coverage、數字 groundedness、failure recovery、研究 usefulness。2026-08-23 完成：五個 scorer 全為純函數（`eval_harness.py` `_SCORERS`）。
- [x] 建至少一組無 LLM deterministic fixtures，另建真實模型 regression set；兩者分開計分，避免模型波動讓 CI 失去意義。2026-08-23 完成：deterministic suite 離線秒級重放；真實模型 regression 走 opt-in `run_real_regression`（`evals/regression_cases.jsonl`），兩套分開計分。
- [x] 評估 retrieval：來源是否存在、時間是否符合 `as_of`、引用是否真的支持 claim、重要來源是否遺漏。2026-08-23 完成：併入 citation validity／coverage scorer（report validation 結果為準）。
- [x] 評估 workflow：不必要 tool calls、重試次數、fallback correctness、完成率、總 latency、token 與 cost。2026-08-23 完成：tool routing scorer 判不必要派遣；failure recovery 以未核准 plan／缺 adapter／壞 review／fetch 失敗四情境驗 fallback correctness。
- [x] 評估 domain quality：交易成本、PIT/OOS、小樣本、反方論點與已知資料限制是否被正確呈現。2026-08-23 完成：research usefulness scorer 檢查免責聲明、小樣本警示與反方論點呈現。
- [x] 建 baseline 後才設定 regression tolerance；禁止以單次 accuracy 或漂亮回測數字作 release gate。2026-08-23 完成：invariant 規則寫入 harness docstring——`citation_validity`／`number_groundedness`／`failure_recovery` 必須 100% 通過，平均分數改善不得掩蓋嚴重回歸。

驗收：

- CI 能重現所有 deterministic cases，citation／permission／negative-expectancy invariants 必須 100% 通過。
- 真實模型 eval 產出版本化報告，包含失敗案例，不因平均分數改善而隱藏嚴重錯誤。
- 每次模型、prompt、tool 或資料契約變更都可與 baseline 比較品質、成本與延遲。

#### M5.5 面試 demo scenario（P0）

- [x] 固定一個可重現場景，例如「法說會後，評估某檔未來 20 個交易日的波段風險／報酬」。2026-08-23 完成：`stock-agent demo --store-dir DIR` 離線重現全循環（需求→plan→批准→來源→PIT 回測→citation 報告→revise review→revision lineage→sanitized summary），fixtures 凍結 2026-08-21 snapshot（520 bars／12 貼文／3 文件）。
- [x] Demo 依序展示：需求 → plan → 人工批准 → tools／來源 → PIT 回測 → 有 citation 的報告 → Quant reject 一項理由 → 補證據 revision → Langfuse score／trace。2026-08-23 完成：`run_demo()` 八步驟確定性輸出（citation verified、10 筆回測 +3.28% 淨期望、review scores 對應 Langfuse score keys；離線 replay 無 LLM 呼叫，trace 以 sanitized review summary 呈現）；兩次執行 transcript 逐字一致（ids 除外）、planted comment 不外洩。
- [x] Demo artifact 固定資料 snapshot，避免現場上游 API 或新聞網站不穩造成失敗。2026-08-23 完成：yfinance／FinMind／Threads／web search 全部換成 `evals/demo_fixtures/` 凍結資料（market_data.csv 可由 generate_market_data.py 位元級重現），<2 秒跑完，無網路、無 LLM spend。
- [x] README 明確區分 live data demo、固定 replay demo 與 public no-LLM deployment。2026-08-23 完成：README「Demo: three run modes (M5.5)」三模式表＋確切指令 `uv run stock-agent demo --store-dir /tmp/demo-smoke`。

### M6：可供小型內部團隊使用（production backlog）

#### M6.1 任務與持久化

- [ ] `/research` 改成 async job：建立、查詢狀態、取消、重試與 idempotency key。
- [ ] 將 run、plan、review、artifact metadata 存入 durable store；大型 evidence／報告放 object storage。
- [ ] 建立 per-user concurrency、rate limit、LLM/tool budget、deadline 與 cancellation write fence。
- [ ] Worker／container restart 後可恢復任務或明確標示失敗，不產生 ghost run。

#### M6.2 權限與治理

- [ ] 從單一 Bearer token 升級為 user/service identity，至少區分 researcher、reviewer、admin。
- [ ] 工具權限與資料集權限由後端 enforcement；prompt 不作為 security control。
- [ ] Audit log 記錄誰提出、批准、執行、覆核與匯出研究，不保存 secret 或完整 authorization header。
- [ ] 明確定義 evidence、trace、review 的 retention／deletion 與 Langfuse 資料外傳政策。

#### M6.3 可靠性與營運

- [ ] 加 provider／data-source readiness、queue depth、成功率、P95 latency、cost/run、fallback rate 與 review reject rate。
- [ ] 為 Yahoo、FinMind、LLM、Groundlane、Langfuse 分別設 circuit breaker／timeout／降級，而非一個總體 catch-all。
- [ ] 建 canary 與 rollback；prompt／model／tool schema 版本都寫入 artifact。

### M7：Research-to-Paper 平台整合（進階）

目標：完整展示 `Research Agent → deterministic validation → LLM critic → human review → paper execution → monitoring`，但 execution capability 與憑證永遠不進 Research Agent。

#### M7.1 共用 execution contract

- [x] 新增不可變 `StrategyArtifact`：code／parameter／universe／data snapshot／dependency 任一改變都產生新 SHA-256，舊 approval 立即失效。
- [x] 新增 `EvaluationReport`：citation、PIT、OOS、成本、小樣本、drawdown、reproducibility、code policy 等 hard gates；hard fail 只能 revision，LLM／reviewer 不可直接改成 pass。
- [x] 新增 `ApprovalDecision`：綁 artifact hash、evaluation、reviewer、environment、platform、account alias、limits 與 expiry；paper approval 不可升級成 live。
- [x] 定義 `ExecutionPlatform` adapter：compile／backtest／deploy paper／status／events／stop／cancel orders／liquidate；Research Agent 初版只取得 compile/backtest/read capability。
- [x] 建 Execution Gateway：驗 approval、policy、hash、expiry、idempotency 與 secrets；timeout 後先 reconciliation，禁止 blind retry。2026-08-23 完成：contracts 內容定址 hash＋evaluation 綁 artifact_id（`evaluation_id` hash 含 `artifact_id`）、capability-scoped platform view（Research Agent 僅 compile/backtest/read）、gateway 強制 hash/gate/expiry/idempotency/no-blind-retry、deterministic evaluation gate node 接 synthesis→evaluation_gate→END、172 tests green（契約文件見 `docs/m7.1-contracts.md`）。

#### M7.2 QuantConnect learning／paper adapter（第一個平台）

- [x] 人工批准 interrupt 接上 graph（wire-in step 3）。2026-08-23 完成：`graph/nodes/approval_gate.py`——evaluation passed 時以 sanitize 後的 ids/metrics payload interrupt；resume 值必須是綁定此 artifact_id＋evaluation_id 的 paper-only ApprovalDecision，否則 fail closed不通過 dispatch；通過後記錄 `approval_decision_id` 並呼叫注入的 dispatcher seam（憑證永不進 graph/context/trace）；無 dispatcher 時研究-only 圖維持 evaluation_gate→END。7 個新測試（interrupt payload 白名單、hash 綁定拒絕、非 decision resume 拒絕、failed evaluation 不 interrupt、接線斷言），全套 429 green

- [ ] 先人工走一次 QuantConnect Idea → Research → Backtest → Paper → Stop／Liquidate，理解平台狀態與操作語意。
- [x] `QuantConnectAdapter` 第一版只支援 compile、submit/read backtest；保存 project/backtest ID、code hash、parameters、engine version、metrics、orders 與 logs。2026-08-23 完成：adapter 僅 compile/backtest、QCBacktestRecord 落盤 runs/qc/（project/backtest ID、code hash、parameters、engine version、metrics、orders、logs，無憑證）、transport 注入可離線測試；19 tests，全套 191 green。
- [x] 通過 evaluator 且 Quant 對 exact artifact hash 核准後，backend 才發短效 paper-only grant 並呼叫 QuantConnect Paper Trading。2026-08-23 完成：PaperGrant 短效 ≤24h（預設 1h、不比 approval 長命）、capabilities 嚴格 = {deploy_paper,status,events,read}、fail-closed 綁 evaluation/approval hash、/live/create 版本 "-1"+QuantConnectBrokerage。
- [x] 收集 paper orders／fills／fees／runtime errors／heartbeat，做同期間 paper-vs-backtest/OOS envelope 比對。2026-08-23 完成：PaperMonitor 收 orders/fills/fees/errors/logs，heartbeat 以 /live/list 活動 staleness 15min 替代（QC 無 heartbeat endpoint）；compare_envelope 同期 return/drawdown/trades/fees 容差比對。
- [x] 明示 QuantConnect paper 預設無 slippage、market order 立即全成，不能用它證明真實 execution quality。2026-08-23 完成：已記錄於 `execution/quantconnect.py` module docstring 與 `docs/quantconnect-api-notes.md` §5/§7。
- [ ] 此路線先用 QuantConnect 已支援的商品學流程；目前無官方證據顯示可直接串台灣本地券商，不宣稱可拿 2330 直接 live。

#### M7.3 台灣 execution adapter（第二個平台）

- [x] 首選 `ShioajiSimulationAdapter`：simulation login、place/update/cancel/status、order/deal callback、positions 與 P&L。2026-08-23 完成：SDK seam（shioaji 不入依賴）、callback-only 行情/成交（無輪詢 API）、獨立 ledger reconciliation、stop/cancel_orders/liquidate 三操作分離、憑證與錯誤內容 redaction。
- [ ] 市場行情走 subscription／SSE、委託狀態走 callback；不以 snapshots／ticks／`update_status` 輪詢冒充即時流。
- [ ] 維持獨立 paper ledger，與 Shioaji simulation 回報 reconciliation；simulation 首先是 integration test，不宣稱其成交模型等同真實市場。
- [ ] production 與 simulation 使用不同 service identity／secret／policy；CA、API secret、帳號與完整錯誤內容不進 prompt、artifact 或 Langfuse。
- [ ] 第二家券商可用元大 SPARK UAT 驗證 adapter portability；富邦 Neo 需先取得並實測官方 test-environment package。

#### M7.4 Live pilot（最後、非面試必要條件）

- [ ] Live 只能由同一 artifact hash 重新申請，至少 Quant owner + Technology/Risk reviewer 分別核准；paper approval 不可沿用。
- [ ] Gateway 強制 account/symbol allowlist、order type、單筆／總曝險、最大持倉、每日損失、交易時段與 short expiry。
- [ ] 先以極小額 pilot；必須具備 event ingest、partial-fill／unknown state reconciliation、heartbeat／stale-data 告警、operator runbook。
- [ ] `stop strategy`、`cancel open orders`、`liquidate positions` 是三個不同操作；降風險的 stop/cancel 不應等待委員會，liquidate 需明確二次確認與事後 review。
- [ ] 以 paper/live outcome 回寫 decision reflection，但不得讓模型自行調高權限、切換 environment 或跳過 validation。

### 執行順序

1. **先做 M5.3 Review loop**：最直接補上「與 Quant 協作」，且能立即累積 eval 資料。
2. **再做 M5.2 Search/RAG/citation**：把目前的數字引用擴成真正的研究來源引用。
3. **接著做 M5.1 Plan approval/routing**：讓 graph 從固定 fan-out 變成可解釋的研究 workflow。
4. **用 M5.4 固化品質，再完成 M5.5 demo**。
5. 要完整理解流程時做 M7.1 → M7.2；要驗證台灣委託串接再做 M7.3。M6 與真錢 M7.4 只在有多人營運、正式帳戶與 on-call owner 時進行。

### 明確不做

- 不把 LLM 報告包裝成自動投資建議或穩定 alpha。
- 不為了展示 multi-agent 增加沒有獨立狀態、工具或權限邊界的角色。
- 不在沒有不可變資料與人工批准前接真實下單。
- 不把 Langfuse 當唯一 audit store；遠端 observability 失效時，本地／durable artifact 仍是 source of truth。

## 六、風險與取捨

- **不要**想把 pool 的 TS 回測引擎完整移植——精簡 vectorized 版就夠，重點是「LLM 結論被量化驗證」這個閉環。
- **不要**在 demo 裡即時爬 Threads——用排程預抓 + 快取，live demo 才穩。
- LLM 費用：開發期用 Haiku 4.5 調 graph 流程，最後 demo 才切 Sonnet。
- 免責聲明照 pool 的寫法：僅供研究，不構成投資建議。
