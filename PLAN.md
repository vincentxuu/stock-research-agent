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
- [ ] 台股特化分析師：籌碼分析師（三大法人/融資融券/借券）、事件監控（處置股/除權息/法說會）——對應 astock 的在地角色方法論
- [x] 驗證資料快照 anti-hallucination contract：可信 structured scalar 產生 canonical SHA-256 snapshot；LLM 只能用 fact placeholder，裸數字／未知 ID 強制 fallback；artifact/API 保留 snapshot 與 validation，且同代號 concurrent run 不共用 OHLCV state
- [ ] 內部推理英文、最終報告繁中（低成本保推理品質）
- [ ] LoRA/SFT 小專案（獨立於本專案，對準宏穩 fine-tuning 加分項與面試提問）
- [ ] 台指期擴充：FinMind TaiwanFutures 資料源＋期貨成本模型（期交稅 0.002%、無證交稅、保證金槓桿）——宏穩主力商品含台期權，架構已 market-agnostic，缺的只是資料源與成本模型

## 六、風險與取捨

- **不要**想把 pool 的 TS 回測引擎完整移植——精簡 vectorized 版就夠，重點是「LLM 結論被量化驗證」這個閉環。
- **不要**在 demo 裡即時爬 Threads——用排程預抓 + 快取，live demo 才穩。
- LLM 費用：開發期用 Haiku 4.5 調 graph 流程，最後 demo 才切 Sonnet。
- 免責聲明照 pool 的寫法：僅供研究，不構成投資建議。
```
