# 同類開源專案對標分析

> 調查日期：2026-08-22。星數、最後更新時間均取自 GitHub API 當日快照。
> 用途：(1) stock-research-agent 的差異化定位 (2) 借鏡設計 (3) 面試答辯素材。

## 調查範圍與方法

以 GitHub API（`search/repositories` + repo metadata + raw README/原始碼）為主要證據來源。深入讀了 TauricResearch/TradingAgents 的 README 與 `tradingagents/graph/setup.py`、`conditional_logic.py` 原始碼；其餘專案以 README 為準。標注「未查證」者表示未讀到一手證據。

---

## 一、最重要對標：TradingAgents

### TauricResearch/TradingAgents

- **URL**：https://github.com/TauricResearch/TradingAgents ｜ 論文：https://arxiv.org/abs/2412.20138
- **星數**：99,207（fork 19,126）｜ **最後 push**：2026-07-18 ｜ **License**：Apache-2.0
- **技術棧**：Python + LangGraph，多 LLM provider（OpenAI/Anthropic/Google/DeepSeek/Qwen/GLM/Bedrock/Ollama/任意 OpenAI-compatible endpoint），CLI（rich TUI）
- **Agent 架構**（讀原始碼確認）：
  - **Analyst 團隊**：Market（技術指標）、Sentiment（新聞+StockTwits+Reddit）、News（宏觀）、Fundamentals 四位分析師，每位帶 tool-calling 迴圈與訊息清理節點（`Msg Clear`）。
  - **關鍵事實：分析師是「串行」執行，不是平行。** `graph/setup.py` 中 `add_edge(START, 第一位分析師)`，每位分析師的 clear 節點接到下一位分析師，跑完最後一位才進辯論。
  - **Researcher 辯論**：Bull vs Bear 多輪辯論（`should_continue_debate`，`max_debate_rounds` 可調），由 Research Manager（深思考模型）裁決產出投資計畫。
  - **下游**：Trader 產出交易方案 → Aggressive/Conservative/Neutral 三方風險辯論 → Portfolio Manager 最終決策（五級評等）。
  - **雙模型分層**：`quick_think_llm` 跑分析師/辯手，`deep_think_llm` 跑 Research Manager 與 Portfolio Manager。
- **資料源**：Yahoo Finance（任何有 exchange suffix 的市場）、Alpha Vantage、FRED、Polymarket、StockTwits、Reddit。v0.3 加入「verified data-access contract」：價格與指標主張須落地在驗證過的資料快照上，並修了 Alpha Vantage 的 look-ahead 過濾。
- **記憶與持久化**：每次 run 追加決策到 `~/.tradingagents/memory/trading_memory.md`；下次跑同一檔股票時抓「已實現報酬（raw + 相對 SPY 的 alpha）」生成一段反思，注入 Portfolio Manager prompt。LangGraph checkpoint resume（per-ticker SQLite），中斷可續跑。
- **有無回測/eval**：**沒有內建回測引擎**（repo tree 中無 backtest 模組）。README 明言「Backtest results are not guaranteed to match any published figure…treat the framework as a research scaffold」，只有事後的單筆決策反思。
- **亮點**：角色分工完整、辯論機制成熟、資料防幻覺契約、決策日誌+反思閉環、checkpoint 工程化。
- **弱點**：分析師串行（延遲高、未展示 LangGraph 平行能力）；無系統性回測/eval 閉環；README 自承重現性有限；資料源以美股為中心，台股僅能靠 Yahoo `.TW` suffix 拿到通用行情，無在地制度與籌碼資料。

### 高星衍生 fork（證明「市場在地化」是被市場驗證的方向）

| 專案 | 星數 | 最後 push | 重點 |
|---|---|---|---|
| [hsliuping/TradingAgents-CN](https://github.com/hsliuping/TradingAgents-CN) | 31,305 | 2026-07-24 | 中文增強版，A股/港股適配、國產 LLM（火山方舟等）。**License 混合**：部分 Apache 2.0、部分需商業授權 |
| [simonlin1212/TradingAgents-astock](https://github.com/simonlin1212/TradingAgents-astock) | 3,051 | 2026-08-19 | A股深度特化（詳下） |
| [KylinMountain/TradingAgents-AShare](https://github.com/KylinMountain/TradingAgents-AShare) | 784 | 2026-08-21 | 14 名 agent + 全流程辯論可視化 Web 產品：辯論 Drawer、Token 級串流、自選股定時分析、持倉看板、結構化研報庫（方向/置信度/目標價/止損價） |

**TradingAgents-astock 值得單獨拆解**（README 寫得很清楚）：
- 4 位原版分析師之外，新增 3 個 **A股特化角色**：政策分析師（政策市）、游資追蹤師（龍虎榜）、解禁監控師（限售解禁）——理由都對應該市場的定價結構。
- 交易規則落地：T+1、漲跌停、最小手數、ST 全覆蓋；alpha 基準從 SPY 換成滬深300。
- 資料層全免費直連（mootdx TCP、騰訊、東財、新浪、同花順），並針對東財做了工程化防封：統一節流入口 `_em_get()`（串行 ≥1s + 隨機抖動 + Keep-Alive），還實測了東財風控閾值。
- 語言決策：**中文報告、內部辯論保持英文**以保推理品質。

---

## 二、其他高星 LLM 交易/投研 agent

### virattt/ai-hedge-fund

- **URL**：https://github.com/virattt/ai-hedge-fund ｜ **星數**：62,986（fork 11,076）｜ **push**：2026-08-07 ｜ MIT
- **架構**：投資人 persona agents（正重構為可插拔、**可回測的 "alpha models"**）。核心抽象是 **mandate 檔**（YAML）：把「基金＝策略+人員+風控+資金+調倉節奏」宣告成設定檔，ticker 在執行時才指定。
- **回測**：有——`--backtest` 對 mandate 跑歷史，畫 equity curve 對比 benchmark。
- **資料源**：Financial Datasets API（付費）+ 各家 LLM。
- **亮點**：`pipx install aihf` 的產品化程度；fund-as-config 抽象；教育定位誠實。
- **弱點**：分析深度不如 TradingAgents 的辯論鏈；資料源綁付費 API；美股中心。

### HKUDS/Vibe-Trading

- **URL**：https://github.com/HKUDS/Vibe-Trading ｜ **星數**：31,432 ｜ **push**：2026-08-22
- **定位**：自然語言 → 策略碼 → 回測 → 報告的「研究工作區」，不是固定 pipeline。多 agent 團隊（investment/quant/crypto/risk）是其中一個功能。
- **亮點**：**回測驗證做得最重**——Monte Carlo、Bootstrap、Walk-Forward、run cards、PIT（point-in-time）資料；23 個免費資料源按「被封 IP 風險」排序自動 fallback；462 條 alpha 的 alpha zoo 一鍵 IC 檢驗；Shadow Account 行為診斷。
- **弱點**：巨型工具箱（README 240KB），單一研究 pipeline 的可講性反而低；無台股資料源（A/HK/US/加/印/韓）。
- 同組織 [HKUDS/AI-Trader](https://github.com/HKUDS/AI-Trader)（21,490 星，push 2026-06-11）主打全自動交易，定位偏執行而非研究。

### ginlix-ai/LangAlpha

- **URL**：https://github.com/ginlix-ai/LangAlpha ｜ **星數**：1,682 ｜ **push**：2026-08-22
- **定位**：「Claude Code for Financial Market」。LangGraph 主 agent 經 `Task()` 工具 **平行派遣隔離 context 的 subagents**，可中途追加指令（steering）、斷線重建。
- **亮點**：harness 工程極強——middleware stack（動態 skill 載入、auto-compaction、大工具結果外移到 workspace）、**provenance middleware**（每個外部資料源逐筆記錄 provider/時間戳/內容指紋，UI 呈現 Sources 面板）、SSE 斷線重放。
- **弱點**：通用投研 copilot，無固定的多角色辯論/回測驗證結構；重前後端基建，單人作品集難以對標其工程量。

---

## 三、學術系專案

| 專案 | 星數 | 最後 push | 一句話 | 論文 |
|---|---|---|---|---|
| [pipiku915/FinMem-LLM-StockTrading](https://github.com/pipiku915/FinMem-LLM-StockTrading) | 945 | **2024-08-18（已停更）** | 單 agent，三模組：Profiling（角色設定）、**分層記憶**（模擬人類交易員認知結構、可調 cognitive span）、Decision-making | [2311.13743](https://arxiv.org/abs/2311.13743)（ICLR Workshop） |
| [MingyuJ666/Stockagent](https://github.com/MingyuJ666/Stockagent) | 694 | 2026-06-16 | **市場模擬器**而非研究助理：多 agent 模擬投資人交易行為，研究外部因素影響；特別處理 LLM 先驗知識的 test-set leakage | [2407.18957](https://arxiv.org/abs/2407.18957)（ACM TIST） |
| [FinStep-AI/ContestTrade](https://github.com/FinStep-AI/ContestTrade) | 674 | 2025-12-22 | 內部競賽機制的多 agent 交易系統（README 未深讀，機制細節未查證） | — |
| [HKUSTDial/DeepFund](https://github.com/HKUSTDial/DeepFund) | 293 | 2026-03-18 | NeurIPS'25，基金投資 pilot（架構細節未查證） | — |

## 四、平台級基礎設施（非直接對標，面試常被一起問）

| 專案 | 星數 | 最後 push | 定位 | 與本專案的關係 |
|---|---|---|---|---|
| [AI4Finance-Foundation/FinRL](https://github.com/AI4Finance-Foundation/FinRL) | 16,066 | 2026-07-13 | 金融**深度強化學習**框架：三層（applications/agents/meta），train-test-trade pipeline，A2C/PPO/SAC 等 | 不是 LLM agent；是「RL 決策」路線，與 LLM 推理路線互補 |
| [AI4Finance-Foundation/FinGPT](https://github.com/AI4Finance-Foundation/FinGPT) | 21,130 | 2026-08-02 | 金融 LLM **微調**（LoRA/RLHF，對比 BloombergGPT 的低成本路線）+ 資料集 | 模型層，不做 multi-agent 編排 |
| [AI4Finance-Foundation/FinRobot](https://github.com/AI4Finance-Foundation/FinRobot) | 7,829 | 2026-07-27 | 四層 AI Agent 平台（Agents / Financial LLM / LLMOps+DataOps / 基礎模型層），Financial CoT（編排引擎未查證） | 平台野心大、單一 pipeline 聚焦度低 |
| [microsoft/qlib](https://github.com/microsoft/qlib) | 47,824 | 2026-07-23 | AI 量化平台（監督學習/RL），配 RD-Agent 自動化研發 | 傳統量化基準；其 Alpha158 因子庫可當回測節點的對照組 |

另有清單型資源 [LLMQuant/awesome-trading-agents](https://github.com/LLMQuant/awesome-trading-agents)（386 星，2026-08-13 更新），收錄本文多數專案，可持續追蹤。

## 五、台灣本土台股 agent 專案：幾乎空白

GitHub 搜尋「台股 + agent / LLM」，**沒有任何超過 10 星的台股 LLM agent 專案**（2026-08-22 快照）：

| 專案 | 星數 | 重點 |
|---|---|---|
| [sacahan/CasualTrader](https://github.com/sacahan/CasualTrader) | 9 | 最完整的一個：可即時觀戰的台股 AI 交易模擬平台，OpenAI Agent SDK + MCP（casual-market-mcp 提供 21 個台股工具：股價/財報/籌碼/融資融券），TRADING/REBALANCING 雙模式，WebSocket 觀戰，多模型競技 |
| [PorscheWen/Stock_AI_Agent](https://github.com/PorscheWen/Stock_AI_Agent) | 2 | TWSE 漲停掃描 + Claude 催化劑分析 + LINE 推播 |
| [WayneSHC/EarningsWatch](https://github.com/WayneSHC/EarningsWatch) | 0 | 法說會語氣矛盾偵測，LangGraph + BigQuery Vector Search + RAGAS 評估 |
| [JamesLeeCY/precision-weighted-investment-agent](https://github.com/JamesLeeCY/precision-weighted-investment-agent) | 0 | 多 agent 精度加權合成 + 走時序回測與校準評估 |
| [Ken2Hung/twstock-skills](https://github.com/Ken2Hung/twstock-skills) | 0 | Claude skills 讀 FinMind 做基本面×技術面×籌碼面選股 |

另值得注意台灣開發者 jason8745 的兩個專案：[llm-stock-team-analyzer](https://github.com/jason8745/llm-stock-team-analyzer)（32 星，LangGraph 串行 Market/News 分析師 + Bull/Bear 辯論 + Trader，架構是 TradingAgents 的精簡版）與 [llm-agent-trader](https://github.com/jason8745/llm-agent-trader)（458 星，LLM 決策 + yfinance 回測 + FastAPI/Next.js）——分析與回測拆成兩個 repo，**沒有一個專案把「multi-agent 研究 → 回測驗證」做成同一條閉環**。

---

## 六、橫向對比表

| 專案 | 星數 | 編排 | 分析師平行? | 反方/辯論 | 回測閉環 | 台股在地資料 |
|---|---|---|---|---|---|---|
| TradingAgents | 99.2k | LangGraph | ❌ 串行 | ✅ Bull/Bear + 風險三方 | ❌（僅事後反思） | ❌（僅 Yahoo `.TW` 行情） |
| ai-hedge-fund | 63.0k | 自建 | 未查證 | ❌（persona 並列） | ✅ equity curve vs benchmark | ❌ |
| Vibe-Trading | 31.4k | 自建 workspace | ✅ swarm | 部分（review teams） | ✅✅ WF/MC/Bootstrap | ❌ |
| TradingAgents-CN | 31.3k | LangGraph | ❌（承上游） | ✅ | ❌ | ❌（A股/港股） |
| TradingAgents-astock | 3.1k | LangGraph | ❌（承上游） | ✅ + 3 個 A股角色 | ❌ | ❌（A股） |
| LangAlpha | 1.7k | LangGraph | ✅ Task() subagents | ❌ | ❌ | ❌ |
| FinMem | 0.9k | 單 agent | — | ❌ | ✅（論文實驗） | ❌ |
| CasualTrader（台） | 9 | OpenAI Agent SDK | 未查證 | ❌ | ❌（模擬交易非回測） | ✅ MCP 21 工具 |
| **stock-research-agent（本專案）** | — | LangGraph | ✅ Supervisor fan-out | ✅ devil's advocate | ✅ 圖內回測節點 | ✅ |

---

## 差異化定位建議

基於上面實際查到的對標弱點，本專案該主張的定位（每一條都能被引用佐證）：

1. **「回測驗證閉環」是對 TradingAgents 最鋒利的差異點。** TradingAgents README 白紙黑字寫「treat the framework as a research scaffold, not a strategy with a fixed, replicable return」，repo 裡沒有回測模組；它的閉環只有「下次跑同一檔時抓已實現報酬做一段反思」。本專案把回測節點放進 LangGraph 圖裡、對 LLM 結論做量化驗證，是把「LLM 說的」跟「市場資料驗的」接在同一條 pipeline——這正好是 LLM Agent × 量化職缺要的複合能力。面試被問「跟 TradingAgents 有什麼不同」的標準答案：**它辯論完就輸出，我辯論完還要過回測這一關；它串行跑分析師，我用 Supervisor 平行派遣。**

2. **「平行 fan-out」是可以拿原始碼當證據的技術差異。** TradingAgents 的 `graph/setup.py` 把四位分析師用 clear 節點串成一條鏈；本專案用 LangGraph 的平行分支同時派遣技術/輿情/基本面分析師，延遲是 max() 不是 sum()，而且展示了對 LangGraph fan-out/fan-in（`Send` / reducer）的真實掌握，而非只會抄串行模板。

3. **台股是無人佔領的利基，而且「市場在地化」已被 A股 fork 驗證有市場。** TradingAgents-astock（3.1k 星）與 TradingAgents-CN（31.3k 星）證明：把通用框架深度適配到一個本地市場（在地資料源＋在地制度＋在地角色）本身就是高價值貢獻。而台股這個位子是空的——全 GitHub 沒有超過 10 星的台股 LLM agent 專案。主張：本專案之於台股 = TradingAgents-astock 之於 A股，但**還多了對方沒有的回測驗證層**。具體在地性：FinMind/證交所公開資料、三大法人籌碼、融資融券、處置股/注意股制度、10% 漲跌幅與現股當沖規則——這些 Yahoo Finance 的 `.TW` suffix 全給不了。

4. **devil's advocate 是「成本感知」的反方設計，講法要對。** 對比 TradingAgents 的 Bull/Bear 多輪辯論＋風險三方辯論（一次 run 十幾次深思考呼叫），本專案在 Synthesis 內建單次反方論點是刻意的 cost/latency trade-off——面試時主動講「我知道完整辯論長什麼樣（引 TradingAgents），我選擇輕量化並用回測節點補償驗證強度」比假裝沒看過對標高明得多。

5. **誠實的邊界**：不主張「打敗」6 萬星專案的完整度；主張的是「一條垂直、可驗證、在地化的研究 pipeline」，工程密度（結構化輸出、checkpoint、eval）看齊 TradingAgents v0.3 的方向。

## 值得借鏡的設計（可直接開 issue 的粒度）

1. **決策日誌＋已實現報酬反思**（源：TradingAgents「Persistence and Recovery」）：每次 run 落盤決策；下次分析同一檔股票時，抓已實現報酬與相對 **0050（或加權報酬指數）** 的 alpha，生成一段反思注入 Synthesis prompt。等於把回測節點的結果餵回記憶，形成跨 run 學習。
2. **驗證資料快照（anti-hallucination data contract）**（源：TradingAgents v0.3 "verified data-access contract"）：分析師引用的每個價格/指標數字必須來自程式化產生的資料快照，不准 LLM 自行生成數字；公司身分（股號→公司名）在任何 agent 跑之前就確定性解析。
3. **回測節點的 look-ahead 防護**（源：TradingAgents v0.3.1 "Alpha Vantage look-ahead filtering"、Vibe-Trading 的 PIT 資料）：回測節點只允許取用 as-of 分析日之前的資料，財報用公告日而非期末日對齊——這是量化面試必考的 point-in-time 紀律，做出來要在 README 明寫。
4. **雙模型分層**（源：TradingAgents `quick_think_llm`/`deep_think_llm`）：分析師用便宜快模型，Synthesis/最終決策用深思考模型，config 可切換。順帶支援任意 OpenAI-compatible endpoint。
5. **台股特化分析師角色**（源：TradingAgents-astock 的政策/游資/解禁三角色方法論）：對應台股定價結構新增「籌碼分析師」（三大法人買賣超、融資融券、借券）與「事件監控」（處置股/注意股、除權息、庫藏股、法說會）。每個角色要能像 astock 一樣用一句話回答「為什麼台股需要這個角色」。
6. **資料源節流與防封**（源：TradingAgents-astock `_em_get()`：串行 ≥1s + 隨機抖動 + Keep-Alive 復用）：對證交所/櫃買/Goodinfo 類的爬取統一走節流入口，多 agent 平行時不觸發封鎖。
7. **中文報告、英文推理**（源：TradingAgents-astock）：內部 agent 推理與辯論用英文保推理品質，最終報告輸出繁中。低成本高回報的一行決策。
8. **LangGraph checkpoint resume**（源：TradingAgents `--checkpoint`，per-ticker SQLite）：跑到一半掛掉從最後成功節點續跑，跑完自動清 checkpoint。
9. **Walk-Forward / run card**（源：Vibe-Trading）：回測節點除了單段回測，加 walk-forward 切窗；每次回測產出一張 run card（參數、資料範圍、指標、警告）落盤，作品集展示時就是現成 artifact。
10. **結構化決策 schema**（源：TradingAgents-AShare 的研報卡片、TradingAgents v0.2.4 structured-output agents）：最終輸出強制 schema：方向/信心度/目標價/止損/關鍵理由/反方論點摘要，存成可檢索的歷史研報。
11. **來源出處追蹤**（源：LangAlpha provenance middleware）：輿情分析師引用的每則新聞記 URL 與時間戳，報告附 Sources 段——對「LLM 結論可驗證」的主軸是加分項。
12. **mandate/config 化的研究任務**（源：ai-hedge-fund mandate YAML）：把「分析哪些股、哪些分析師、辯論輪數、回測窗口」宣告成 YAML，CLI 吃設定檔跑，方便批量實驗與 eval。

---

### 附：主要來源清單

- https://github.com/TauricResearch/TradingAgents （README + `tradingagents/graph/setup.py`、`conditional_logic.py`）｜ https://arxiv.org/abs/2412.20138
- https://github.com/virattt/ai-hedge-fund ｜ https://github.com/HKUDS/Vibe-Trading ｜ https://github.com/HKUDS/AI-Trader
- https://github.com/hsliuping/TradingAgents-CN ｜ https://github.com/simonlin1212/TradingAgents-astock ｜ https://github.com/KylinMountain/TradingAgents-AShare
- https://github.com/pipiku915/FinMem-LLM-StockTrading （https://arxiv.org/abs/2311.13743）｜ https://github.com/MingyuJ666/Stockagent （https://arxiv.org/abs/2407.18957）
- https://github.com/AI4Finance-Foundation/FinRL ｜ https://github.com/AI4Finance-Foundation/FinGPT ｜ https://github.com/AI4Finance-Foundation/FinRobot ｜ https://github.com/microsoft/qlib
- https://github.com/ginlix-ai/LangAlpha ｜ https://github.com/LLMQuant/awesome-trading-agents
- https://github.com/sacahan/CasualTrader ｜ https://github.com/jason8745/llm-stock-team-analyzer ｜ https://github.com/jason8745/llm-agent-trader
