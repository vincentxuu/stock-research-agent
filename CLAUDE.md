# stock-research-agent — Agent 接手指南

任何 agent/session 接手前先讀這份，再讀 `PLAN.md`（單一事實來源：定位、里程碑、backlog）。

## 這個專案是什麼、為誰而做

求職作品集專案：應徵**宏穩資本 AI Engineer（金融交易）**（JD 溯源見 `docs/tw-quant-firms.md` §1）。
定位一句話：**a backtest-accountable research agent for Taiwan equities**——每個 LLM 結論都要過
回測驗證。面試標準答案與對標差異化都在 `docs/similar-projects.md`，不要重新發明敘事。

## 現況（2026-08-23）

- M0–M3 完成（含 deterministic `atr_2r_v1` 目標價/止損 schema、walk-forward/run card、
  Langfuse remote trace/成本、FastAPI、Cloudflare Containers 公開部署與 demo）
- M4：hash-addressed evidence snapshot＋數字引用護欄（schema v3）、台指期資料源與成本模型
  （`tools/futures.py`）完成；台股特化分析師（chips 籌碼＋events 事件監控）已落地
- M5 Copilot 閉環：五個子項全部落地——planning 執行計畫契約（`planning.py`）、
  可驗證文件來源（`documents.py`＋`tools/search.py`）、append-only review loop
  （`reviews.py`，CLI `review/reviews`＋API endpoints）、agent eval harness（`eval_harness.py`）、
  M5.5 離線 demo（`stock-agent demo`，fixtures 在 `evals/demo_fixtures/`）
- M7 執行邊界：M7.1 契約鏈（`execution/contracts.py`＋gateway＋`evaluation_gate` node）完成；
  QuantConnect adapter（compile/backtest＋PaperGrant/Monitor）與 Shioaji simulation adapter 第一版完成；
  人工批准 interrupt 已接上 graph（2026-08-23：`graph/nodes/approval_gate.py`，
  evaluation passed → interrupt → ApprovalDecision 綁定驗證 → dispatcher seam；
  憑證留在注入的 dispatcher 後面，state 只記 `approval_decision_id`）
- demo GIF/MP4：已產生於 `docs/`，涵蓋公開 health、API auth、研究結果與 Langfuse evidence
- public repo：`https://github.com/vincentxuu/stock-research-agent`（`main`）；
  M4/M5/M7 實作已整批 commit（b9c821e，2026-08-23）並推上 origin
- 求職主線的其他待辦（履歷、LinkedIn 重寫、pca 公開與否）不在本 repo，見下方記憶。

## 驗證方式（改完必跑）

```bash
uv run pytest -q          # 全套必須全過，不要在文件寫死測試數
uv run ruff check .       # 必須乾淨（規則集 E/W/F/I/B/UP）
uv run ruff format --check .  # CI 會擋，改完先在本機驗
STOCK_AGENT_NO_LLM=1 uv run stock-agent research 2330   # 端對端，離線規則式路徑
STOCK_AGENT_NO_LLM=1 uv run python evals/run_eval.py     # 10-case PIT golden eval
uv run stock-agent walk-forward 2330                    # 5y rolling OOS + run card
uv run stock-agent trace runs/<decision>.json           # sanitized local LLM trace/cost
uv run stock-agent demo --store-dir /tmp/demo-smoke     # M5.5 離線八步驟全循環（<2s、零 LLM）
uv run stock-agent review runs/<run>.json --reviewer quant --verdict accept  # 人工審查
```

## 架構速覽與關鍵慣例

- graph：`src/stock_agent/graph/build.py`。流程：`supervisor → planning →` 五 analyst
  （technical/sentiment/fundamental/chips/events）**＋documents** 同 superstep 平行 fan-out；
  `technical → backtest → reflection`；join edge 等待
  `["documents","reflection","sentiment","fundamental","chips","events"]` → `synthesis`
  → `evaluation_gate` → END。
  **注意**：join edge 等所有列出的節點；若改成動態子集派遣，必須同步改 join，否則卡死。
- 執行計畫契約（M5.1）：planning node 在任何 analyst 執行前建構 `ResearchPlan`；
  含外部搜尋或高成本模型的計畫未經 `--approve-plan` 即 fail closed（CLI exit 3）。
  未核准 plan 不執行外部搜尋、不呼叫高成本模型。
- M7 執行邊界：synthesis 之後由 deterministic `evaluation_gate`（`graph/nodes/execution_gate.py`）
  判八道 hard gates，fail-closed；LLM/reviewer 不可把 fail 改成 pass。
  契約鏈（`execution/contracts.py`）：StrategyArtifact → EvaluationReport → ApprovalDecision
  皆內容定址；paper-only（建構 live approval 直接 raise）；平台憑證只在 Execution Gateway，
  **永不進 Research Agent 的 context/prompt/trace**。
- state：全 Pydantic（`graph/state.py`）；平行節點共寫的欄位要加 reducer（`errors`、`llm_calls` 已是範例）。
- 回測紀律不可退讓：causal 因子、次日開盤進場、台股成本（現貨：手續費 1.425‰×2＋證交稅 3‰；
  期貨：期交稅十萬分之 2 雙邊＋保證金槓桿，經 `contract_spec` seam）、
  持倉不重疊、小樣本掛警告。tests/test_backtest.py 的 look-ahead 測試護著這件事；
  `contract_spec=None` 時 equity 路徑必須位元級不變。
- LLM report 的數字只能透過 `{{fact.id}}` 引用 `MarketDataSnapshot`，文件來源只能透過
  `{{doc:...}}` 引用驗證過的 quote span；禁止把裸數字驗證降級成 prompt 建議。
  違規輸出必須 fallback，並保留 `ReportValidation` 供 API/artifact 稽核。
- LLM 一律走 `stock_agent/llm.py` 的 provider chain（API → claude CLI → None），不要在其他
  模組直接 import langchain 或呼叫 subprocess。LLM-backed analyst 用 `analyst` role、最後摘要用
  `synthesis` role；`STOCK_AGENT_NO_LLM=1` 是測試/demo 開關（0 不會停用）。
  synthesis 內部推理英文、輸出繁中（OpenCC s2twp 後處理，簡體漂移強制轉換）。
- 外部文件文字一律視為 untrusted：只有驗證過的 verbatim quote span 可進 LLM 可見輸出；
  SSRF／prompt-injection 邊界在 `tools/search.py` 的 adapter 層強制。
- 輿情**絕不 live 爬**：只讀 `data/sentiment/{代號}.json` 快取（threads-scraper 預抓）。
- FinMind 失敗要降級成 report notes，不准讓 graph 炸掉。
- 依賴用 `uv add`；風格 ruff（line-length 100）；報告文案繁中、免責聲明必留。

## 相關資源

- 調研報告：`docs/tw-quant-firms.md`（公司/薪資/面試題）、`docs/similar-projects.md`（對標＋12 條借鏡設計）
- 設計文件：`docs/architecture.md`（設計決策）、`docs/m7.1-contracts.md`（執行契約細節）、
  `docs/quantconnect-api-notes.md`（QC API 語意）、`docs/dispatch-platform-setup.md`（平台申請）
- 跨 session 記憶：`~/.claude/projects/-Users-xiaoxu-Projects/memory/job-hunt-llm-quant-role.md`
  （求職全局：優勢盤點、敘事、履歷分層——改動求職策略時同步更新它）
- 參考實作：`~/Projects/python-coding-agent`（claude CLI 委派模式）、`~/Projects/swing-screener`
  （指標來源）、`~/Projects/threads-scraper`（輿情資料產生端）

## 下一步（依優先序）

1. 求職主線：履歷＋LinkedIn 重寫（職缺開著）
2. 收斂工作區整批 commit（M4/M5/M7 實作 50+ 檔案）。2026-08-23 已修復 graph 重構遺失：
   `graph/build.py` 重建 planning／chips/events／documents_node／artifact+evaluation gate
   接線，全套驗證回綠（pytest 422、ruff、golden eval 5/10、deterministic eval 19/19、
   demo、walk-forward）
3. QC 手動走查（需 QuantConnect 帳號，見 `docs/dispatch-platform-setup.md` §1.3），
   走查筆記補進 `docs/quantconnect-api-notes.md`；interrupt 迴路本身已完成，
   剩實際平台端到端驗證
