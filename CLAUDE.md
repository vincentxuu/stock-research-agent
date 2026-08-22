# stock-research-agent — Agent 接手指南

任何 agent/session 接手前先讀這份，再讀 `PLAN.md`（單一事實來源：定位、里程碑、backlog）。

## 這個專案是什麼、為誰而做

求職作品集專案：應徵**宏穩資本 AI Engineer（金融交易）**（JD 溯源見 `docs/tw-quant-firms.md` §1）。
定位一句話：**a backtest-accountable research agent for Taiwan equities**——每個 LLM 結論都要過
回測驗證。面試標準答案與對標差異化都在 `docs/similar-projects.md`，不要重新發明敘事。

## 現況（2026-08-22）

- M0/M1/M2 完成，含 deterministic `atr_2r_v1` 目標價/止損 schema（LLM 不產價）
- M3：eval、walk-forward/run card、報酬反思、雙模型、Langfuse remote trace/成本、graph reliability、FastAPI、architecture doc 與 Cloudflare Containers 公開部署已完成
- M4：hash-addressed evidence snapshot 與 deterministic numeric citation guard 已完成；artifact schema v3
- demo GIF/MP4：已產生於 `docs/`，涵蓋公開 health、API auth、研究結果與 Langfuse evidence
- public repo：`https://github.com/vincentxuu/stock-research-agent`（`main`）
- 求職主線的其他待辦（履歷、LinkedIn 重寫、pca 公開與否）不在本 repo，見下方記憶。

## 驗證方式（改完必跑）

```bash
uv run pytest -q          # 全套必須全過，不要在文件寫死測試數
uv run ruff check .       # 必須乾淨
STOCK_AGENT_NO_LLM=1 uv run stock-agent research 2330   # 端對端，離線規則式路徑
STOCK_AGENT_NO_LLM=1 uv run python evals/run_eval.py     # 10-case PIT golden eval
uv run stock-agent walk-forward 2330                    # 5y rolling OOS + run card
uv run stock-agent trace runs/<decision>.json           # sanitized local LLM trace/cost
```

## 架構速覽與關鍵慣例

- graph：`src/stock_agent/graph/build.py`。supervisor 平行 fan-out 三 analyst（同 superstep），
  technical → backtest → reflection，join edge `["reflection","sentiment","fundamental"]` → synthesis。
  **注意**：join edge 等所有列出的節點；若改成動態子集派遣，必須同步改 join，否則卡死。
- state：全 Pydantic（`graph/state.py`）；平行節點共寫的欄位要加 reducer（`errors` 已是範例）。
- 回測紀律不可退讓：causal 因子、次日開盤進場、台股成本（手續費 1.425‰×2＋證交稅 3‰）、
  持倉不重疊、小樣本掛警告。tests/test_backtest.py 的 look-ahead 測試護著這件事。
- LLM report 的數字只能透過 `{{fact.id}}` 引用 `MarketDataSnapshot`；禁止把裸數字驗證降級成
  prompt 建議。違規輸出必須 fallback，並保留 `ReportValidation` 供 API/artifact 稽核。
- LLM 一律走 `stock_agent/llm.py` 的 provider chain（API → claude CLI → None），不要在其他
  模組直接 import langchain 或呼叫 subprocess。LLM-backed analyst 用 `analyst` role、最後摘要用
  `synthesis` role；`STOCK_AGENT_NO_LLM=1` 是測試/demo 開關（0 不會停用）。
- 輿情**絕不 live 爬**：只讀 `data/sentiment/{代號}.json` 快取（threads-scraper 預抓）。
- FinMind 失敗要降級成 report notes，不准讓 graph 炸掉。
- 依賴用 `uv add`；風格 ruff（line-length 100）；報告文案繁中、免責聲明必留。

## 相關資源

- 調研報告：`docs/tw-quant-firms.md`（公司/薪資/面試題）、`docs/similar-projects.md`（對標＋12 條借鏡設計）
- 跨 session 記憶：`~/.claude/projects/-Users-xiaoxu-Projects/memory/job-hunt-llm-quant-role.md`
  （求職全局：優勢盤點、敘事、履歷分層——改動求職策略時同步更新它）
- 參考實作：`~/Projects/python-coding-agent`（claude CLI 委派模式）、`~/Projects/swing-screener`
  （指標來源）、`~/Projects/threads-scraper`（輿情資料產生端）

## 下一步（依優先序）

1. 求職主線：履歷＋LinkedIn 重寫（比 M3 優先，職缺開著）
2. M4 backlog 見 PLAN.md（台股特化分析師、台指期擴充、LoRA 小專案）
