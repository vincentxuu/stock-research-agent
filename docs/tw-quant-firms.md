# 台灣量化交易公司研究報告：從 JD 溯源到求職行動

> **研究快照：2026-08-22。** 本文中的「目標 JD」是包含 LLM Agent、LangGraph／LlamaIndex／AutoGen、回測效能優化、模型微調，以及 API／C++ 整合的 AI Engineer（金融交易）職缺。本文回答三件事：這份 JD 最可能來自哪家公司、還有哪些相近選項、面試前應如何準備。
>
> **閱讀限制：** 職缺與薪資會變動；公開職缺開價、匿名回報、公司宣傳的口徑也不同，不能直接互相比較。查不到或無法確認的資訊標為「未查證」，最終仍應以最新職缺頁與實際 offer 為準。

---

## 0. 先看結論

### 求職判斷

| 問題 | 結論 | 證據強度 |
|---|---|---|
| 目標 JD 來自哪裡？ | **宏穩資本（Holdwin Capital）AI Engineer（金融交易）** | **極高**：104 職缺的職責、框架、微調與 C++ 加分條件均逐字吻合 |
| 哪些職缺最符合「LLM Agent × 金融／量化」？ | **宏穩、VICI、Binance AI Agent、Polymer AI、BJAK AI Finance Agent、台灣人壽 AI 應用規劃、國泰人壽 GenAI** 應列同一首輪 | 高：七份完整 JD 均有 Apply，明列 Agent／RAG／LangGraph／MCP／multi-agent／LLM 與金融、投資或保險場景 |
| 備援方向是什麼？ | Binance LLM Data Scientist、Point72 Quantitative Software Developer、WorldQuant Data Scientist、Polymer Data／Full Stack、凱基金控 GenAI 可承接 Agent、pipeline、回測與 ML | 高：本輪均取得仍可 Apply 的完整職缺頁 |
| 薪資可以怎麼看？ | 宏穩與元大的公開職缺開價約 150–400 萬、200–400 萬；其他數字多為歷史徵才、匿名回報或公司宣傳 | 僅能看量級，**不可直接比較總包** |

### 建議投遞順序

| 優先序 | 對象 | 為什麼 | 投遞前先確認 |
|---|---|---|---|
| 首輪並投 | **宏穩、VICI、Binance AI Agent、Polymer AI、BJAK AI Finance Agent、台灣人壽 AI 應用規劃、國泰人壽 GenAI** | 覆蓋 Agent × 量化、agent harness、投資管理與保險／金融流程；可共用 production Agent 主履歷 | 分別確認量化落地、模型工作占比、保險／客服流程，以及年資與 hybrid 要求 |
| 條件式首輪 | **Binance Research Data Scientist、Jade Quant Researcher** | 前者直接做金融 LLM、multi-agent 與 agent eval；後者把 AI-native workflow 接到策略研究與回測 | Binance 偏核心 ML research、論文與數學門檻高；Jade 要 3+ 年且重真實投資研究 |
| 工程／ML 第二梯 | **Binance LLM Data Scientist、Point72 Quantitative Software Developer、WorldQuant Data Scientist、Polymer Data／Full Stack、宏穩 ML Engineer、凱基金控 GenAI** | 可把資料 pipeline、回測框架、LLM／ML 與 production engineering 直接轉譯 | 各自有碩士、C++／分散式、3–5 年資歷、GPU inference 或金融平台門檻 |
| 量化研究延伸 | **Timeline、WorldQuant QR、Point72 QR、Kronos QR Graduate Program** | 有初階或金融經驗非必要的入口，也保留外商品牌與量化研究密度 | 數學、研究成果、英文與交易測驗門檻；不要把 LLM 當主敘事 |

若目標明確是「LLM Agent × 金融／量化」，不必把宏穩當成單一賭注：**上述七個 Agent／GenAI 職應同輪投遞**，Binance Research Data Scientist 與 Jade 則依核心 ML／策略研究條件決定是否上調。最後志願排序仍要等面試確認團隊、職務存續性與實際 offer。雇主範圍也不只 prop shop，還包括加密平台、hedge fund／multi-manager、券商金控、保險與資產管理，詳見第 2 節。

---

## 1. JD 溯源判斷

### 1.1 最可能來源：宏穩資本（Holdwin Capital）— 信心度極高

- **比對**：104 職缺「AI Engineer (金融交易)」主要職責、條件需求、加分項目與目標 JD 的關鍵句逐字相同。來源：[104 職缺 8zm9y](https://www.104.com.tw/job/8zm9y)（2026-08 查閱）。
- **公司概況**（來源：[官網](https://www.holdwin.com.tw)、[LinkedIn](https://tw.linkedin.com/company/holdwin-capital)，2026-08 查閱）：
  - 2023 年成立，100% 自有資金的自營交易公司，不對外募資。商品涵蓋台股、期貨、選擇權、債券、ETF，兼有主觀交易與量化策略。
  - 三個部門：量化交易與研究部（Quant Team，機器學習+巨量數據訓練模型）、產業研究部、資訊部。官網明載資訊部工作包含「開發各類應用之 AI Agent 整合數據、工作流程、量化研究」，可作為職缺溯源的公司層級佐證。
  - 規模：LinkedIn 標示 11–50 人。同時在招 Quant Trader、Quant Researcher、ML Engineer、AI Engineer、C++ Engineer、QA Engineer。
  - 薪酬宣傳（公司自述，LinkedIn 2026-07 貼文，注意是行銷內容）：「工程師今年度平均年薪已突破 500 萬元，交易員平均年薪突破 1 千萬元」；並稱提撥 1 千萬元捐公益。
  - 同公司另有「C++工程師（高頻交易組）」職缺，年薪 150–400 萬（來源：[104 高頻交易搜尋結果](https://www.104.com.tw/jobs/search?keyword=高頻交易)，2026-08-19 更新）。
  - 福利描述（104）：團隊績效獎金共享、無上限個人交易淨利分潤、台股休市即放假、按摩日、20 萬內推獎金等。
- **面試情報**（來源：[面試趣 宏穩資本](https://interview.tw/c/s5YQt)，2025-10 至 2026-06 共 7–8 篇心得，2026-08 查閱）：
  - 面試評價平均 4.6/5，難度「普通～高」。多為兩關起：HR + 主管（常為視訊初面）。
  - 已知考題方向：ML 工程師被問「是否有模型訓練經驗」「fine-tuning 相關研究」；量化研究員被問「SVM kernel 選擇（RBF）」「回測績效良好但實際上線虧損的可能原因」；量化交易員被問「策略連續虧損怎麼處理」「監視大盤與策略連動性」；軟體工程師有 C++ 線上 coding test。
  - 對求職準備的意義：面試可能同時測 **LLM/ML 實作深度** 與 **回測/實盤落差、過擬合等量化常識**（見第 6 節）。

### 1.2 其他也可能開出類似 JD 的公司（供比對與備援投遞）

- **遠易通科技**（新北板橋，消費電子業背景新創）：「AI 量化交易與 AI Agent 策略工程師」，宣稱「將大師大腦代碼化與 Agent 化」，創辦人期貨背景 30 年。與你 JD 用語不同（未提 LangGraph/C++），可能性低。來源：[104 搜尋結果](https://www.104.com.tw/jobs/search?keyword=高頻交易)（2026-08 查閱）。
- **大拇哥證券投顧**：「AI 數據科學家／AI 機器學習工程師（金融投資領域）」，月薪 6 萬起，量級與目標 JD 不符。來源：[104 資料工程師分類頁](https://www.104.com.tw/jobs/search?jobcat=2007001022)（2026-08 查閱）。
- **VICI 威旭資訊**現有 LLM Algorithm Applications Engineer，公開 JD 已明列 AI Agent、RAG、LangGraph、回測與 MLOps，成為宏穩之外最直接的同軸職缺；Kronos 目前則以 QR Graduate Program 與 SRE 為主（見第 3 節）。

---

## 2. 台灣量化雇主地圖（非完整名錄）

本節用「求職時會遇到的雇主類型」分類。表內也保留少數相關技術服務商、交易平台與未在台設點的國際公司作對照；它們不等於目前可投遞的台灣量化雇主。

### 2.1 本土獨立 prop shop（台股／台指期權為主）

| 公司 | 商品 | 策略/頻率 | 技術棧線索 | 規模 |
|---|---|---|---|---|
| 優式資本 UC Capital | 台股、ETF、權證、期貨選擇權、CB；東南亞（泰馬越） | 高頻自營、ETF 套利、情緒策略；月成交約 2,500 億台幣 | C#、多核心效能、自建全流程系統；辦公室在台北 101（貼近證交所機房） | 約 47 人，2021 年自 TripodStar 分拆 |
| 威旭資訊 VICI Holdings | 台股、權證、期貨、選擇權、ETF；海外（泰、港、韓），2026 擬設捷克分公司 | 高頻、造市、套利；每日數十萬筆委託 | 自建 FPGA、C++ 低延遲、Linux；現有 LLM Agent／RAG／LangGraph 與 AI strategy research 職缺 | 約 120–150 人，2015 年成立，資本額 1.05 億 |
| 宏穩資本 Holdwin Capital | 台股、期貨、選擇權、債券、ETF | 主觀+量化混合；高頻交易組 | Python、ML、**LLM Agent（資訊部）**、C++ 低延遲 | 11–50 人，2023 年成立 |
| SQM Technologies（登記名：英屬開曼群島商繹勝科技台灣分公司） | 台股逐筆（由主觀轉量化） | 高頻、動能、套利、市場微結構研究 | 演算法/微結構研究 | 11–50 人，2019 年成立 |
| 雋寬資本（原 TripodStar 鼎星資本） | 台股（優式資本的前身母體） | 量化自營 | 未查證細節 | 2011 年起家，2021 資產 56 億 |
| 圖靈金融集團 | 台股（法人私募量化基金） | 多因子選股、中低頻（40 檔持股約 2.5 個月全汰換） | 量化模型授權投信 | 併購顧問起家，香港挖角建量化部門 |
| 明匯資本 | 選擇權；其他商品未查證 | 高／中頻、套利 | 策略回測與上下架控管 | 未查證（104 有徵才） |
| 德利投資 | 台股等多市場自營 | 量化 | 未查證 | 未查證（Cake 有徵才） |
| Stranity 策略無限／期天資訊 | （非自營，為技術服務商）FPGA 交易系統、AI 策略平台、量化數據服務 | — | FPGA、Golang、深度學習 | 20+/約 10 人 |

來源：優式資本 [fiisual 介紹](https://fiisual.com/blog/post/2025/uc-capital-intro)（2025-06-04）、[財訊獨家](https://www.wealth.com.tw/articles/4e363e01-32d3-4e6a-a685-22587c9d1982)（2024-10-23）、[TechNews](https://finance.technews.tw/2024/11/10/story-of-uccapital/)（2024-11-10）、[TechOrange 徵才專訪](https://techorange.com/2024/03/19/uc-capital/)（2024-03-19，提及 2023 年薪酬中位數 280 萬）、[官網](https://uccapital.com.tw/zh/about)；威旭 [數位時代](https://www.bnext.com.tw/article/82064/quant-trading-vici-holdings)（2025-02-19）、[知新聞](https://www.knews.com.tw/news/51CAD7039451ECF2CA33898934BD2860)（2025-11-22）、[官網徵才](https://www.viciholdings.com/contact/)；SQM [104 公司頁](https://www.104.com.tw/company/1a2x6blpeu)、[LinkedIn](https://www.linkedin.com/company/sqm-technologies)；圖靈金融 [官網轉載數位時代文章](https://www.turingfinancial.com.tw/news/)（2026 查閱）；Stranity [官網](https://www.stranity.com.tw/)。

**關於「擎天交易室」：未查證。** 搜尋僅找到 2025-05 登記、資本額 500 萬的「擎天投資股份有限公司」（台北信義區，登記營業項目為投資有價證券，來源：[商工登記彙整站](https://site.reurl.tw/details/60796787)），無法確認與傳聞中的「擎天交易室」是否同一實體，也查無其量化交易或徵才的公開資訊。建議直接向提及此名稱的人求證。

### 2.2 加密貨幣量化與相關平台

| 公司 | 商品 | 策略/頻率 | 技術棧線索 | 規模 |
|---|---|---|---|---|
| Kronos Research 麒點科技 | 加密貨幣現貨/衍生品，40+ 交易所（CeFi+DeFi） | HFT、做市、套利、動能；日均量 50 億美元、峰值 230 億 | C++（下單/低延遲）、Python、ML/AI alpha 模型、AWS、MongoDB、每日 10TB+ 資料 | 約 96–100 人（台北為主，新加坡/上海），2018 年成立，創辦人出身 Deutsche Bank/Citadel |
| Quantrend 量趨科技 | 加密貨幣永續合約與現貨 | 做市（全球前十大造市商之一）、高頻+中低頻方向性、深度學習 alpha | **Rust**、AWS、K8s | 約 25 人，2020 年成立，共同創辦人出身 Kronos |
| SuDo Research Labs | 加密衍生品（BitMEX 排行前 25）、DeFi | delta-neutral 市場中性 | 未查證細節 | 約 14 人，2017 年成立，台北 101 |
| WOO X | 加密交易所（非 prop，由 Kronos 孵化） | — | — | 台北有辦公室，持續招募 |
| Cyphercore | **未查證**：搜尋未能找到明確的台北量化公司資料，無法確認其存在或業務 | — | — | — |

來源：Kronos [官網 About](https://www.kronosresearch.com/about-us)、[MongoDB 案例](https://www.mongodb.com/solutions/customer-case-studies/kronos)（2025-05-16）、[官方 Medium（團隊架構：Data/Alpha/Trading/Infra/Risk/Apps/HPC 分工）](https://medium.com/kronosresearch/kronos-research如何做到世界級的成績-da079364369b)（2023-08-22）、[eFinancialCareers](https://www.efinancialcareers.com/news/the-meritocratic-chinese-crypto-hft-firm-shaking-up-and-expanding)（2024-10-17）、[Tradermath](https://www.tradermath.org/firms/kronos-research)（2026 查閱，提及 2026-02 投資部門分拆為 Proxima）；Quantrend [數位時代](https://www.bnext.com.tw/article/82065/quant-trading-quantrend-technology)、[官網](https://quantrend.ai/)、[Tradermath](https://www.tradermath.org/firms/quantrend-technology)；SuDo [官網](https://sudoresearch.com/)、[LinkedIn](https://linkedin.com/company/sudoresearch)；WOO [careers 頁](https://woox.io/zh-Hans/careers)。

### 2.3 外商做市商／基金在台據點

| 公司 | 在台狀態 | 商品/角色 |
|---|---|---|
| **Optiver（澳帝華期貨）** | 台北辦公室自 2005 年（信義區松仁路 100 號 8F） | **台灣期交所（TAIFEX）最大做市商**，台指選擇權與系統化策略，trader onshore |
| **Point72（含 Cubist Systematic）** | 台北有職缺：Macro Quant Researcher、Quantitative Finance Researcher | 系統化投資研究 |
| **WorldQuant** | 台北有 Quantitative Researcher 職缺（LinkedIn） | 量化研究（alpha 產出） |

**不是目前已確認的台灣雇主：** IMC Trading 與 Jump Trading 的官網辦公室清單均無台北；Tower Research Capital 亞太由新加坡分公司管理，雖曾於 2026-06-03 拜訪櫃買中心，但不能據此推定其在台徵才。這三家公司只作市場參與者對照，不列入台灣職缺排序。

來源：Optiver [台北辦公室頁](https://www.optiver.com/join-us/locations/taipei)（2026-08 查閱，自述 largest market maker on TAIFEX）、[LinkedIn 地址](https://tw.linkedin.com/company/optiver)；Point72 [careers 台北篩選](https://careers.point72.com?location=taipei+city)（2026-08 查閱）；WorldQuant [LinkedIn 台北職缺](https://tw.linkedin.com/jobs/view/quantitative-researcher-at-worldquant-3567204834)；IMC [辦公室清單](https://www.imc.com/us/contact/offices)；Tower [櫃買中心 Facebook](https://www.facebook.com/TaipeiExchange/posts/1433771148774786)（2026-06-03）；Jump/Tower/Optiver 參與台指期的說法見 [WINSMART 科普文](https://winsmart.tw/en/trading_knowledge/高頻交易)（部落格，非權威來源，僅供參考）。

### 2.4 券商／期貨商自營與計量部門

- **元大證券 計量交易部（歷史快照，待確認）**：2026-08-12 的 104 搜尋結果曾列「資深量化研究員暨交易員」，年薪 200–400 萬（3 年以上經驗），職責含預測模型、data-driven trading signal、高頻策略設計與維護、模擬與實盤測試。本輪 [104 搜尋頁](https://www.104.com.tw/jobs/search?keyword=高頻交易) 未渲染職缺卡，無法確認仍收件。
- **凱基證券自營部（業務確認、職缺待確認）**：官網可確認其現貨、期貨整合的跨市場交易平台與多元策略；Groundlane 搜尋恢復後也完整讀到 [高頻交易軟體工程師](https://tw.linkedin.com/jobs/view/%E9%AB%98%E9%A0%BB%E4%BA%A4%E6%98%93%E8%BB%9F%E9%AB%94%E5%B7%A5%E7%A8%8B%E5%B8%AB-at-%E5%87%B1%E5%9F%BA%E8%AD%89%E5%88%B8-kgi-securities-4324824400) JD，內容含 C／C++ 交易所連線、與 trader 研究市場／策略及維運交易系統，但頁面標示 8 個月前發布，不能確認仍收件。業務來源：[凱基官網自營業務](https://www.kgi.com.tw/zh-tw/professional-services/proprietarytrading)。
- **富邦證券（歷史快照，待確認）**：2026-08-19 的 104 搜尋結果曾列「高頻交易即時監控與風險控管」，偏 HFT／電子交易監控與資料分析；本輪未取得個別 JD 或 Apply 入口。
- **永豐金證券（業務背景、職缺待確認）**：經營散戶程式交易生態（API 下單、量化體驗館）；目前只有 [圖靈金融轉載數位時代](https://www.turingfinancial.com.tw/news/) 的業務背景，沒有可核對的官方職缺永久連結。
- **凱基金控高頻交易主機維運（歷史快照，待確認）**：過去 104 曾列 Linux／OCP infra 職，本輪未取得目前職缺正文。
- **中信證券（目前）**：[自營計量交易員](https://www.104.com.tw/job/8yye3)做權證造市／避險、行情資料與交易系統優化；[ETF 造市／策略交易](https://www.104.com.tw/job/8fh2x)則要求 ETF 實務。前者至少 1 年交易或程式經驗，對 Python／SQL 工程背景較友善。
- **元大期貨（目前）**：[自營部交易員](https://www.104.com.tw/job/87vf0)涵蓋期貨／選擇權策略研究、模型、風控與執行；頁面欄位寫經歷不拘，但 JD 內文明列至少 1 年市場交易經驗，本文採較嚴格門檻。
- **玉山證券（目前）**：同時有 [多元策略交易員](https://www.104.com.tw/job/7u4gk)與 [ETF 策略交易員](https://www.104.com.tw/job/8v66u)；前者含量化、價差／套利、回測與下單整合，後者偏 ETF 造市／避險，分別要求約 3 年與 2 年相關經驗。
- **統一證券（目前）**：[XQXS 量化交易開發工程師](https://www.104.com.tw/job/83q31)完整 JD 已取得，要求 2 年以上 XQ／XS 專用經驗；不再列為歷史快照，但對一般 Python quant developer 仍有專用工具硬門檻。

### 2.5 資產管理、私人投資平台與金融科技

| 公司／類型 | 本輪可驗證的台灣職缺 | 求職判斷 |
|---|---|---|
| **Polymer Capital**／亞洲 market-neutral multi-manager | Risk & Quant Analytics 團隊的 AI Engineer、Data Engineer、Full Stack Developer | 本輪最值得新增的私人投資平台；AI／資料／平台工程都直接服務投資、交易或風控，但公司與台灣聘僱實體描述目前主要來自雇主 JD |
| **Jade Capitech**／雇主自述亞洲量化 hedge fund | Quant Researcher | AI-native 研究流程與 Python 回測很貼題；3+ 年及真實投資研究是硬門檻，香港基金與台灣簽約實體仍待面試確認 |
| **AllianceBernstein**／資產管理 | Quant Portfolio Manager | 直接做台股系統化投資；需 3–5 年台股量化與投信投顧登錄資格，不是一般軟體工程轉職入口 |
| **BlackRock、Invesco、JPMorgan Asset Management**／ETF 與指數投資 | ETF 投組、資本市場、前台營運與平台職 | 有 Python、自動化、交易分析或模型工作，但核心仍是 ETF 投組、產品或營運經驗與本地證照 |
| **凱基金控**／金融控股 | 金融 GenAI 工程、新興科技研究與 PoC | 可用 Agent／RAG 經驗進入大型金融組織；不能據此推定是券商自營或 alpha 研究職 |
| **Neo One Capital**／半導體投資 | Senior Investment Manager | 屬產業投資、盡調與投後管理路線；6+ 年投資經驗門檻高，非量化備援 |
| **Anti Capital**／proprietary trading | HFT Trader／Market Maker | 可在台北或遠端；直接做 crypto HFT／做市，但要求可驗證 live P&L、C++／Rust 與低延遲執行，不是初階入口 |
| **HTC、Ally Logistic Property、XinChen Investment**／策略投資與私人資產 | Strategic Investment Analyst、Investment Manager、CIO | 從 AI 輔助投資研究、私募財模到資產配置皆有職缺；年資跨度極大，不能視為同一候選池 |
| **BTSE、Binance、CoinMarketCap**／加密金融科技 | Agent、LLM、pricing、data 與 trading developer | 技術職密度高，但 crypto domain、production agent、模型推論或資深 Java 會成為主要篩選條件 |

這一類雇主的公司身分不能只靠職缺文案推定。Polymer、Jade、Neo One 與 hermeneutic 等非典型公司，投遞前應確認**合約雇主、工作地、基金／自營資金性質、監管實體與獎金口徑**；本文只把已完整取得的雇主刊登 JD 當作「目前職缺」證據。

---

## 3. 目前可投職缺矩陣（2026-08-22 快照）

「目前」只用研究日仍有 Apply 入口、且已讀到完整 JD 的職缺；搜尋列表露出但正文取不到者不算。匹配度只表示與現有 **LLM Agent／Python／資料 pipeline／回測** 作品集的重疊，不代表公司優劣或錄取機率。

### 3.1 Agent／ML／研究工具鏈：優先檢查

| 優先度 | 公司／職缺 | 地點與狀態 | 作品集可對接處 | 主要缺口／門檻 |
|---|---|---|---|---|
| **首輪** | [宏穩 AI Engineer（金融交易）](https://www.104.com.tw/job/8zm9y) | 台北；目前；年薪 150–400 萬 | RAG、LangGraph／LlamaIndex／AutoGen、回測效能、模型微調、API／C++ 整合 | 確認 Agent 是正式產品或 PoC，以及薪資區間是否含績效 |
| **首輪** | [VICI LLM Algorithm Applications Engineer](https://vici.teamdoor.io/s/CydbiLlU) | 台北；目前 | AI Agent、RAG、tool use、task planning、LangGraph、回測、MLOps、LoRA／量化／蒸餾 | 2+ 年 LLM 經驗；要能談 production、延遲／成本與微調，不只 API 串接 |
| **首輪** | [Binance AI Agent Engineer](https://tw.linkedin.com/jobs/view/ai-agent-engineer-at-binance-4455627369) | 台北；目前 | Agentic RAG、multi-hop retrieval、multi-agent、memory／context、MCP、benchmark／eval、prompt-injection defense | 1+ 年 production LLM／RAG／Agent；要能談 agent harness、可靠性與安全，不只框架 demo |
| **首輪** | [Polymer Capital AI Engineer — Risk & Quant Analytics](https://tw.linkedin.com/jobs/view/ai-engineer-analyst-risk-quant-analytics-at-polymer-capital-4433094442) | 台北；目前 | LLM 產品端到端開發、Python／C#／TypeScript、CI/CD，直接服務投資管理環境 | JD 未明列 Agent／回測；要確認產品使用者、金融資料邊界與實際模型工作占比 |
| **首輪** | [BJAK Applied AI Engineer — AI Finance Agent](https://www.linkedin.com/jobs/view/4448916768) | 台北；目前；hybrid | Python backend、LLM／Agent／RAG、workflow automation、eval／monitoring／fallback，直接做金融服務產品 | 場景偏保險、客服、CRM、理賠、續保與營運，不是量化交易；需每週至少 3 天進辦公室 |
| **首輪** | [台灣人壽／中信金控 客服 AI 應用規劃人員](https://www.104.com.tw/job/8wg99) | 台北南港；目前；3+ 年 | 理賠／核保／契變 multi-agent workflow、RAG、規則引擎／RPA、human-in-the-loop；Python、REST、LangChain／LlamaIndex／AutoGen | 高度命中 Agent 與金融流程，但偏保險客服／營運，不是交易；需準備領域流程與人工覆核設計 |
| **首輪** | [國泰人壽／國泰金控 生成式 AI 工程師](https://www.104.com.tw/job/8gh9r) | 台北大安；目前 | GenAI／RAG／Agent、低延遲 inference、prompt framework／API gateway、multi-agent、部署監控；MCP／ADK／A2A 加分 | 技術重疊極高；需確認職等／年資、模型部署深度及保險內部使用場景 |
| **條件式首輪** | [Binance Pioneer Talent Program — Research Data Scientist](https://tw.linkedin.com/jobs/view/pioneer-talent-program-research-data-scientist-at-binance-4403919087) | 台北；目前；0–5 年 | 金融場景 LLM、multi-agent coordination、RLVR、test-time scaling、agent eval 與 prompt-injection robustness | 碩／博為主、核心 ML 與數學門檻高；頂會論文、訓練 pipeline 經驗強力加分 |
| **條件式首輪** | [Jade Capitech Quant Researcher](https://tw.linkedin.com/jobs/view/quant-researcher%EF%BD%9Cstrategy-research-development-at-jade-capitech-4449658600) | 前期遠端、後轉台北；目前；年薪 120 萬起 | AI-native research、Python 策略原型、回測偏誤、研究流程資產化 | 3+ 年量化／投資研究／資料科學等經驗；重真實投資判斷與可落地策略 |
| **LLM 第二梯** | [Binance LLM Data Scientist／Algorithm Engineer](https://tw.linkedin.com/jobs/view/llm-data-scientist-algorithm-engineer-fully-remote-at-binance-4304862406) | 全遠端；LinkedIn 標台北；目前 | RAG、LangGraph／CrewAI／AutoGen、vLLM／SGLang、multi-agent 與 eval | 碩士、2+ 年 DL／NLP、1+ 年 LLM；需核心模型與 GPU inference 證據 |
| **工程第二梯** | [Point72／Cubist Quantitative Software Developer](https://careers.point72.com/CSJobDetail?jobName=quantitative-software-developer&jobCode=CSS-0015051&location=Taipei%20City&locale=English&retURL=/CSCareerSearch) | 台北；目前 | 研究 infra、資料 pipeline、回測框架、CI/CD、研究員協作 | 3+ 年軟體工程；強 C++／Python、分散式運算與大型 codebase |
| **工程第二梯** | [Polymer Capital Data Engineer — Risk & Quant Analytics](https://tw.linkedin.com/jobs/view/data-engineer-analyst-risk-quant-analytics-at-polymer-capital-4433089492) | 台北；目前 | 投資／交易資料 pipeline、品質告警、權限、audit、Airflow／Spark／Kafka | 3+ 年；Java／C# 等靜態語言、Python、PostgreSQL；LLM 不是核心 |
| **工程第二梯** | [Polymer Capital Full Stack Developer — Risk & Quant Analytics](https://tw.linkedin.com/jobs/view/full-stack-developer-analyst-risk-quant-analytics-at-polymer-capital-4433590195) | 台北；目前 | 風控分析、監控、量化研究／交易應用、API、React／FastAPI／.NET、CI/CD | 3+ 年；偏內部平台與風控產品，不直接負責 alpha |
| **實習入口** | [Polymer Capital Intern — Risk & Quant Analytics](https://www.linkedin.com/jobs/view/4413526577) | 台北；目前；實習 | cloud、AI、React／Angular、C#／Python／TypeScript、API 與 hedge fund risk analytics；有 mentor 的 entry-level 專案 | 限適合實習身分者；工作面向廣，需確認實習期間、工時、薪資與轉正可能性 |
| **工程備援** | [Binance Full Stack Engineer (AI)](https://www.linkedin.com/jobs/view/4401415386) | 台北；目前；1–5 年 | Java／Golang、Node.js／React、production end-to-end ownership，以 AI coding tools 提升研發流程 | AI 指 Cursor／Copilot／Claude Code 輔助開發，不是建 LLM Agent；後端或前端全端基本功是核心 |
| **GenAI 第二梯** | [凱基金控數位技術研發工程師](https://tw.linkedin.com/jobs/view/%E5%87%B1%E5%9F%BA%E9%87%91%E6%8E%A7-%E6%95%B8%E4%BD%8D%E6%8A%80%E8%A1%93%E7%A0%94%E7%99%BC%E5%B7%A5%E7%A8%8B%E5%B8%AB-at-%E5%87%B1%E5%9F%BA%E9%87%91%E6%8E%A7-kgi-financial-4451247034) | 台北；目前 | 金融 GenAI、Python／FastAPI 或 Java、LLM／RAG／Agent、K8s、observability | 5+ 年開發、3 年 AI／GenAI；屬金控技術研發，不等於量化交易職 |
| **ML 第二梯** | [宏穩 Machine Learning Engineer（Quantitative Research）](https://www.104.com.tw/job/924qj) | 台北；目前；年薪 150–400 萬 | 時序、特徵工程、LightGBM／XGBoost／Transformer、alpha 回測與 MLOps | 要把 Agent 作品轉譯為嚴謹 ML 實驗與防洩漏評估 |
| **ML 第二梯** | [WorldQuant Data Scientist](https://www.worldquant.com/career-listing/?id=4069485006) | 台北；目前 | 金融資料 ML／DL、特徵與指標、資料處理 | CS／EE 等碩士以上，C++ 與 Python、英文；不是 LLM 專職 |
| **量化入口** | [Timeline Labs Quantitative Researcher](https://tw.linkedin.com/jobs/view/quantitative-researcher-at-timeline-labs-4445643021) | 台北；目前；初階 | ML predictive signals、time-series、Python／C++；明說不要求金融背景 | 統計／應數／CS／ML 碩士，需有實際 predictive modeling 經驗 |
| **工具鏈備援** | [UnicornFintech Quantitative Trading Strategy Engineer](https://tw.linkedin.com/jobs/view/quantitative-trading-strategy-engineer-at-unicornfintech-4436530753) | 台北；目前 | Python、自動化監控、交易風控、實盤驗證、結構化報告 | 3+ 年交易系統／HFT／FX／crypto／fintech；MQL4／MQL5 優先，較不像研究 Agent |

### 3.2 傳統量化、交易與進階職缺

| 公司／職缺 | 地點與狀態 | 適合誰 | 關鍵門檻 |
|---|---|---|---|
| [VICI Quantitative Researcher](https://vici.teamdoor.io/s/AorzK6D0) | 台北；目前 | 想轉向 signal／策略研究者 | 量化研究與策略驗證；LLM 只能包裝成研究加速器 |
| [VICI AI Data Scientist Intern](https://vici.teamdoor.io/s/xXPvemYg) | 台北；目前 | 符合學籍、想用 Agent 做策略產生與評估者 | 限大四／碩二；先確認實習轉正安排 |
| [Kronos Quantitative Research Graduate Program 2026](https://job-boards.greenhouse.io/kronosresearch/jobs/4322548003) | Taiwan；目前 | 量化相關經驗少於 3 年者 | 量化學科、Python、快速學 C++；海外候選人需在台灣 HQ 12 個月 |
| [WorldQuant Quantitative Researcher](https://www.worldquant.com/career-listing/?id=4069484006) | 台北；目前 | 非金融但數理／研究背景強者 | C++、Python、研究成績與英文；金融經驗非必要 |
| [WorldQuant Quantitative Researcher, Quant Macro](https://www.worldquant.com/career-listing/?id=4372598006) | 台北；目前 | 有期貨、FX、利率、商品或股指訊號研究者 | Python／R／C++；宏觀資產經驗是重要加分 |
| [Point72／Cubist Macro Quant Researcher](https://careers.point72.com/CSJobDetail?jobName=macro-quant-researcher&jobCode=CSS-0013045&location=Taipei%20City&locale=English&retURL=/CSCareerSearch) | 台北；目前 | 已有可驗證 alpha 與次級市場策略者 | 2+ 年量化研究／系統化交易；Python 或 C++、SQL／NoSQL |
| [Point72／Cubist Quantitative Finance Researcher](https://careers.point72.com/CSJobDetail?jobName=quantitative-finance-researcher&jobCode=CSS-0003552&location=Taipei%20City&locale=English&retURL=/CSCareerSearch) | 台北；目前 | 學術／模型型候選人 | 量化碩博佳；大型資料獨立研究與多語言程式能力 |
| [Binance Quantitative Researcher — Option](https://tw.linkedin.com/jobs/view/quantitative-researcher-option-at-binance-4270086324) | 台北；目前 | 已做 options pricing／volatility research 者 | 4+ 年；Black-Scholes、Monte Carlo、Heston／SABR、英文 |
| [Binance Senior Algorithmic Trader／Liquidity Researcher](https://tw.linkedin.com/jobs/view/senior-algorithmic-trader-liquidity-researcher-at-binance-4456091325) | 台北；目前 | 已有 execution／order-book／market microstructure 實績者 | 5+ 年；Python、SQL，C++／Rust 加分 |
| [Anti Capital HFT Trader／Market Maker](https://sg.linkedin.com/jobs/view/hft-trader-market-maker-new-york-taipei-remote-at-anti-capital-4454766986) | 台北／remote；目前 | 已有 crypto short-horizon／HFT 策略與 live P&L 者 | CEX／DEX、order book／on-chain signal、C++ 或 Rust；面試含長時間 coding test，不是只有回測作品的入口 |
| [中信證券 自營計量交易員](https://www.104.com.tw/job/8yye3) | 台北南港；目前 | 想從 Python／SQL、行情資料與系統切入權證造市者 | 至少 1 年交易或程式經驗；需補造市、避險與交易績效證據 |
| [元大期貨 自營部交易員](https://www.104.com.tw/job/87vf0) | 台北；目前；含日／晚班 | 已有期貨／選擇權研究、模型與執行經驗者 | 內文明列至少 1 年市場交易；Python／R／VBA／C++ 加分 |
| [玉山證券 自營部多元策略交易員](https://www.104.com.tw/job/7u4gk) | 台北；目前 | 量化、價差／套利、回測與下單整合者 | 3 年策略交易及高業／期貨證照，門檻明確 |
| [玉山證券 自營部 ETF 策略交易員](https://www.104.com.tw/job/8v66u) | 台北；目前 | 已有 ETF 造市／避險或系統整合者 | 2+ 年 ETF 實務；程式能力僅為加分 |
| [中信證券 ETF 造市／策略交易](https://www.104.com.tw/job/8fh2x) | 台北南港；目前 | ETF 造市、策略與避險研究者 | 2+ 年、英文流利；SQL 加分但不能替代 ETF 經驗 |
| [統一證券 XQXS 量化交易開發工程師](https://www.104.com.tw/job/83q31) | 台北；目前 | 已使用 XQ／XS 建策略與交易系統者 | 2+ 年 XQ／XS 專用經驗，通用 Python／C++ 背景不一定能直接替代 |
| [AllianceBernstein Quant Portfolio Manager](https://tw.linkedin.com/jobs/view/quant-portfolio-manager-at-alliancebernstein-4451540761) | 台北；目前 | 已做台股系統化投資與 portfolio management 者 | 3–5 年台股量化、Python／MATLAB／SQL，且需投信投顧登錄資格 |
| [Optiver Options Trader](https://www.optiver.com/join-us/jobs/institutional-sales-and-trading/taipei/options-trader/) | 台北；目前 | 已有台灣指數／股票選擇權交易績效者 | 波動率與市場微結構；不是工程或 LLM 職 |
| [Optiver Quantitative Trading Internship 2027](https://www.optiver.com/join-us/jobs/institutional-sales-and-trading/taipei/quantitative-trading-internship-taiwan-2026-2027/) | 台北／部分 Sydney；目前 | 仍具學生資格者 | 大學倒數一或二年、2026 或之後畢業；Python 加分 |

### 3.3 證券、資產管理與私人投資相鄰職缺

以下均有完整 JD 與 Apply，但與 LLM Agent／量化研究的距離、年資與證照門檻差異很大；適合依職涯方向挑選，不建議全部海投。

| 路線 | 公司／職缺 | 地點與狀態 | 適配與硬門檻 |
|---|---|---|---|
| Agent × 交易工具 | [CoinMarketCap AI Agentic Trading Expert](https://tw.linkedin.com/jobs/view/ai-agentic-trading-expert-at-coinmarketcap-4437835755) | 台北；目前 | MCP server、CLI、A2A、agent eval 與交易技能平台高度吻合；需 production tool use／MCP／LangGraph 與 crypto-native 實績 |
| 金融創新／研究 | [凱基金控新興科技發展人員](https://tw.linkedin.com/jobs/view/%E5%87%B1%E5%9F%BA%E9%87%91%E6%8E%A7-%E6%96%B0%E8%88%88%E7%A7%91%E6%8A%80%E7%99%BC%E5%B1%95%E4%BA%BA%E5%93%A1-at-%E5%87%B1%E5%9F%BA%E9%87%91%E6%8E%A7-kgi-financial-4438058286) | 台北；目前 | FinTech、數位資產、RWA、Agentic AI 研究與 PoC；3+ 年，偏研究／簡報／跨單位專案而非工程 |
| Pricing／交易工程 | [BTSE (Sr.) Quant Developer, Pricing](https://tw.linkedin.com/jobs/view/sr-quant-developer-pricing-at-btse-4457322796) | 台北；目前 | mark price、VWAP／TWAP、時序、低延遲行情與回測；5+ 年 Java 是硬門檻 |
| 資料分析平台 | [BTSE (Sr.) Data Scientist](https://tw.linkedin.com/jobs/view/sr-data-scientist-at-btse-4416664466) | 台北；目前 | Python／SQL／PySpark／Databricks、資料品質與 metric layer；偏 analytics，不是策略研究 |
| 機構市場／流動性分析 | [Gate Institutional Market Operations & Analytics Specialist](https://www.linkedin.com/jobs/view/4453023976) | Taiwan；remote-first；目前 | SQL／BI、maker-taker fees、rebates、order-book liquidity；需 3–6 年 market maker／institutional／trading ops 或 exchange BI |
| 交易資料分析 | [Binance Senior Data Analyst, Trading](https://www.linkedin.com/jobs/view/4442620009) | 台北；目前 | PB-scale data、ML／實驗、SQL／NoSQL、Python／C++／Java 與 BI；3+ 年且 trading／derivatives 經驗是硬條件 |
| FX／Treasury | [EMQ Foreign Exchange & Treasury Trader](https://www.linkedin.com/jobs/view/4450054869) | 新北；目前頁面可投 | spot／forward／swap、電子交易平台、LP／automated routing、曝險與流動性；3+ 年 FX／treasury，偏企業 treasury 而非 prop alpha |
| ETF 投組 | [BlackRock Associate, Portfolio Management — Index Investment](https://tw.linkedin.com/jobs/view/associate-portfolio-management-index-investment-at-blackrock-4420988781) | 台北；目前 | ETF 建構、再平衡、避險與 Python automation；3–5 年投組、台灣 ETF 管理資格與本地證照是硬門檻 |
| ETF 資本市場 | [Invesco AVP, ETF Capital Markets — Taiwan](https://tw.linkedin.com/jobs/view/avp-etf-capital-markets-%E2%80%93-taiwan-taiwan-based-at-invesco-4414642563) | 台北；目前 | 交易／流動性分析、dashboard、Python／VBA／SQL 加分；5+ 年資本市場、交易或投資經驗 |
| ETF 前台營運 | [Invesco Front Office Operations — Solutions & Index Investing](https://tw.linkedin.com/jobs/view/front-office-operations-senior-associate-solutions-index-investing-apac-at-invesco-4426810482) | 台北；目前 | 再平衡、曝險、tracking error、資料品質與自動化；5 年亞洲 ETF 支援及本地證照 |
| ETF 平台 | [JPMorgan International ETF Platform VP](https://tw.linkedin.com/jobs/view/asset-management-international-etf-platform-vice-president-at-jpmorganchase-4431720634) | 台北；目前 | ETF 上市、平台、治理與技術增強；5+ 年 ETF／專案／front-office support，偏產品平台 |
| 電子交易執行 | [HSBC Associate, Equity Execution Taiwan](https://tw.linkedin.com/jobs/view/associate-equity-execution-taiwan-at-hsbc-4445201949) | 台北；目前 | 機構委託、演算法路由、best execution 與交易成本；需股票交易知識及證券證照 |
| 初階交易 | [State Street FX Junior Trader](https://tw.linkedin.com/jobs/view/fx-junior-trader-off-at-state-street-4413099748) | 台北；目前；0–2 年 | 報價、book 與交易報告；適合交易入口，但程式與量化不是 JD 核心 |
| 產業投資 | [Neo One Capital Senior Investment Manager](https://tw.linkedin.com/jobs/view/senior-investment-manager-at-neo-one-capital-4447907056) | 台北南港；目前 | 半導體基金盡調、財模與投後管理；6+ 年投資經驗，與 Agent／量化主軸距離較遠 |
| 策略投資 × AI | [HTC Strategic Investment Analyst](https://www.linkedin.com/jobs/view/4416337862) | 新北；目前 | private／public assets、估值、DD、deal 與投後；5+ 年，明列日常使用 LLM／AI 做研究、modeling 與 workflow automation 為高度加分 |
| 私募／不動產投資 | [Ally Logistic Property Investment Manager](https://www.linkedin.com/jobs/view/4357665025) | 台北；目前 | DCF／sensitivity／waterfall、DD、IC memo、IRR 與跨境交易；JD 接受頂尖應屆生，相關實習加分 |
| 資產配置／CIO | [XinChen Investment CIO](https://www.linkedin.com/jobs/view/cio-at-xinchen-investment-inc-4287891481?_l=en) | 台北；目前 | 全球股票、資產配置、portfolio／risk、fundamental＋quantitative、PE／HF／VC；需 10–20+ 年，只適合極資深候選人 |
| ETF 基金管理 | [永豐投信 ETF 基金經理人](https://www.104.com.tw/job/89wt4) | 台北；目前 | 投組最佳化、新產品研究／回測／送審與 ETF 行銷；需 2 年投資研究、ETF 經驗，分析師／基金經理資格加分 |
| ETF 儲備經理 | [中國信託投信 股票 ETF 儲備經理人](https://www.104.com.tw/job/7nr8v) | 台北南港；目前 | ETF 投組、績效、新產品與行銷；須具基金經理人資格及至少 1 年 ETF 管理經驗 |
| 低延遲 infra | [hermeneutic Investments Senior C++ Engineer](https://tw.linkedin.com/jobs/view/senior-c%2B%2B-engineer-asian-timezones-at-hermeneutic-investments-4432213499) | LinkedIn 標台北；目前頁面可投 | C++17+、lock-free、market data／order routing；需 7+ 年，且公司法域、台灣辦公室與合約實體待核實 |

### 3.4 目前只能列為待確認

- **元大證券資深量化、富邦 HFT 監控、凱基證券 HFT 工程**：仍只有歷史頁或快照，不能標成目前；但元大期貨、中信證券、玉山證券與統一證券已有其他完整可投 JD，已列入上表。
- **統一證券 API 交易開發、國泰另一 Agent 職缺 I00025870、元大銀行 AI 應用規劃、中信／台新投信其他 ETF 經理人**：搜尋結果可見，但個別頁正文不完整、登出或逾時，維持待確認。
- **Stranity**：官方仍列 Senior Golang Dev、FPGA Engineer、AI Researcher，但沒有完整個別 JD；AI Researcher 先索取職責再決定。
- **UC Capital、Quantrend、SuDo、SQM、明匯、德利、Quant DeVops、遠易通**：本輪沒有足夠的一手職缺頁可證明仍在收件，不納入本週投遞排序。
- **WOO X**：官方目前只見兩個 affiliate／KOL／broker BD 缺，不是量化或工程職。
- **Vaucluse Capital Junior Equity Research Analyst**：JD 自述台灣 single family office、台北 on-site，投資全球股票、債券、公募、PE 與 hedge funds；但頁面缺刊登時間與可確認的公司欄位，狀態未知，不計入目前職缺。

**觀察**：LLM Agent × 金融不再只有宏穩一個公開選項。VICI 把 Agent、RAG、回測與 MLOps 放在同一職缺；Binance AI Agent 更接近 production agent harness；Polymer 則讓 AI／資料／平台工程直接進入 Risk & Quant Analytics。傳統資產管理職缺數量不少，但 AB、BlackRock、Invesco 與 JPM 的核心篩選仍是台股投組、ETF、交易、證照或多年金融經驗，不能只靠 LLM 作品集替代。

---

## 4. 面試流程、考題風格與薪資情報

### 4.1 面試風格（依公司類型）

**宏穩資本**（來源：[面試趣](https://interview.tw/c/s5YQt)，2025-10~2026-06 心得，多數僅摘要可見）
- 流程：HR 初談（常視訊）→ 主管技術面；軟體職有 C++ 線上測驗。錄取率顯示 0%（樣本小），難度普通～高，無聲卡/未錄取比例高——投遞時心態上把它當窄門。
- 考題實例：模型訓練/fine-tuning 經驗、SVM kernel 細節、回測 vs 實盤落差歸因、策略連續虧損的處置、大盤與策略連動性監控。

**Kronos Research**（來源：[Tim Hsiung 面試心得](https://bearomorphism.pages.dev/posts/blog/interview-kronos)，2022-09-20；[1111 轉貼謝宗晅心得](https://www.1111.com.tw/1000w/fanshome/discussTopic.asp?cat=FANS&id=347011)）
- 流程：OA（4 題 160 分鐘，含 C++ 物件導向題組）→ 一面兩階段各一位面試官共 2 小時（live coding：用 C++/Python 模擬市場與策略；數學：均勻抽樣 k 個元素/洗牌算法、隨機漫步 gambler's ruin 機率題）→ 後續輪。
- 特徵：重機率/隨機過程手感、C++ 細節（會追問語言標準版本）、金融術語（套利、做市）。心得作者提醒：高薪與策略績效強掛鉤，市場差的年份 headcount 緊縮。

**Optiver 台北（澳帝華期貨）**（來源：[面試趣 Quantitative Trader 31 篇](https://interview.tw/c/RFm1/positions/Quantitative%20Trader)，2021–2024；[Dcard 轉 1111 的美國 quant 面試分享](https://www.1111.com.tw/1000w/fanshome/discussTopic.asp?cat=FANS&id=342623)）
- 流程：書審 → 2 小時 OA（**心算、賭博/期望值、記憶測驗**）→ 多輪全英文面試（行為+機率+賽局，會被問「跟其他同學比你強弱在哪」「why trading」）。難度標注「超高」，錄取率約 50%（進面試後樣本）。面試者背景以台大（38%）、政大、清大為主。
- 國際 prop 通用準備：mental math（如 tradermath 類網站）、機率謎題（綠皮書《A Practical Guide to Quantitative Finance Interviews》為業界標配）、賽局與 market making 模擬。

**威旭資訊**：以工程職為主，PTT 徵才文顯示考核偏 C++/Linux/FPGA 硬實力；未查得結構化面試心得。來源：[PTT Tech_Job 2020-05-28](https://www.ptt.cc/bbs/Tech_Job/M.1590656510.A.B31.html)。

### 4.2 薪資情報（單位：新台幣；不同口徑不可直接比較）

先看「性質」欄再看數字：公開職缺通常是預算區間，公司平均年薪可能含績效，匿名平台可能是個人總包，歷史徵才也不代表目前行情。以下只能用來建立談判問題與大致量級。

| 公司/職位 | 數字 | 來源與日期 | 性質 |
|---|---|---|---|
| 宏穩資本 AI Engineer | 年薪 150–400 萬 | 104 職缺（2026-08） | 公開職缺開價 |
| 宏穩資本 C++（高頻組） | 年薪 150–400 萬 | 104（2026-08） | 公開職缺開價 |
| 宏穩資本（公司自述） | 工程師平均年薪 500 萬+、交易員 1,000 萬+ | 公司 LinkedIn（2026-07） | **行銷宣傳，未經第三方驗證** |
| Kronos 量化研究員 | 年薪 150–500 萬+ | PTT 徵才文（2021-10） | 公開徵才 |
| Kronos Senior SRE | 年薪 250–600 萬+ | FB DevOps Taiwan 徵才 | 公開徵才 |
| Kronos 實習（QR Summer Analyst） | 兩個月共 30 萬 | Threads 轉貼（2026） | 公開徵才 |
| Optiver 台北 | 年 300 萬+（底薪+保證獎金，未含績效） | FinLab 職涯文（2026-06-10） | 匿名回報彙整 |
| Point72 / WorldQuant 台北 | 年 200 萬+；WorldQuant 台北 QR 年均約 210 萬（Glassdoor 小樣本） | FinLab（2026-06-10） | 匿名回報彙整 |
| WorldQuant 全球 QR（對照） | 約 USD 16–26 萬 | FinLab（2026-06-10） | 台北約為全球薪資帶 1/3 |
| UC Capital | 年 120–200 萬（FinLab 彙整）；2023 全司薪酬中位數 280 萬（公司對外專訪）；暑期實習月薪曾達 16 萬 | FinLab（2026-06-10）、TechOrange（2024-03-19） | 混合來源，區間矛盾反映「底薪 vs 含獎金」差異 |
| 元大計量交易部 資深 QR/Trader | 年 200–400 萬 | 104（2026-08） | 公開職缺 |
| 威旭資訊（早年參考） | 2020–2021 徵才月薪 45k–100k、保 14 個月；PTT 網友批「比同業低」；2025 報導稱以高薪與竹科搶才 | PTT（2020-05-28、2021-03-09）、數位時代（2025-02-19） | 早年數字，現況未查證 |
| 台灣新鮮人保證獎金 | 約年 30–50 萬（保證部分，績效另計） | FinLab（2026-06-10） | 彙整 |

薪資結構通則（來源：[Dcard 台美 Quant 薪資分享](https://www.dcard.tw/f/job/p/258131292)，僅摘要可見）：Base + Trading Bonus（PnL cut 或 discretionary）+ Guaranteed bonus + Sign-on。**績效分潤是主戰場，底薪僅是下限**。

---

## 5. 產業常識速成（面試前必懂）

### 5.1 台灣市場結構

- **台指期/選擇權（TAIFEX）**是台灣量化的主戰場：流動性集中在大台（TX）、小台（MTX）與台指選擇權（TXO）。高頻業者多在此運作，外資（Optiver 等）與本土 prop 同場競技。個股因流動性受限，高頻多做權值股與 ETF。來源：[WINSMART 科普](https://winsmart.tw/en/trading_knowledge/高頻交易)（部落格）。
- **2020 年 3 月台股改逐筆撮合**（原為 5 秒集合競價），是台灣量化/高頻加速發展的分水嶺；永豐等券商據此佈局程式交易生態。來源：[數位時代（圖靈金融轉載）](https://www.turingfinancial.com.tw/news/)。
- **造市者制度**：期交所提供手續費減免等誘因，交換造市者（限期貨自營商資格，經期交所審核）承擔持續雙邊報價義務，提升選擇權等商品流動性。Optiver 台北自述為 TAIFEX 最大做市商。來源：[金管會/期交所制度簡介 PDF](https://www.fsc.gov.tw/fckdowndoc?file=%2F臺灣期貨交易所「期貨商品造市者制度」簡介.pdf&flag=doc)、[證交所 FAQ](https://data.twse.com.tw/front/detail/06a2a3f9952f424a87474e3b84904484)、[期交所造市者名單](https://www.taifex.com.tw/cht/4/marketProduct)。
- **地利**：證交所撮合主機所在的台北 101 及周邊（信義區）聚集了優式（101 內）、宏穩（松仁路）、Optiver（松仁路）、SuDo（101）等公司——co-location 與線路延遲是實質競爭因素。來源：TechNews（2024-11-10）。

### 5.2 高頻/量化分工（以 Kronos 公開架構為例）

Market Data Parser（Data team，每日 10TB+ 行情錄製）→ Alpha Modeling（統計/ML 預測模型）→ Position Management（交易團隊選用 alpha，跑做市/套利/價差/動能策略）→ Order Execution（Infra team，C++ 超低延遲下單）→ Risk Management（自動化風控與監控）。來源：[Kronos Medium](https://medium.com/kronosresearch/kronos-research如何做到世界級的成績-da079364369b)（2023-08-22）。目標 JD 的角色（LLM Agent + 回測優化）大致落在 Data/Research 與工具鏈之間——幫研究員與交易員提升迭代速度。

### 5.3 AI 在量化的實際應用場景（2025–2026）

1. **ML alpha**：深度學習/梯度提升做短期價格預測，是 Kronos、Quantrend 的核心（來源：MongoDB 案例、Quantrend 官網）。
2. **LLM 用於研究生產力**：資料清洗 pipeline 自動化、另類資料（新聞/財報/輿情）結構化、策略研究報告與回測歸因的 agent 化——宏穩官網「開發各類應用之 AI Agent 整合數據、工作流程、量化研究」即此類。
3. **回測效能工程**：向量化/平行化回測引擎、Python 研究碼與 C++ 生產碼的橋接（pybind11 類）——對應你 JD 的「優化回測效能」「整合至 C++ 環境」。
4. **FPGA × AI**：威旭公開表示 FPGA 與 AI 融合是下一階段勝負手（來源：數位時代 2025-02-19）。
5. **人才市場效應**：量化公司與 AI 公司互搶同一批數學/ML 人才（來源：世界新聞網 2026）。

### 5.4 入行門檻現實（FinLab 2026-06 彙整）

台灣量化職缺極少且集中：主流背景為台大財金/電資、數統或海外金工碩士；Python 必備、C++ 強力加分；實習轉正是最常見路徑；CFA/FRM 非必要。台北薪資即使是本地天花板，換算美元僅約全球母市場的 1/3。來源：[FinLab 量化職涯全解析](https://finlab.finance/blog/quant-trading-career-salary)（2026-06-10）。

---

## 6. 求職行動清單

### 6.1 投遞前：先完成兩個確認

- 同日打開第 0 節列出的七個 Agent／GenAI 職缺頁，確認 Apply 仍可用；共用 production Agent 主履歷，但摘要與前三個 bullet 要分別對準量化回測、agent harness、投資管理、金融服務 workflow 或保險流程。
- 確認自己的主打路線：若強項是 LLM Agent 與資料流程，首投上述七職；若強項是研究 infra／C++，主投 Point72 Quantitative Software Developer；若已有實盤／交易系統經驗，新增中信計量、元大期貨、玉山與 Anti；若已有 ETF／投組與證照，再看永豐投信／中信投信、AB、BlackRock 與 Invesco。

### 6.2 本週：準備四個可展示案例

| 能力 | 至少準備一個可講案例 | 面試官可能追問 |
|---|---|---|
| LLM Agent | LangGraph 狀態設計、multi-agent 協作、RAG／結構化輸出評估 | 為什麼要多 agent？如何控制成本、延遲與幻覺？ |
| 回測可信度 | 前視偏差、交易成本、滑價、資料時間點與樣本外測試 | 為什麼回測賺錢，上線卻虧損？ |
| 效能工程 | 向量化、多程序、cache、profiling 前後數字 | 真正瓶頸在哪？如何證明優化有效？ |
| 生產整合 | Python API、C++ 整合，或 LoRA／SFT 小型實作 | 如何部署、監控、降級與重現結果？ |

另把逐筆撮合、造市義務、gamma／vega，以及大小台與 TXO 週選的商品規格過一遍。回答「為什麼想進量化」時，應把技術能力連到市場資料、研究迭代或風險控制，而不只說對 AI 有興趣。

### 6.3 面試時：把這些問題問清楚

- **職務定位**：LLM Agent 是核心生產系統、研究工具，還是概念驗證？一年內的成功指標是什麼？
- **團隊介面**：資訊部如何與量化研究、交易與 C++ 團隊合作？誰負責模型、資料、回測與上線？
- **穩定性與資源**：專案預算、資料與算力是否已到位？若績效或市況不如預期，這個職位如何被評估？
- **薪酬口徑**：150–400 萬是固定薪、保證獎金，還是含預估績效？團隊與個人獎金如何計算？是否有 sign-on？
- **小公司盡職調查**：宏穩成立於 2023 年、LinkedIn 規模為 11–50 人；「工程師平均年薪 500 萬+」是公司宣傳，應請對方說明實際 offer 結構與過往獎金發放方式。

### 6.4 備援投遞策略

- **VICI LLM**：不是傳統 C++ 備援；直接強調 RAG、tool use、LangGraph、模型評估、微調／壓縮與 MLOps，並準備 latency、成本與可靠性數字。
- **Binance AI Agent／LLM Data Scientist**：AI Agent 版主打 context／memory、multi-hop retrieval、MCP、eval 與 prompt-injection defense；LLM Data Scientist 版再補 vLLM／SGLang、核心模型與 GPU inference，不要混成同一份摘要。
- **Polymer AI／Data／Full Stack**：AI 版講端到端產品與模型生命週期；Data 版講 lineage、品質告警、權限與 audit；Full Stack 版講風控／研究工具的 API、前端與 observability。三者都先確認實際服務投資、交易或風控的比例。
- **BJAK AI Finance Agent**：用「人工流程 → Agent／規則／human review 分工 → eval／監控／fallback → 可量測營運結果」講 production ownership；先接受它是金融服務／保險流程，不是 alpha 或交易研究職。
- **凱基金控**：工程職強調金融 GenAI、RAG／Agent、K8s 與可觀測性；新興科技職則改寫成市場／監理研究、PoC 與跨單位推進，不要把後者當成 hands-on AI engineer。
- **台灣人壽／國泰人壽 AI／GenAI**：台灣人壽版用保險流程、規則引擎、RPA 與 human-in-the-loop；國泰版用低延遲 inference、gateway、multi-agent、MCP／A2A 與部署監控。兩者都不要只展示聊天機器人。
- **Binance Research Data Scientist**：準備 transformer／post-training、RLHF／RLVR、agent eval、adversarial prompt injection 與嚴謹 ablation；若沒有核心模型訓練或研究輸出，列為挑戰投遞。
- **Jade／Timeline**：Jade 版主打研究假設、回測偏誤與策略產品化；Timeline 版主打 ML predictive modeling，避免把 LLM 寫成主角。
- **Point72 Quantitative Software Developer**：把專案翻成 research infra、資料 pipeline、backtesting、CI/CD 與大型 codebase 故事；補強 C++ 與分散式任務調度證據。
- **Kronos／WorldQuant／Point72 QR／Optiver**：準備全英文面試、C++、機率、研究方法與市場題；不要把它們當成 LLM Agent 的同型職缺。
- **AB／BlackRock／Invesco／JPM／HSBC／State Street**：先按投組、ETF、電子交易與 dealer 路線篩硬門檻；沒有對應金融經驗或證照時，不因品牌知名就擠掉更貼技能的 Agent／工程職。
- **Anti／Gate／Binance Trading Data／EMQ**：依序對應 live HFT、機構流動性分析、交易資料與 FX／treasury；只有 Anti 是直接 prop trading，其餘不要包裝成 alpha 研究。
- **HTC／Ally／XinChen**：HTC 適合把 Agent 轉成投資研究 workflow；Ally 是較實際的 private-markets 初階入口；XinChen CIO 只作極資深市場需求參考。
- **元大證券資深量化、富邦 HFT、凱基證券 HFT、永豐證券**：先取得近期完整 JD 與 Apply，再投入客製履歷時間；不要把元大期貨、其他券商或同金控 GenAI 職外推成這些職位仍在招募。
- **擎天交易室／Cyphercore**：本次查無可靠公開資料。若名稱來自人脈，先取得公司登記全名再查，不要直接納入投遞排序。

---

## 7. 迷你詞彙表

| 詞彙 | 本文中的意思 |
|---|---|
| prop shop | 用公司自有資金交易、不對外管理客戶資金的自營交易公司 |
| alpha | 扣除市場或基準影響後，策略額外產生的報酬或預測訊號 |
| infra | 行情、下單、資料、運算、監控等基礎工程系統 |
| OA | Online Assessment，正式面試前的線上測驗 |
| co-location | 把交易主機放在交易所撮合系統附近，以降低網路延遲 |
| PnL cut | 依交易損益（Profit and Loss）按比例分配獎金 |
| discretionary bonus | 由公司或主管依整體績效裁量的獎金，沒有固定公式 |
| regime | 市場狀態，例如高波動、低波動、趨勢或盤整 |
| look-ahead bias | 回測時誤用當下尚未公布的未來資訊，即前視偏差 |
| market making | 持續提供買賣雙邊報價、賺取價差並管理庫存風險的造市策略 |

---

*以上引用之匿名平台（面試趣／PTT／Dcard／Glassdoor）內容均為個人經驗自述，時效與代表性有限；公司自述薪酬（宏穩 LinkedIn、Kronos PTT）未經第三方驗證，決策前請以最新職缺與實際 offer 為準。*
