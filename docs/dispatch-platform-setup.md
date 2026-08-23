# M7.2/M7.3 派遣前置：平台申請與憑證設定指南

目的：讓「真正向 QuantConnect / Shioaji 派遣」（見 `PLAN.md` M7.2/M7.3）可以開始執行。
本文記錄兩個平台的註冊、API 憑證申請、以及本專案的憑證放置規範。

> [!IMPORTANT]
> 憑證安全規則（M7.3 要求，適用於所有平台）：
> API key / secret / CA 憑證**只放本機已忽略的 `.env` 或密碼管理器**，
> 不進 git、不進 prompt、不進 artifact、不進 Langfuse trace。
> Execution Gateway 是唯一讀取憑證的元件；Research Agent 的 context 永不出現憑證。

---

## 1. QuantConnect（M7.2 第一個派遣平台）

### 1.1 註冊帳號

1. 前往 https://www.quantconnect.com/signup 註冊（免費）。
2. 免費層（free tier）內容足夠本專案使用：
   - 1 個 free backtest node ＋ 1 個 research node
   - 雲端 dataset、web IDE、backtest、reports
   - 限制：1 個成員、1 個組織（organization）、1 GB 儲存、單檔上限 32 KB
   - **注意：免費層不含 live trading**——本專案目前也只需要 compile/backtest/paper
3. 升級/降級隨時可在 Organization → Home → Edit Plan 操作。

### 1.2 取得 API 憑證

Adapter（`src/stock_agent/execution/quantconnect.py`）需要兩個值：

| 環境變數 | 來源 |
|---|---|
| `QC_USER_ID` | 帳號的數字 ID |
| `QC_API_TOKEN` | API token |

取得步驟：

1. 登入後進入 **My Account → Security**（https://www.quantconnect.com/settings/）
2. 選擇 **Request Email With Token and Your User-Id for API Requests**
3. 系統寄出 email，內含 User ID 與 API token
4. 寫入 repo 根目錄已忽略的 `.env`：

```bash
# .env（gitignored）
QC_USER_ID=1234567
QC_API_TOKEN=（email 裡的 token）
```

注意事項：

- API 認證是「token＋時間戳」的 SHA-256 Basic auth（細節見
  [`quantconnect-api-notes.md`](quantconnect-api-notes.md) §1），**本機時鐘不準會一直 401**。
- **輪替 token 前**必須先停止所有運行中的 backtest／optimization／live algorithm。
- 驗證憑證是否可用（官方驗證端點 `/authenticate`）：

```bash
uv run python - <<'PY'
import base64, hashlib, os, time, urllib.request, json

user_id = os.environ["QC_USER_ID"]
token = os.environ["QC_API_TOKEN"]
ts = int(time.time())
digest = hashlib.sha256(f"{token}:{ts}".encode()).hexdigest()
auth = base64.b64encode(f"{user_id}:{digest}".encode()).decode()
req = urllib.request.Request(
    "https://www.quantconnect.com/api/v2/authenticate",
    data=json.dumps({}).encode(),
    headers={"Authorization": f"Basic {auth}", "Timestamp": str(ts)},
    method="POST",
)
print(urllib.request.urlopen(req).read().decode())  # 預期 {"success": true}
PY
```

（先 `set -a; source .env; set +a` 讓變數進入環境。）

### 1.3 對應 M7.2 手動走查清單

申請完成後，照 PLAN M7.2 第一項在 web IDE 人工走一遍，記錄每步的狀態與語意：

- [ ] 建立 Python project（對應 `/projects/create`，`language="Py"`）
- [ ] 貼上最小策略程式碼 → Compile（對應 `/compile/create`）
- [ ] Submit backtest → 讀取結果（對應 `/backtests/create`／`/backtests/read`）
- [ ] 建立 Paper Trading live algorithm（`/live/create`，版本 `"-1"`＝QuantConnectBrokerage paper）
- [ ] 觀察 paper 狀態頁：orders／fills／fees／runtime errors 在 UI 上長什麼樣
- [ ] Stop／Liquidate 按下去之後的狀態變化

走查筆記直接補進 [`quantconnect-api-notes.md`](quantconnect-api-notes.md)。

---

## 2. Shioaji（M7.3 台灣券商模擬）

### 2.1 前提：永豐金證券帳號

Shioaji API **必須先有永豐金證券（Sinopac）帳號**才能申請——沒有「公開匿名 sandbox」。
還沒開戶的話：

1. 到永豐金證券官網 https://www.sinotrade.com.tw 辦理線上開戶（需身分證＋e-mail＋手機）
2. 等待審核通過（通常數分鐘到一個工作天）

> 只打算用 `simulation=True`（模擬模式）也需要完成上述申請流程拿到 api_key/secret；
> simulation 是登入後的旗標，不是免註冊的沙箱。

### 2.2 申請 API Key / Secret

1. 登入永豐金個人服務平台 → **API Management**（https://www.sinotrade.com.tw/API）
2. 點「**新增 API KEY**」
3. 完成雙因子驗證（手機或 email）
4. 設定：
   - 有效期限
   - 允許的帳號
   - 權限範圍：行情、庫存、**交易**、正式環境（本專案勾到「交易」才夠 place/cancel 用）
   - IP 限制（建議綁定常用 IP）
5. **Secret Key 只顯示一次**——當場存進密碼管理器或 `.env`
6. 正式交易另需：
   - 從 API Management 下載 `.pfx` 交易憑證（CA）
   - 簽署 API 電子交易同意書（**證券與期貨要分別簽**）

### 2.3 寫入 `.env`

```bash
# .env（gitignored）— ShioajiSimulationAdapter 使用
SHIOAJI_API_KEY=（API Management 取得）
SHIOAJI_SECRET_KEY=（只顯示一次，務必當場保存）
```

> 本專案第一版只用 `simulation=True`（`ShioajiSimulationAdapter`）。
> simulation 首先是 integration test——其成交模型不等於真實市場，
> 不對外宣稱成交品質（PLAN M7.3 明確不做的事）。

### 2.4 驗證登入（smoke）

```bash
uv run python -c "
import shioaji as sj
api = sj.Shioaji(simulation=True)
accounts = api.login(api_key='...', secret_key='...')  # 或從 os.environ 讀
print(accounts)
"
```

（shioaji 套件刻意不在專案依賴裡——SDK seam 設計。驗證時用
`uv pip install shioaji` 臨時安裝，或建獨立 venv。）

---

## 3. 憑證總表

| 平台 | `.env` 變數 | 用途 | 對應里程碑 |
|---|---|---|---|
| QuantConnect | `QC_USER_ID` / `QC_API_TOKEN` | compile / backtest / paper 派遣 | M7.2 |
| Shioaji | `SHIOAJI_API_KEY` / `SHIOAJI_SECRET_KEY`（+ production 另需 `.pfx` CA） | 台股模擬下單 | M7.3 |

全部都在 gitignore 的 `.env`；CI 與公開部署一律沒有這些變數，
adapter 測試以注入 transport 的方式離線跑——**repo 本身保持 zero-credential**。

## 4. 下一步（接 PLAN 執行順序）

1. 申請 QuantConnect 帳號＋token（§1，約 10 分鐘）
2. 手動走查 §1.3 清單，把觀察補進 `quantconnect-api-notes.md`
3. 把 interrupt→dispatch 的迴路接上 graph（M7.2 wire-in step 3）
4. 有永豐帳號再做 §2；沒有的話 M7.3 排後
