# Iris Classification Prediction System (3R Final Project Backend)

3R 課程 Final Project 後端儲存庫，實作基於 `scikit-learn` 經典鳶尾花（Iris）資料集的分類預測系統。採用「**本地一次性訓練並輸出預訓練參數（JSON），後端與 CLI 啟動時直接載入參數推論**」的架構，避免每次啟動服務重複訓練模型，並提供自動化測試與 Docker Compose 部署設定。

## 專案結構

```text
.
├── .github/workflows/ci.yml      # GitHub Actions CI（格式化、lint、pytest 覆蓋率檢查）
├── scripts/
│   ├── prepare_data.py           # 150 -> 120 訓練 / 30 測試分層抽樣資料產生腳本
│   └── train_model.py            # 本地訓練模型並輸出預訓練參數檔的腳本
├── src/example/
│   ├── __init__.py               # 套件版本 (0.2.0)
│   ├── __main__.py               # 支援 python -m example --input <csv>
│   ├── demo_module.py            # 核心模組（資料切分、驗證、模型訓練與預訓練參數推論）
│   ├── models/
│   │   └── iris_model.json       # 已訓練完成的模型參數檔（跨版本相容 JSON 格式）
│   ├── cli.py                    # CLI 介面 (--input <csv_path>)
│   └── api.py                    # FastAPI 介面 (GET /health, POST /predict)
├── tests/
│   ├── data/
│   │   ├── iris_test.csv         # 30 筆分層測試集（含 species，三品種各 10 筆）
│   │   ├── iris_test_features.csv# 30 筆純特徵測試集（不含 species）
│   │   └── iris_bad.csv          # 缺欄位異常測試檔
│   ├── unit/test_demo_module.py  # 核心演算法、預訓練參數載入、準確率門檻與驗證單元測試
│   └── integration/
│       ├── test_cli.py           # CLI 整合測試
│       └── test_api.py           # FastAPI 整合測試
├── Dockerfile                    # 預設執行 CLI (iris-predict)
├── compose.yaml                  # backend (uvicorn + healthcheck) 與 frontend 服務編排
├── Makefile                      # 常用開發、訓練、lint 與測試指令
├── pyproject.toml                # black / isort / pytest / pylint 設定
└── setup.cfg                     # 套件依賴、版本 (0.2.0)、package_data 與 flake8 設定
```

## 資料集切分與模型預訓練機制

- 使用 `sklearn.datasets.load_iris()` 載入 150 筆公開資料（特徵：`sepal_length`, `sepal_width`, `petal_length`, `petal_width`；標籤：`species`），不含任何個資或患者資料。
- 以固定種子 `random_state=42` 執行分層抽樣（`stratify=species`）：
  - **120 筆**（每品種 40 筆）用於本地一次性訓練 `StandardScaler + LogisticRegression` 模型。
  - **30 筆**（每品種 10 筆）輸出至 `tests/data/iris_test.csv` 與 `tests/data/iris_test_features.csv` 作為獨立測試集（預訓練模型於 30 筆測試集準確率達 **93.33%**）。
- **預訓練參數載入（免重訓啟動）**：
  - 訓練完成的標準化參數（`scaler_mean`、`scaler_scale`）與分類權重（`coef`、`intercept`、`classes`）儲存於 `src/example/models/iris_model.json`。
  - 採用純 JSON 格式儲存參數而非二進位 pickle，確保跨 Python / scikit-learn 版本完全相容；FastAPI 與 CLI 啟動時直接載入該參數檔進行推論，不需重新訓練。

如需在本地重新產生測試集或重新訓練並覆寫模型參數檔：

```bash
python scripts/prepare_data.py
python scripts/train_model.py
# 或使用 Makefile：
make prepare-data
make train-model
```

## 本地安裝與使用

### Windows PowerShell
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### Linux/MacOS
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 1. CLI 推論（直接載入預訓練參數）

```bash
iris-predict --input tests/data/iris_test_features.csv
```
或
```bash
python -m example.cli --input tests/data/iris_test.csv
```

### 2. FastAPI 服務（直接載入預訓練參數）

```bash
uvicorn example.api:app --host 0.0.0.0 --port 8000
```

- `GET /health`：回傳 `{"status": "ok"}`（HTTP 200）
- `POST /predict`：上傳表單欄位 `file`（CSV 檔），回傳每筆樣本的 `predicted_species`、`confidence` 與 `probabilities`；若缺少必要欄位、空檔或包含非數值內容，回傳 HTTP 422。

### 3. 程式碼品質檢查與測試

```bash
isort --profile black .
black .
flake8
pylint src
make test-pytest
```

## Docker 與 Docker Compose

- 預設容器執行 CLI：

```bash
docker build -t iris-backend:0.2.0 .
docker run --rm -v "$(pwd)/tests/data:/data" iris-backend:0.2.0 --input /data/iris_test_features.csv
```

- 透過 `compose.yaml` 啟動 FastAPI 後端與前端整合環境（`backend` 覆寫 `entrypoint` 為 `uvicorn` 並配置 `/health` 健康檢查，`frontend` 引用 `3R_frontend#v1.0.0` 並透過 `BACKEND_URL=http://backend:8000` 連線且等待 `service_healthy`）：

```bash
docker compose up --build
```
