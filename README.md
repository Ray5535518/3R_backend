# Iris Classification Prediction System

**3R Final Project — Backend**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/Model-Logistic%20Regression-orange?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Deployment-Docker-2496ED?logo=docker&logoColor=white)
![Version](https://img.shields.io/badge/Version-0.2.0-lightgrey)

本專案為 3R 課程 Final Project 的後端系統，使用 `scikit-learn` 提供的經典鳶尾花（Iris）資料集，建立以特徵標準化（StandardScaler）與多類別 Logistic Regression 為核心的多類別分類預測系統。使用者可透過命令列介面（CLI）或 FastAPI Web API 上傳 CSV 資料，取得鳶尾花品種的預測結果與各類別的預測機率。模型訓練與推論分離：訓練後將參數儲存為 JSON，預設推論直接載入預訓練參數，不會重新訓練。

專案將核心演算法、使用者介面及部署環境分離，並透過固定亂數種子、輸入資料驗證、自動化測試、GitHub Actions 與 Docker，支援研究與軟體開發流程的可重現性（reproducibility）。

## 目錄

- [主要功能](#主要功能)
- [系統架構與預測流程](#系統架構與預測流程)
- [專案結構](#專案結構)
- [資料集與分類模型](#資料集與分類模型)
- [預訓練模型管理與發布](#預訓練模型管理與發布)
- [核心函式說明](#核心函式說明)
- [安裝方法](#安裝方法)
- [使用方法](#使用方法)
- [輸入與輸出格式](#輸入與輸出格式)
- [Docker 與 Docker Compose 部署](#docker-與-docker-compose-部署)
- [程式碼品質與自動化測試](#程式碼品質與自動化測試)
- [可重現性與限制](#可重現性與限制)

## 主要功能

| 功能 | 說明 |
| --- | --- |
| Dataset management | 載入 150 筆 Iris 資料，統一欄位名稱並進行分層抽樣。 |
| Input validation | 檢查 CSV 是否為空、必要欄位是否存在，以及特徵值是否為有效有限數值。 |
| Model training | 使用 `StandardScaler` 與 `LogisticRegression(max_iter=200)` 建立分類模型。 |
| Model persistence | 將標準化參數、迴歸係數、截距與類別名稱儲存為 JSON，支援預訓練模型載入。 |
| Model prediction | 支援單筆與批次預測，回傳預測品種、信心分數及各類別機率。 |
| Model evaluation | 使用獨立測試集計算分類準確率（accuracy）。 |
| Model caching | 在同一 Python 行程內快取已載入的預訓練模型，避免重複讀取 JSON。 |
| CLI | 透過 `iris-predict --input <csv_path>` 執行預測。 |
| Web API | 提供健康檢查及 CSV 上傳預測端點。 |
| Testing & CI | 提供單元測試、整合測試及自動化程式碼品質檢查。 |
| Containerization | 支援 Docker 單獨執行後端，以及 Docker Compose 前後端整合。 |

## 系統架構與預測流程

```mermaid
---
config:
  htmlLabels: false
  flowchart:
    wrappingWidth: 240
    nodeSpacing: 35
    rankSpacing: 35
---
flowchart TD
    A["Iris dataset (150)"] --> B["Stratified split"]
    B --> C["Training set (120)"]
    B --> D["Test set (30)"]
    C --> E["Fit StandardScaler"]
    E --> F["Fit Logistic Regression"]
    F --> G["Save model JSON"]
    G --> H["Load and cache model"]
    I["User CSV"] --> J["CLI / API / Python"]
    J --> K["Validate features"]
    K --> L["Scale and predict"]
    H --> L
    L --> M["Species and probabilities"]
    D --> N["Evaluate model"]
    H --> N
    N --> O["Accuracy"]
```

核心計算邏輯集中於 `src/example/demo_module.py`，不依賴 CLI 或 Web API。不同介面共用相同的資料驗證與預測函式，以維持預測行為的一致性。

## 專案結構

```text
.
├── .github/workflows/ci.yml       # GitHub Actions CI
├── scripts/
│   ├── prepare_data.py            # 產生分層測試資料
│   └── train_model.py             # 本地訓練、評估與 JSON 參數匯出
├── src/example/
│   ├── __init__.py                # 套件版本 (0.2.0)
│   ├── __main__.py                # python -m example 入口
│   ├── demo_module.py             # 資料處理、訓練、預測與評估
│   ├── cli.py                     # CLI 介面
│   ├── api.py                     # FastAPI 介面
│   └── models/
│       └── iris_model.json        # 預訓練模型參數（預設路徑）
├── tests/
│   ├── data/
│   │   ├── iris_test.csv          # 含 species 的 30 筆測試資料
│   │   ├── iris_test_features.csv # 僅含特徵的 30 筆測試資料
│   │   └── iris_bad.csv           # 缺少必要欄位的異常資料
│   ├── unit/test_demo_module.py   # 核心函式單元測試
│   └── integration/
│       ├── test_cli.py            # CLI 整合測試
│       └── test_api.py            # API 整合測試
├── .dockerignore                  # 排除不必要的 Docker Build Context 檔案
├── Dockerfile                     # Docker Image 建置設定
├── compose.yaml                   # 前後端服務編排
├── Makefile                       # 開發與測試指令
├── pyproject.toml                 # 開發工具設定
├── setup.cfg                      # 套件、依賴及工具設定
└── README.md
```

## 資料集與分類模型

### Iris dataset

使用 `sklearn.datasets.load_iris(as_frame=True)` 載入 150 筆公開鳶尾花資料，每個品種各 50 筆，不涉及個人或患者資料。

| 欄位 | 型態 | 說明 |
| --- | --- | --- |
| `sepal_length` | Numeric | 花萼長度（cm） |
| `sepal_width` | Numeric | 花萼寬度（cm） |
| `petal_length` | Numeric | 花瓣長度（cm） |
| `petal_width` | Numeric | 花瓣寬度（cm） |
| `species` | String | 品種標籤：`setosa`、`versicolor`、`virginica` |

### Training and testing split

採用 `train_test_split()`，固定 `random_state=42`，並使用 `stratify=dataset[TARGET_COLUMN]` 保持各品種的樣本比例。

| Species | 全部資料 | Training set | Test set |
| --- | ---: | ---: | ---: |
| setosa | 50 | 40 | 10 |
| versicolor | 50 | 40 | 10 |
| virginica | 50 | 40 | 10 |
| **Total** | **150** | **120 (80%)** | **30 (20%)** |

重新產生測試資料：

```bash
python scripts/prepare_data.py
```

### StandardScaler + Logistic Regression

模型採用兩階段訓練：先以訓練集估計各特徵的平均值與尺度，再使用標準化後的特徵訓練多類別 Logistic Regression。

```python
scaler = StandardScaler()
scaled_features = scaler.fit_transform(features.to_numpy(dtype=float))
classifier = LogisticRegression(max_iter=200, random_state=42)
classifier.fit(scaled_features, target)
```

對輸入樣本 $x$，使用訓練階段儲存的平均值 $\mu_j$ 與尺度 $s_j$ 進行標準化（不重新估計測試資料的統計量）：

$$
z_j = \frac{x_j-\mu_j}{s_j}.
$$

對每個類別 $k$，計算線性分數（logit）及 softmax 機率：

$$
\eta_k = \beta_k^\top z+b_k, \qquad
p_k(x)=\frac{\exp(\eta_k)}{\sum_{h=1}^{K}\exp(\eta_h)}.
$$

實作中先扣除各列最大 logit，再計算指數，以提高數值穩定性。預測類別為機率最大的類別，confidence 為該最大機率。預設資料有三個類別；`max_iter=200` 為最佳化迭代次數上限。

### Pretrained model and JSON parameters

預設模型檔案位於 `src/example/models/iris_model.json`（相對於核心模組所在目錄）。訓練完成後，模型以不可變的 `PretrainedIrisModel` dataclass 表示，推論以 NumPy 計算，不需重新呼叫 scikit-learn 的 `fit()`，亦不依賴 pickle/joblib 模型物件反序列化。

| JSON 欄位 | 意義 |
| --- | --- |
| `model_type` | `StandardScaler+LogisticRegression` |
| `feature_columns` | 四個特徵的固定順序 |
| `classes` | 類別名稱及其對應順序 |
| `scaler_mean`, `scaler_scale` | 訓練集的標準化平均值與尺度 |
| `coef`, `intercept` | 各類別的迴歸係數與截距（預設形狀為 3×4 與 3） |
| `random_state` | 訓練使用的亂數種子 |
| `training_samples` | 訓練樣本數 |

## 預訓練模型管理與發布

本專案採用 **Train once, predict many times** 的設計。模型在本機訓練完成後，將 StandardScaler 與 Logistic Regression 的數值參數保存為 `src/example/models/iris_model.json`，並以此檔案作為後續 CLI、FastAPI 與 Docker 推論的共同模型來源。使用者不需要為每次預測重新訓練模型。

### 模型生命週期

```mermaid
---
config:
  htmlLabels: false
  flowchart:
    wrappingWidth: 240
---
flowchart TD
    A[Train locally] --> B[Evaluate on test set]
    A --> C[Save model JSON]
    C --> D[Track in Git]
    C --> E[Package data]
    E --> F[Docker build]
    E --> G[Python installation]
    F --> H[Load and cache]
    G --> H
    H --> I[Predict without retraining]
```

模型訓練腳本實際上先儲存 JSON，再使用同一個已訓練模型評估測試集。Git 追蹤是建議的發布流程，並非訓練腳本的自動行為。

| 階段 | 對應檔案或函式 | 說明 |
| --- | --- | --- |
| Training | `scripts/train_model.py`, `train_model()` | 使用固定種子 42 與 120 筆分層訓練資料估計模型。 |
| Evaluation | `evaluate_model()` | 使用獨立的 30 筆測試資料計算 accuracy。 |
| Persistence | `save_model_parameters()` | 將模型參數匯出為 JSON。 |
| Packaging | `setup.cfg` | 透過 `models/*.json` 將既有參數檔納入套件。 |
| Deployment | `Dockerfile`, `.dockerignore` | 將來源模型納入建置環境並安裝套件。 |
| Inference | `load_model_parameters()`, `get_trained_model()` | 讀取已儲存參數並在同一 Python process 內快取。 |

### 模型檔案的版本控制

建議將 `src/example/models/iris_model.json` 與對應訓練程式一併提交至 Git Repository，使其他使用者 clone 專案後可以直接安裝、部署與推論，不必重新訓練。此 JSON 僅包含模型數值參數及中繼資料，不包含逐筆訓練資料。

確認模型是否存在及已被 Git 追蹤：

```bash
python -c "from pathlib import Path; assert Path('src/example/models/iris_model.json').is_file()"
git ls-files src/example/models/iris_model.json
```

若第二個指令沒有輸出，檢查是否受到 Git ignore 規則影響：

```bash
git check-ignore -v src/example/models/iris_model.json
```

若模型尚未產生，先完成 editable installation，再執行 `python scripts/train_model.py`。確認模型內容及測試結果後，可將模型加入版本控制：

```bash
git add src/example/models/iris_model.json
git commit -m "chore: include pretrained Iris model parameters"
```

若模型已被忽略，應先檢視並適當調整 `.gitignore`，而不是直接強制加入。模型更新時建議同步記錄訓練設定、相依套件版本與測試準確率。固定亂數種子有助於重現訓練結果，但不保證不同套件版本產生完全相同的參數。

## 核心函式說明

以下函式均定義於 `src/example/demo_module.py`。

### 1. Dataset management

| 函式 | 參數 | 回傳值 |
| --- | --- | --- |
| `load_iris_dataset()` | 無 | `pd.DataFrame` |
| `load_iris_splits(random_state=42, test_size=30)` | 亂數種子、測試集筆數 | `(train_df, test_df)` |

`load_iris_dataset()` 將原始特徵欄位重新命名為統一的 snake_case 格式，並將整數類別標籤轉換為品種名稱。`load_iris_splits()` 進行分層抽樣並重設兩份資料的 index，預設回傳 120 筆訓練資料與 30 筆測試資料。

### 2. Input validation

**`validate_input_dataframe(df: pd.DataFrame) -> pd.DataFrame`**

在模型訓練及預測之前檢查輸入資料：

- DataFrame 不可為空，且必須包含全部四個必要特徵欄位。
- 特徵值不可缺失（例如 `NaN`），且必須可轉換為數值。
- 特徵值必須為有限數值，不接受正負無限大（`inf`、`-inf`）。
- 若驗證成功，回傳依照 `FEATURE_COLUMNS` 排列、轉為浮點數的特徵 DataFrame；額外欄位（包含 `species`）不會傳入模型。
- 若驗證失敗，拋出含錯誤原因的 `ValueError`。

目前並未限制特徵必須為正數或落在 Iris 資料的觀測範圍內。

### 3. Model training, persistence and caching

| 函式 | 用途與回傳值 |
| --- | --- |
| `train_model(train_df=None, random_state=42)` | 驗證訓練特徵與標籤欄位，擬合 StandardScaler 與 Logistic Regression，回傳 `PretrainedIrisModel`；不會自動寫檔。 |
| `save_model_parameters(model, model_path=DEFAULT_MODEL_PATH)` | 建立所需目錄，將模型參數寫入 UTF-8 JSON，回傳 `Path`。 |
| `load_model_parameters(model_path=DEFAULT_MODEL_PATH)` | 讀取 JSON 並重建 `PretrainedIrisModel`；檔案不存在時拋出 `FileNotFoundError`。 |
| `get_trained_model()` | 首次呼叫時載入預設 JSON，使用 `@lru_cache(maxsize=1)` 快取模型；不會重新訓練。 |

`train_model()` 未指定資料時使用預設 120 筆訓練集。快取只在同一 Python 行程內有效；更新 JSON 後，可重新啟動服務或呼叫 `get_trained_model.cache_clear()`，使下次呼叫重新讀檔。

#### PretrainedIrisModel

| 方法 / 屬性 | 用途 |
| --- | --- |
| `classes_` | 回傳 NumPy 類別陣列，提供 sklearn 風格介面。 |
| `predict_proba(features)` | 接受 DataFrame 或 NumPy array，標準化後計算 softmax 機率。 |
| `predict(features)` | 回傳各樣本最大機率對應的品種。 |
| `to_dict()` | 將模型轉為可 JSON 序列化的字典。 |
| `from_dict(payload)` | 檢查必要參數鍵值、轉換型別並重建模型。 |

直接使用類別方法時，NumPy array 必須依照 `FEATURE_COLUMNS` 順序排列；建議一般使用者透過 `predict_dataframe()` 進行完整的特徵驗證。`from_dict()` 並未全面驗證參數形狀、尺度或中繼資料一致性。

### 4. Prediction

| 函式 | 輸入 | 回傳值 |
| --- | --- | --- |
| `predict_dataframe(df, model=None)` | DataFrame、選用的已訓練模型 | `list[dict[str, Any]]` |
| `predict_csv(source, model=None)` | CSV 路徑或檔案串流、選用的已訓練模型 | `list[dict[str, Any]]` |

`predict_dataframe()` 先驗證特徵，再呼叫 `predict()` 與 `predict_proba()`，將每筆結果整理為字典。若未提供模型，使用 `get_trained_model()` 取得預設模型。`predict_csv()` 使用 `pd.read_csv()` 讀取資料，再委派給 `predict_dataframe()`；空檔、CSV 解析錯誤及解碼錯誤會轉換為 `ValueError`。

### 5. Model evaluation

**`evaluate_model(test_df=None, model=None) -> float`**

使用含 `species` 真實標籤的測試資料進行預測，並透過 `accuracy_score()` 計算正確分類比例：

$$
\mathrm{Accuracy}=\frac{1}{n_{\mathrm{test}}}\sum_{i=1}^{n_{\mathrm{test}}}\mathbf{1}(\hat{y}_i=y_i).
$$

未指定測試資料時使用預設的 30 筆測試集；未指定模型時載入或重用預設 JSON 模型。回傳值介於 0 與 1 之間。若使用自訂訓練資料或切分種子，應同時傳入相應的模型及獨立測試集，避免資料洩漏。

### Python 使用範例

```python
from example.demo_module import (
    evaluate_model,
    load_iris_splits,
    predict_dataframe,
    train_model,
    save_model_parameters,
    load_model_parameters,
)

train_df, test_df = load_iris_splits()
model = train_model(train_df)
model_path = save_model_parameters(model)
model = load_model_parameters(model_path)
results = predict_dataframe(test_df, model=model)
accuracy = evaluate_model(test_df, model=model)

print(results[0])
print(f"Test accuracy: {accuracy:.2%}")
```

## 安裝方法

### 環境需求

- Python 3.10 以上（`setup.cfg` 的 `python_requires = >=3.10`）；Docker 使用 Python 3.11。
- `pip`、`venv`；若從 GitHub 取得原始碼則需 Git。
- 核心相依套件與最低版本由 `setup.cfg` 定義；安裝時由 pip 自動解析。
- 使用 Docker 部署時需 Docker Engine 或 Docker Desktop，以及 Docker Compose v2（整合部署時）。

先從 GitHub clone 此 Repository，或下載原始碼，並在含有 `pyproject.toml`、`setup.cfg` 的專案根目錄開啟 Terminal。

### Linux / macOS

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

`-e` 表示 editable installation，修改原始碼後通常不需重新安裝；`[dev]` 安裝專案設定中定義的開發用額外套件。

若只需執行專案而不需開發工具，可安裝基本套件（若來源尚無模型 JSON，建議先使用 editable installation 產生模型，再執行一般安裝）：

```bash
python -m pip install .
```

### 套件依賴與 CLI 入口

| Runtime dependency | Minimum version | 用途 |
| --- | --- | --- |
| `numpy` | 1.26.0 | 標準化、矩陣運算與 Softmax |
| `pandas` | 2.0.0 | CSV 讀取與 DataFrame 處理 |
| `scikit-learn` | 1.4.0 | Iris 資料、分層切分、模型訓練與評估 |
| `fastapi` | 0.110.0 | Web API |
| `python-multipart` | 0.0.9 | CSV 表單上傳 |
| `uvicorn[standard]` | 0.27.0 | ASGI 伺服器 |

開發用 extras `[dev]` 包含 black、flake8、httpx、isort、pylint、pytest 與 pytest-cov。套件名稱為 `example`，版本為 `0.2.0`，並提供 `example` 與 `iris-predict` 兩個 console scripts，皆指向 `example.cli:main`。

確認安裝：

```bash
iris-predict --help
python -c "from example.demo_module import load_iris_dataset; print(load_iris_dataset().shape)"
```

第二個指令預期輸出 `(150, 5)`。

### 準備預訓練模型

若預設 JSON 已隨專案提供，可直接執行推論，不必重新訓練。若缺少模型檔案，請先完成上述 editable installation，並在專案根目錄執行：

```bash
python scripts/train_model.py
```

`scripts/train_model.py` 的 `main()` 使用 argparse 解析 `--output`，以固定種子 42 進行分層切分，使用 120 筆訓練資料估計模型參數，儲存 JSON，最後使用另外 30 筆測試資料計算 accuracy。評估時直接傳入本次訓練的模型，因此不需要重新載入 JSON。

| 參數 | 說明 |
| --- | --- |
| `--output` | 選填；指定輸出 JSON 路徑，預設為 `DEFAULT_MODEL_PATH`。 |
| `--help` | 顯示腳本的使用說明。 |

在 editable installation 下，預設輸出為 `src/example/models/iris_model.json`。如需指定其他輸出位置：

```bash
python scripts/train_model.py --output artifacts/iris_model.json
```

自訂路徑不會改變 `get_trained_model()` 的預設載入位置；若要使用自訂模型，請透過 `load_model_parameters(Path(...))` 載入，再將模型傳入預測函式。

腳本會輸出訓練筆數、亂數種子、測試筆數、四位小數的 accuracy 與 JSON 儲存路徑。實際 accuracy 以執行結果為準。

亦可直接透過核心函式訓練並儲存：

```bash
python -c "from example.demo_module import train_model, save_model_parameters; print(save_model_parameters(train_model()))"
```

確認模型可以載入：

```bash
python -c "from example.demo_module import get_trained_model, evaluate_model; print(get_trained_model().classes_); print(evaluate_model())"
```

### 模型參數的套件打包

`setup.cfg` 已包含以下設定：

```ini
[options.package_data]
example = models/*.json
```

這使 `models/` 中已存在的 JSON 可以隨 Python 套件安裝。此設定不會自行產生模型檔案。若要發布套件或建置 Docker Image，應先確認來源目錄中的 `src/example/models/iris_model.json` 已存在；一般安裝後的模型位置則是已安裝套件內的 `example/models/iris_model.json`。

若在同一 Python process 內更新 JSON，已快取的模型不會自動更新，可呼叫 `get_trained_model.cache_clear()` 或重新啟動 process。

## 使用方法

### 1. Command-line interface (CLI)

在專案根目錄執行：

```bash
iris-predict --input tests/data/iris_test_features.csv
```

亦可使用另一個已註冊的 CLI 指令：

```bash
example --input tests/data/iris_test_features.csv
```

亦可使用 Python module 入口：

```bash
python -m example --input tests/data/iris_test_features.csv
python -m example.cli --input tests/data/iris_test.csv
```

查看可用參數：

```bash
iris-predict --help
```

`--input` 指定 CSV 檔案路徑，檔案可以只含四個特徵，也可以額外包含 `species`；預測時不使用真實品種欄位。

### 2. FastAPI Web API

啟動後端服務：

```bash
uvicorn example.api:app --host 0.0.0.0 --port 8000
```

啟動後可於瀏覽器開啟 [Swagger UI](http://localhost:8000/docs) 測試 API（使用 FastAPI 預設文件設定時）。

| HTTP method | Endpoint | 功能 |
| --- | --- | --- |
| GET | `/health` | 確認 API 服務是否正常回應。 |
| POST | `/predict` | 透過 `multipart/form-data` 上傳 CSV，取得預測結果。 |

**Health check**

```bash
curl http://localhost:8000/health
```

預期回傳 HTTP 200：

```json
{"status": "ok"}
```

**CSV prediction**

```bash
curl -X POST http://localhost:8000/predict -F "file=@tests/data/iris_test_features.csv"
```

Windows PowerShell 可將 `curl` 替換為 `curl.exe`。CSV 必須透過名為 `file` 的表單欄位上傳。依專案的 API 規格，若缺少必要特徵、輸入為空或含無效特徵值，回傳 HTTP 422。

## 輸入與輸出格式

### Input CSV

CSV 首列必須含有以下四個欄位名稱（大小寫須一致）：

```csv
sepal_length,sepal_width,petal_length,petal_width
5.1,3.5,1.4,0.2
6.0,2.9,4.5,1.5
6.5,3.0,5.8,2.2
```

欄位順序可不同，核心函式會重新排列。`species` 僅在訓練或評估時為必要欄位。

### Prediction results

核心預測函式回傳由字典組成的 list。以下為單筆結果的 JSON 表示範例（機率為示意值，非實際執行結果）：

```json
[
  {
    "row_index": 0,
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2,
    "predicted_species": "setosa",
    "confidence": 0.98,
    "probabilities": {
      "setosa": 0.98,
      "versicolor": 0.02,
      "virginica": 0.0
    }
  }
]
```

| 欄位 | 說明 |
| --- | --- |
| `row_index` | 以 0 起始的輸入資料列位置，非原始 DataFrame index。 |
| 四個特徵欄位 | 驗證後的原始數值特徵。 |
| `predicted_species` | 模型預測的品種。 |
| `confidence` | 最大類別預測機率，四捨五入至小數點後四位。 |
| `probabilities` | 各品種的預測機率，四捨五入至小數點後四位。 |

CLI 的呈現方式及 API 最外層回應結構以 `cli.py`、`api.py` 實作為準。

## Docker 與 Docker Compose 部署

### 1. Build Docker Image

Dockerfile 以 `python:3.11-slim` 為基底，工作目錄為 `/app`，複製套件設定、README、`src/` 與 `scripts/`，並使用 `pip install --no-cache-dir .` 安裝套件及執行階段依賴。`EXPOSE 8000` 宣告 API 使用的連接埠，但不會自行啟動或發布 API。

**目前 Dockerfile 不會執行模型訓練。** 因此必須在建置前確保來源目錄中的預訓練模型 JSON 已存在。如果尚未產生，先在本機的 editable installation 環境執行：

```bash
python scripts/train_model.py
```

確認模型存在（跨平台）：

```bash
python -c "from pathlib import Path; assert Path('src/example/models/iris_model.json').is_file(), 'Missing model JSON'"
```

確認 `.dockerignore` 未排除該檔案後，在專案根目錄建置：

```bash
docker build -t iris-backend:0.2.0 .
docker images iris-backend
```

`COPY src ./src` 將來源模型帶入 Image 的建置環境，`setup.cfg` 的 package data 設定則將其納入已安裝的套件。建置成功後建議實際驗證：

```bash
docker run --rm --entrypoint python iris-backend:0.2.0 -c "from example.demo_module import DEFAULT_MODEL_PATH, get_trained_model; print(DEFAULT_MODEL_PATH); print(get_trained_model().classes_)"
```

此指令可確認容器內的模型檔案確實能被載入，而非僅確認 Image 建置成功。

#### Docker Build Context and Model Packaging

本專案的 `.dockerignore` 排除不必要的版本控制資訊、虛擬環境、Python 快取、測試報告及建置產物，以減少 Docker Build Context 大小。

| 排除規則 | 用途 |
| --- | --- |
| `.git`, `.gitignore` | 排除版本控制資訊及 Git ignore 設定。 |
| `.venv`, `venv` | 排除本機 Python 虛擬環境。 |
| `__pycache__`, `*.pyc` | 排除 Python 快取及編譯檔案。 |
| `.pytest_cache`, `.coverage`, `htmlcov` | 排除測試快取及覆蓋率報告。 |
| `build`, `dist`, `*.egg-info` | 排除套件建置產物及中繼資料。 |

目前 `.dockerignore` 未排除 `models/` 或 `*.json`，因此只要來源模型存在，`COPY src ./src` 即可將它複製至建置環境，再由 `pip install --no-cache-dir .` 配合 `setup.cfg` 的 `[options.package_data]` 安裝模型。Dockerfile 本身不會產生模型；若 JSON 不存在，Image 仍可能建置成功，但預設模型載入時會發生 `FileNotFoundError`。

確認已安裝的模型檔案存在、可載入且能執行評估：

```bash
docker run --rm --entrypoint python iris-backend:0.2.0 -c "from example.demo_module import DEFAULT_MODEL_PATH, get_trained_model, evaluate_model; assert DEFAULT_MODEL_PATH.is_file(), DEFAULT_MODEL_PATH; print(DEFAULT_MODEL_PATH); print(get_trained_model().classes_); print(evaluate_model())"
```

預設三個類別為 `setosa`、`versicolor`、`virginica`；accuracy 以實際執行結果為準。上述檢查比單純執行 `docker images` 或 CLI `--help` 更能確認預訓練模型可用。

更新來源 JSON 後，須重新建置 Docker Image（Compose 部署時使用 `docker compose up --build`），並以更新後的 Image 啟動容器；既有 Image 不會自動同步本機檔案。

### 2. Run CLI with Docker

Dockerfile 設定 `ENTRYPOINT ["iris-predict"]` 與 `CMD ["--help"]`，因此不帶參數時顯示 CLI 說明，傳入 `--input` 時則執行預測。

```bash
docker run --rm iris-backend:0.2.0
```

Linux / macOS：

```bash
docker run --rm -v "$(pwd)/tests/data:/data:ro" iris-backend:0.2.0 --input /data/iris_test_features.csv
```

Windows PowerShell：

```powershell
docker run --rm -v "${PWD}/tests/data:/data:ro" iris-backend:0.2.0 --input /data/iris_test_features.csv
```

- `--rm`：程式執行結束後自動移除 Container。
- `-v`：將本機測試資料目錄掛載至 Container 的 `/data`。
- `:ro`：以唯讀方式掛載資料，避免修改原始 CSV。
- `--input`：指定 Container 內部的 CSV 路徑。

亦可直接驗證 Docker 內的核心函式：

```bash
docker run --rm --entrypoint python iris-backend:0.2.0 -c "from example.demo_module import evaluate_model; print(evaluate_model())"
```

CLI 是一次性任務，預測完成後 Container 正常結束，不需要維持 Running 狀態。

若 Image 已發布至 Docker Hub，可使用 `docker pull <username>/<image>:<tag>` 下載，再將上述 `docker run` 中的 Image 名稱替換為對應名稱。

### 3. Run FastAPI with Docker

若只需要後端 API，可覆寫預設 CLI entrypoint：

```bash
docker run --rm -p 8000:8000 --entrypoint uvicorn iris-backend:0.2.0 example.api:app --host 0.0.0.0 --port 8000
```

在另一個 Terminal 使用 `curl http://localhost:8000/health` 檢查服務，或開啟 `http://localhost:8000/docs`。`-p 8000:8000` 將容器的 API 連接埠映射至本機。

### 4. Run with Docker Compose

與單獨建置 Image 相同，請先確認來源模型 JSON 已存在。

```bash
docker compose up --build
```

若希望在背景執行：

```bash
docker compose up --build -d
docker compose ps
docker compose logs -f backend
```

`compose.yaml` 中，`backend` 覆寫預設 CLI entrypoint，改用 Uvicorn 啟動 FastAPI，並使用 `/health` 進行健康檢查；`frontend` 透過 `BACKEND_URL=http://backend:8000` 連線，且等待後端達到 `service_healthy` 狀態。前端使用的主機連接埠與 Image 設定以 `compose.yaml` 為準。

停止並移除 Compose 建立的服務容器及預設網路：

```bash
docker compose down
```

## 程式碼品質與自動化測試

### Formatting and linting

```bash
isort --profile black .
black .
flake8
pylint src
```

其中 `isort` 整理 import 順序、`black` 統一格式、`flake8` 與 `pylint` 檢查程式碼品質。若只希望檢查格式而不修改檔案：

```bash
isort --profile black --check-only .
black --check .
```

### Automated testing

```bash
make test-pytest
```

若環境未安裝 Make，可直接使用：

```bash
python -m pytest -v
```

執行指定類別的測試：

```bash
python -m pytest tests/unit -v
python -m pytest tests/integration -v
```

若已安裝 `pytest-cov`，可產生覆蓋率報告：

```bash
python -m pytest --cov=example --cov-report=term-missing
```

| 測試模組 | 測試範圍 |
| --- | --- |
| `tests/unit/test_demo_module.py` | 核心演算法、資料驗證及模型準確率門檻。 |
| `tests/integration/test_cli.py` | CLI 介面與核心模組的整合行為。 |
| `tests/integration/test_api.py` | FastAPI 端點與核心模組的整合行為。 |

GitHub Actions 的 CI 流程定義於 `.github/workflows/ci.yml`，涵蓋程式碼格式、lint 與 pytest 覆蓋率檢查；觸發條件及覆蓋率門檻以 workflow 實際設定為準。

## 可重現性與限制

- **Reproducibility：** 使用固定的資料切分與模型亂數種子；將已訓練參數儲存為 JSON，降低推論對 scikit-learn 模型序列化版本的依賴；仍應固定 Python 與相依套件版本，並保存相同模型檔案，以降低跨環境數值差異。
- **Reusable design：** 核心函式與 CLI、Web API 分離，可直接匯入其他 Python 程式使用。
- **Deployment consistency：** Docker 提供一致的執行環境，減少本機套件與設定差異。
- **Model limitations：** Iris 為小型教學資料集，30 筆測試資料所得的 accuracy 不代表所有未知資料的泛化表現。
- **Confidence limitations：** Logistic Regression 的 softmax 預測機率未經額外校準；confidence 不應直接解讀為預測必然正確的機率。
- **Input limitations：** 目前驗證著重欄位、數值及有限性，未檢查生物學合理範圍，也未完整驗證自訂訓練標籤的合法性。自訂訓練資料應包含三個 Iris 類別，以符合目前多類別係數與 softmax 的實作；二元分類並非此推論類別的設計目標。

## References

- [Iris dataset — scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html)
- [StandardScaler — scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
- [LogisticRegression — scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [FastAPI documentation](https://fastapi.tiangolo.com/)
- [Docker documentation](https://docs.docker.com/)
- [GitHub Actions documentation](https://docs.github.com/en/actions)

---

3R Final Project · Iris Classification Prediction System · Backend v0.2.0
