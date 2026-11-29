# TerraWatt: Multi-Region Electricity Demand Forecasting Using Time Series Analysis and Machine Learning

TerraWatt is a comprehensive, university-level electricity demand forecasting and model comparison platform designed for the Indian power grid. It evaluates classical time series models, statistical volatility formulations, machine learning algorithms, and deep learning architectures across six geographic series (India National, Northern Region, Western Region, Southern Region, Eastern Region, and North-Eastern Region).

---

## 1. Project Introduction & Problem Statement

Electricity demand forecasting is vital for power grid stability, economic generation scheduling, transmission planning, and energy trading. Over-forecasting leads to unnecessary fuel consumption, idle spinning reserve costs, and elevated carbon emissions. Under-forecasting causes grid frequency drops, forced load shedding, and costly emergency power purchases.

India's power transmission grid operates through five synchronous regional grids (NR, WR, SR, ER, NER) coordinated nationally by GRID-INDIA (formerly POSOCO). Demand across these regions features distinct seasonal cycles, agricultural loads, meteorological variations, and weekly human activity rhythms.

**TerraWatt** develops an end-to-end, reproducible, leak-free time series forecasting workflow that evaluates eleven distinct forecasting and volatility methodologies on identical data splits and horizons (7 days), automatically selects the best model for each region based on validation RMSE, and serves predictions through a modern, lightweight web dashboard.

---

## 2. Project Objectives

- **Historical Analysis:** Ingest and preprocess daily Energy Met figures (in Million Units, MU) from POSOCO / GRID-INDIA.
- **Stationarity & Trend Testing:** Perform Augmented Dickey-Fuller (ADF) and Kwiatkowski-Phillips-Schmidt-Shin (KPSS) tests on demand levels and first differences.
- **Fair Model Comparison:** Evaluate classical, machine learning, recurrent, transformer, and multivariate forecasting models on shared chronological validation and test windows.
- **Automatic Best Model Selection:** Select the optimal model independently for each region based solely on validation RMSE (MAE tie-breaker), evaluating final performance on held-out test data.
- **Seven-Day Demand Prediction:** Refit the selected regional models on complete historical data to project 7-day future demand schedules.
- **Interactive University Dashboard:** Provide a clean, intuitive web application with three dedicated views: Regional Dashboard, Model Comparison, and Future Forecast.

---

## 3. Dataset Description & Provenance

- **Source:** Daily POSOCO / GRID-INDIA national electricity consumption reports compiled and curated by Robbie Andrew ([Dataset Provenance & Source](https://robbieandrew.github.io/india/index.html)).
- **Raw File:** Preserved unmodified at `data/raw/POSOCO_data.csv` (SHA-256 fingerprint recorded).
- **Target Units:** Million Units (MU, where $1\text{ MU} = 1\text{ GWh} = 10^6\text{ kWh}$).
- **Geographic Series:**
  1. `India`: National aggregate demand met.
  2. `NR`: Northern Region (Delhi, Punjab, Haryana, UP, Rajasthan, J&K, HP, Uttarakhand, Chandigarh).
  3. `WR`: Western Region (Maharashtra, Gujarat, MP, Chhattisgarh, Goa, DD, DNH).
  4. `SR`: Southern Region (Tamil Nadu, Karnataka, Andhra Pradesh, Telangana, Kerala, Puducherry).
  5. `ER`: Eastern Region (West Bengal, Bihar, Odisha, Jharkhand, Sikkim).
  6. `NER`: North-Eastern Region (Assam, Meghalaya, Tripura, Manipur, Nagaland, Mizoram, Arunachal Pradesh).
- **Preprocessing Pipeline:** Daily frequency alignment (`asfreq('D')`), calendar sorting, explicit missing-day tracking without artificial fabrication, descriptive IQR outlier tracking, and extraction of the uninterrupted common modeling window (2,716 consecutive days).

---

## 4. Forecasting & Volatility Models (11 Approaches)

### A. Classical Time Series Models
1. **ARIMA (AutoRegressive Integrated Moving Average):** Fits autoregressive and moving average dynamics on first-differenced demand series with MLE convergence validation.
2. **SARIMA (Seasonal ARIMA):** Captures 7-day weekly periodicity ($s=7$) alongside non-seasonal autoregressive components to model recurrent operational rhythms.
3. **Holt-Winters Exponential Smoothing:** Incorporates additive level, trend, and 7-day seasonal components with optional trend damping.
4. **Seasonal Naive Baseline:** Projects future 7-day demand directly from the previous 7 days observed, establishing an academic baseline.

### B. Machine Learning Regression
5. **XGBoost:** Gradient boosted decision trees trained on leak-free lag features (Lag 1, 7, 14, 30), shifted rolling means (7-day, 30-day), and calendar indicators (day of week, month, weekend). Uses recursive multi-step forecasting without test-set leakage.

### C. Deep Learning Models
6. **LSTM (Long Short-Term Memory):** Compact PyTorch recurrent network using 30-day historical demand input windows and direct 7-day projection head, trained with Adam and internal chronological early stopping.
7. **GRU (Gated Recurrent Unit):** Compact recurrent network with reset and update gates, trained under an identical neural architecture protocol for direct comparison with LSTM.

### D. Additional Forecasting Model
8. **Prophet:** Additive generalized additive model (GAM) incorporating piecewise linear trend, weekly seasonality, and annual seasonality when sample length permits.

### E. Multivariate Model
9. **VAR (Vector Autoregression):** Jointly estimates inter-regional demand dynamics across the 5 regional series (NR, WR, SR, ER, NER) on first differences, capturing cross-regional load correlations.

### F. Transformer Architecture
10. **PatchTST (Patch Time Series Transformer):** Lightweight univariate transformer encoder operating on overlapping 6-day patches with a 4-day stride, self-attention, and direct multi-step forecast projection.

### G. Statistical Volatility Models
11. **ARCH & GARCH:** Fits ARCH(1) and GARCH(1,1) processes on daily demand increments ($\Delta Y_t$) to estimate conditional standard deviation ($\sigma_t$). Volatility forecasts are presented in a dedicated risk section and are not conflated with point demand predictions.

---

## 5. System Architecture

```
[POSOCO Raw CSV] 
       │
       ▼
[src/preprocessing.py] ──> Daily Alignment & EDA ──> [data/processed/demand.csv]
       │
       ▼
[src/stationarity.py] ───> ADF / KPSS Analysis ───> [results/analysis.json]
       │
       ▼
[src/forecasting.py] ────> 7-Day Rolling Origin Fitting (70% Train / 15% Val / 15% Test)
       │
       ├──> [src/models/classical.py]
       ├──> [src/models/xgboost_model.py]
       ├──> [src/models/lstm_model.py] & [src/models/gru_model.py]
       ├──> [src/models/patchtst_model.py]
       ├──> [src/models/prophet_model.py]
       ├──> [src/models/var_model.py]
       └──> [src/models/volatility_models.py]
       │
       ▼
[src/model_selector.py] ─> Best Model Selection (Validation RMSE / MAE tie-break)
       │
       ├──> [results/metrics.csv] & [results/predictions.csv]
       ├──> [results/best_models.json] & [saved_models/*_forecast.json]
       │
       ▼
[api/main.py] (FastAPI REST Backend)
       │
       ▼
[frontend/] (React + Vite + Chart.js Dashboard)
```

---

## 6. Installation & Setup

### Prerequisites
- Python 3.12 or 3.13
- Node.js 20+ or 22+

### 1. Clone & Setup Python Environment
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Setup React Frontend
```powershell
cd frontend
npm install
cd ..
```

---

## 7. Model Training & Offline Pipeline

All model fitting and evaluation run offline. Pre-computed reproducible experiment outputs are already bundled in `results/` and `saved_models/`.

To re-run the entire pipeline from scratch:

```powershell
# 1. Prepare clean daily demand series and stationarity analysis
python -m scripts.prepare_data

# 2. Train all models across 6 regions using chronological rolling origins
python -m scripts.train_models --workers 1

# 3. Inspect the model comparison rankings in the terminal
python -m scripts.evaluate_models
```

---

## 8. Starting the Application

### Start the FastAPI Backend
In Terminal 1:
```powershell
uvicorn api.main:app --port 8000 --reload
```
Interactive OpenAPI documentation will be accessible at: `http://127.0.0.1:8000/docs`.

### Start the React Frontend
In Terminal 2:
```powershell
cd frontend
npm run dev
```
Open your browser at: `http://localhost:5173`.

---

## 9. Evaluation Methodology & Academic Results

### Chronological Splitting Protocol
- **Training Period:** First 70% of chronological observations.
- **Validation Period:** Subsequent 15% of observations (used for hyperparameter selection and ranking).
- **Held-Out Test Period:** Final 15% of observations (evaluated only after model selection).
- **Rolling Horizons:** 7-day forecast origins sampled across validation and test splits with strict exclusion of future observations.

### Error Metrics
- **Mean Absolute Error (MAE):** $\frac{1}{H}\sum_{t=1}^H |y_t - \hat{y}_t|$ in MU.
- **Root Mean Squared Error (RMSE):** $\sqrt{\frac{1}{H}\sum_{t=1}^H (y_t - \hat{y}_t)^2}$ in MU.
- **Mean Absolute Percentage Error (MAPE):** $\frac{100\%}{H}\sum_{t=1}^H \left|\frac{y_t - \hat{y}_t}{y_t}\right|$ (excluding near-zero actuals).

### Automatically Selected Best Models by Region

| Geographic Region | Selected Winning Model | Selection Criterion | Validation RMSE (MU) | Final Test RMSE (MU) |
| :--- | :--- | :--- | :--- | :--- |
| **India (National)** | **LSTM** | Min Validation RMSE | 199.28 MU | 458.60 MU |
| **NR (Northern)** | **XGBoost** | Min Validation RMSE | 91.83 MU | 164.96 MU |
| **WR (Western)** | **PatchTST** | Min Validation RMSE | 101.34 MU | 119.22 MU |
| **SR (Southern)** | **XGBoost** | Min Validation RMSE | 38.72 MU | 48.30 MU |
| **ER (Eastern)** | **PatchTST** | Min Validation RMSE | 38.39 MU | 49.04 MU |
| **NER (North-Eastern)**| **XGBoost** | Min Validation RMSE | 5.04 MU | 3.30 MU |

*Key Takeaway:* Machine learning (XGBoost) and transformer architectures (PatchTST) consistently demonstrate superior generalization on regional series with sharp weekly dynamics, while recurrent neural networks (LSTM) excel on national aggregate demand patterns.

---

## 10. Verification & Automated Tests

Run the full automated test suite verifying dataset alignment, leak-free feature creation, model output shapes, metric calculations, and API contracts:

```powershell
pytest -q
```

To run fast non-fitting tests:
```powershell
pytest -k "not test_prediction_shapes"
```

To verify the frontend production build:
```powershell
cd frontend
npm run build
```

---

## 11. Limitations & Future Scope

- **Exogenous Variables:** The current pipeline utilizes univariate historical demand met and multivariate regional series. Future enhancements could incorporate daily temperature extremes, humidity, solar irradiation, and public holidays.
- **Prediction Intervals:** Currently, the system provides point forecasts for demand and conditional variance via ARCH/GARCH. Conformal prediction or quantile regression can generate calibrated prediction intervals.
- **Coherence Harmonization:** While the regional sum closely tracks the national total (max observed difference < 1.5 MU), independent regional models can produce minor numerical discrepancies against direct national forecasts.

---

## 12. University Viva & Demonstration Guide

Open the [model walkthrough notebook](notebooks/03_model_walkthrough.ipynb) in VS Code or Jupyter using the project Python environment with `ipykernel` installed. Run all cells to show the saved experiment and fit the models live in section 7. Use the default Northern Region to include VAR. The live comparison scores every eligible demand model on the same seven days and shows ARCH/GARCH volatility separately. The full six-region experiment in section 8 is optional.

- **Duration:** 10–12 minutes.
- **Step 1 (Dashboard - 3 min):** Walk through historical demand in MU for India and regions, seasonal patterns, and ADF/KPSS stationarity results.
- **Step 2 (Model Comparison - 5 min):** Explain the 70/15/15 chronological protocol, compare classical vs. ML vs. DL models using the RMSE/MAE bar chart and ranking table, and discuss the ARCH/GARCH volatility chart.
- **Step 3 (Future Forecast - 3 min):** Demonstrate the automatically selected best model for each region, the upcoming 7-day predicted demand trajectory, and the day-by-day forecast table.
- **Step 4 (Q&A - 1 min):** Conclude with methodology insights, leak-free design, and academic integrity measures.
