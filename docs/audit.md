# Repository audit

| Area | Finding | University workflow |
| --- | --- | --- |
| Data | The raw CSV contains published national and five regional EnergyMet columns. The old loader includes interpolation and state-level corrections. | Keep the snapshot and date parser. Use explicit missing days, no imputation and a shared uninterrupted modeling block. |
| Forecasting | The milestone script included ARIMA, SARIMA, Holt-Winters, Prophet and differenced VAR, with a 30-day national benchmark. The scoped XGBoost, LSTM, GRU, PatchTST, ARCH and GARCH implementations were absent. | Reuse the classical and VAR approaches in a seven-day forecast interface. Add the missing models and a seasonal-naive baseline. |
| Results | Existing evaluation CSVs, JSON and figures used different targets, horizons or reconciliation. The model artifacts directory had no trained models. | Generate independent run artifacts and plots using a single chronological protocol. |
| Backend | FastAPI loaded reconciliation artifacts and exposed scheduling, ingestion and WebSockets. | Replace the active API with five offline-result endpoints. |
| Frontend | React, Vite and Chart.js supported six pages including telemetry and scheduling. | Retain the stack and the home, evaluation and forecast page boundaries. Remove grid operations from navigation and requests. |
| Dependencies/tests | The requirements omitted several forecast libraries. Existing tests also covered historic reconciliation routes. | Declare the active dependencies, isolate legacy tests, and test the six-series application. |

The `university-simplified` branch contains the active project. The `university-simplified.zip` backup preserves the original source and data.

The archived grid-operations code, Docker files, old grid views, and legacy tests were removed from the working tree. Their tracked versions remain available in Git history.

## Current checkout

The university workflow is already present in this source snapshot. Its active paths are `scripts/prepare_data.py`, `scripts/train_models.py`, `src/preprocessing.py`, `src/stationarity.py`, `src/forecasting.py`, `src/model_selector.py`, `src/models/`, `api/main.py` and `frontend/src/`. The six published series share a continuous modeling window from June 11, 2019 through November 16, 2026. The national and five-region totals differ by more than 1 MU on 32 observed dates, so the published national series is modeled independently.

Follow-up verification checks artifact provenance and validation rankings, handles incomplete saved API inputs, exposes the weekly seasonal effect and forecast-origin selection in the frontend, and adds regression coverage for the results served by the API.
