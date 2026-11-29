# TerraWatt viva guide

| Time | Topic | What to show |
| --- | --- | --- |
| 0:00–1:00 | Problem | Seven-day forecasts of daily energy met for India and five grid regions |
| 1:00–2:30 | Dataset | Dashboard, date coverage, explicit gaps, MU, and reported India versus the five-region sum |
| 2:30–4:00 | Classical models | Weekly seasonal naive, first differences, SARIMA and Holt-Winters. Explain why VAR is regional |
| 4:00–5:30 | Advanced models | Show XGBoost lag features, LSTM/GRU direct outputs and the PatchTST patch-to-forecast path |
| 5:30–7:00 | Evaluation | Explain chronological splits, common seven-day origins and validation RMSE selection |
| 7:00–9:00 | Results | Compare India against a region. Toggle validation/test metrics and show observed vs. predicted in one week |
| 9:00–10:30 | Demonstration | Open the future forecast and identify the forecast origin, winner and seven dates |
| 10:30–11:30 | Limitations and questions | Discuss sampled weeks, revised dataset snapshots, lack of weather and the meaning of forecast volatility |

## Viva questions

- **How does XGBoost avoid leakage?** Lagged and rolling inputs come from preceding days. Within a future week the model supplies its own preceding predictions.
- **What does VAR predict?** It predicts a vector of regional daily changes. Cumulative sums plus the last measured levels reconstruct demand.
- **Can you compare GARCH with ARIMA?** The GARCH output estimates dispersion of demand changes. ARIMA forecasts the level of demand. Each output answers a different question.
- **Why might validation and test tell different stories?** The periods include different weeks and demand regimes. Configurations and model selection are frozen before the test period is scored.
- **What do ADF and KPSS test?** ADF uses a unit root null. KPSS uses a stationarity null. Compare the two before and after first differencing.
- **When is the future forecast valid?** Its seven dates begin the day after the latest complete observation in the bundled snapshot.
