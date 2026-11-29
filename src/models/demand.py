"""Demand models share a seven-step forecast contract."""
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd

from src.config import DEFAULT_FORECAST_HORIZON as HORIZON
from src.features import xgb_features
from src.models.classical import (
    seasonal_naive_forecast,
    arima_forecast,
    sarima_forecast,
    holt_winters_forecast,
)
from src.models.xgboost_model import xgboost_forecast
from src.models.prophet_model import prophet_forecast
from src.models.var_model import var_forecast
from src.models.neural import neural_forecast

CONFIGS = {
    "Seasonal naive": ({},),
    "ARIMA": ({"order": (1, 1, 1)}, {"order": (2, 1, 2)}),
    "SARIMA": ({"seasonal": (1, 0, 0, 7)}, {"seasonal": (1, 1, 1, 7)}),
    "Holt-Winters": ({"damped": False}, {"damped": True}),
    "XGBoost": ({"depth": 3}, {"depth": 5}),
    "Prophet": ({},),
    "LSTM": ({},),
    "GRU": ({},),
    "PatchTST": ({},),
    "VAR": ({"lags": 2}, {"lags": 7}),
}


def xgb_forecast(series: pd.Series, dates: pd.DatetimeIndex, depth: int) -> np.ndarray:
    return xgboost_forecast(series, max_depth=depth, horizon=len(dates)).to_numpy()


def forecast(name: str, history: pd.DataFrame, region: str, config: Dict[str, Any],
             *, horizon: int = HORIZON) -> Tuple[pd.Series, Dict[str, Any]]:
    dates = pd.date_range(history.index[-1] + pd.DateOffset(days=1), periods=horizon)
    series = history[region]
    details = {}

    if name == "Seasonal naive":
        values = seasonal_naive_forecast(series, horizon)
    elif name == "ARIMA":
        order = config.get("order", (1, 1, 1))
        values = arima_forecast(series, order=order, horizon=horizon)
    elif name == "SARIMA":
        order = config.get("order", (1, 1, 1))
        seasonal = config.get("seasonal", (1, 0, 0, 7))
        values = sarima_forecast(series, order=order, seasonal_order=seasonal, horizon=horizon)
    elif name == "Holt-Winters":
        damped = config.get("damped", False)
        values = holt_winters_forecast(series, damped_trend=damped, horizon=horizon)
    elif name == "XGBoost":
        depth = config.get("depth", 3)
        values = xgboost_forecast(series, max_depth=depth, horizon=horizon)
    elif name == "Prophet":
        values = prophet_forecast(series, horizon=horizon)
    elif name == "VAR":
        lags = config.get("lags", 2)
        values = var_forecast(history, region=region, lags=lags, horizon=horizon)
    elif name in ("LSTM", "GRU", "PatchTST"):
        vals, details = neural_forecast(name, series.to_numpy(), horizon)
        values = pd.Series(vals, index=dates)
    else:
        raise ValueError(f"Unknown model: {name}")

    arr = np.asarray(values, dtype=float)
    if arr.shape != (horizon,) or not np.isfinite(arr).all():
        raise ValueError(f"Invalid {horizon}-day forecast")

    return values, details
