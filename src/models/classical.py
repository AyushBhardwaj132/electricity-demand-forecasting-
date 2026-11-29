"""Classical time-series forecasting models: Seasonal Naive, ARIMA, SARIMA, Holt-Winters.
All models output a 7-day forecast series.
"""
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd

from src.config import DEFAULT_FORECAST_HORIZON as HORIZON


def seasonal_naive_forecast(series: pd.Series, horizon: int = HORIZON) -> pd.Series:
    """Repeats the last observed week of electricity demand."""
    values = np.resize(series.iloc[-HORIZON:].to_numpy(), horizon)
    dates = pd.date_range(series.index[-1] + pd.DateOffset(days=1), periods=horizon)
    return pd.Series(values, index=dates)


def arima_forecast(series: pd.Series, order: Tuple[int, int, int] = (1, 1, 1), horizon: int = HORIZON) -> pd.Series:
    """ARIMA model with appropriate differencing and parameter estimation."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    scale = series.diff().std() or 1.0
    model = SARIMAX(series / scale, order=order,
                    enforce_stationarity=False, enforce_invertibility=False)
    fitted = model.fit(disp=False, maxiter=100)
    if not fitted.mle_retvals["converged"]:
        fitted = model.fit(start_params=fitted.params, disp=False, maxiter=250)
    if not fitted.mle_retvals["converged"]:
        raise ValueError("ARIMA optimizer did not converge")
    values = fitted.forecast(horizon) * scale
    dates = pd.date_range(series.index[-1] + pd.DateOffset(days=1), periods=horizon)
    return pd.Series(values.to_numpy(), index=dates)


def sarima_forecast(
    series: pd.Series,
    order: Tuple[int, int, int] = (1, 1, 1),
    seasonal_order: Tuple[int, int, int, int] = (1, 0, 0, 7),
    horizon: int = HORIZON
) -> pd.Series:
    """Seasonal ARIMA capturing weekly electricity consumption patterns."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    scale = series.diff().std() or 1.0
    model = SARIMAX(series / scale, order=order, seasonal_order=seasonal_order,
                    enforce_stationarity=False, enforce_invertibility=False)
    fitted = model.fit(disp=False, maxiter=100)
    if not fitted.mle_retvals["converged"]:
        fitted = model.fit(start_params=fitted.params, disp=False, maxiter=250)
    if not fitted.mle_retvals["converged"]:
        raise ValueError("SARIMA optimizer did not converge")
    values = fitted.forecast(horizon) * scale
    dates = pd.date_range(series.index[-1] + pd.DateOffset(days=1), periods=horizon)
    return pd.Series(values.to_numpy(), index=dates)


def holt_winters_forecast(
    series: pd.Series,
    damped_trend: bool = False,
    seasonal_periods: int = 7,
    horizon: int = HORIZON
) -> pd.Series:
    """Holt-Winters Exponential Smoothing with additive level, trend, and weekly seasonality."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    scale = series.abs().mean() or 1.0
    model = ExponentialSmoothing(
        series / scale,
        trend="add",
        seasonal="add",
        seasonal_periods=seasonal_periods,
        damped_trend=damped_trend
    ).fit()
    if not model.mle_retvals.success:
        raise ValueError("Holt-Winters optimizer did not converge")
    values = model.forecast(horizon) * scale
    dates = pd.date_range(series.index[-1] + pd.DateOffset(days=1), periods=horizon)
    return pd.Series(values.to_numpy(), index=dates)
