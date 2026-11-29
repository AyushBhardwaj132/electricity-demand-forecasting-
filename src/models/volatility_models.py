"""Forecast conditional standard deviation of daily demand changes (MU) using ARCH and GARCH.
Important: ARCH/GARCH predict conditional volatility, not demand-level points, and are presented
separately from point-forecasting models.
"""
from typing import List
import numpy as np
import pandas as pd

from src.config import DEFAULT_FORECAST_HORIZON as HORIZON


def volatility_forecast(series: pd.Series, name: str, horizon: int = HORIZON) -> List[float]:
    """Fits ARCH(1) or GARCH(1,1) on daily demand differences and returns 7-day
    conditional standard deviation in MU.
    """
    from arch import arch_model

    diff = series.diff().dropna()
    fit = arch_model(
        diff,
        mean="Constant",
        vol=name,
        p=1,
        q=int(name == "GARCH"),
        rescale=False
    ).fit(disp="off")

    if fit.convergence_flag:
        raise ValueError(f"{name} optimizer did not converge")

    fc = fit.forecast(horizon=horizon, reindex=False)
    variance = fc.variance.iloc[-1].to_numpy()
    if variance.shape != (horizon,) or not np.isfinite(variance).all() or (variance < 0).any():
        raise ValueError("Invalid seven-day conditional variance")

    return np.sqrt(variance).tolist()


def arch_forecast(series: pd.Series, horizon: int = HORIZON) -> List[float]:
    """ARCH(1) conditional standard deviation forecast."""
    return volatility_forecast(series, "ARCH", horizon)


def garch_forecast(series: pd.Series, horizon: int = HORIZON) -> List[float]:
    """GARCH(1,1) conditional standard deviation forecast."""
    return volatility_forecast(series, "GARCH", horizon)
