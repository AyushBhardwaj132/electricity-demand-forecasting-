"""Vector Autoregression (VAR) for joint multi-regional electricity demand forecasting."""
import pandas as pd
import numpy as np

from src.config import DEFAULT_FORECAST_HORIZON as HORIZON


def var_forecast(history: pd.DataFrame, region: str, lags: int = 2, horizon: int = HORIZON) -> pd.Series:
    """Jointly predicts changes across the five regional series (NR, WR, SR, ER, NER),
    then reconstructs demand levels for the target region.
    """
    from statsmodels.tsa.api import VAR

    regional = history.drop(columns="India", errors="ignore")
    if region not in regional.columns:
        raise ValueError(f"VAR is only eligible for regional series ({list(regional.columns)}), not '{region}'")

    diff = regional.diff().dropna()
    model = VAR(diff).fit(lags)
    deltas = model.forecast(diff.to_numpy()[-model.k_ar:], horizon)
    levels = deltas.cumsum(axis=0) + regional.iloc[-1].to_numpy()
    col_idx = regional.columns.get_loc(region)
    values = levels[:, col_idx]

    dates = pd.date_range(history.index[-1] + pd.DateOffset(days=1), periods=horizon)
    return pd.Series(values, index=dates)
