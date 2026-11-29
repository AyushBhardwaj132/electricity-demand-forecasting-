"""XGBoost regression forecasting with leak-free recursive multi-step forecasting."""
from typing import Sequence
import numpy as np
import pandas as pd

from src.config import DEFAULT_FORECAST_HORIZON as HORIZON, RANDOM_SEED
from src.features import xgb_features


def xgboost_forecast(series: pd.Series, max_depth: int = 3, horizon: int = HORIZON) -> pd.Series:
    """Trains an XGBoost regressor on historical lag and rolling features and
    recursively forecasts the next `horizon` days.
    """
    from xgboost import XGBRegressor

    dates = pd.date_range(series.index[-1] + pd.DateOffset(days=1), periods=horizon)
    features = xgb_features(series).dropna()
    model = XGBRegressor(
        max_depth=max_depth,
        n_estimators=200,
        learning_rate=0.05,
        random_state=RANDOM_SEED,
        n_jobs=1
    )
    model.fit(features, series.loc[features.index])

    context = series.tail(30).copy()
    for dt in dates:
        context.loc[dt] = np.nan
        feat = xgb_features(context.iloc[-31:]).iloc[[-1]]
        pred = model.predict(feat)[0]
        context.loc[dt] = pred

    return context.loc[dates]
