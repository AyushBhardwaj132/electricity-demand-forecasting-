"""Feature engineering for machine learning demand forecasting.
Ensures no future data leakage by strictly shifting inputs and using rolling windows
computed only up to the forecast origin.
"""
import pandas as pd


def xgb_features(series: pd.Series) -> pd.DataFrame:
    """Create lagged, rolling, and calendar features for XGBoost regression.
    
    Features:
    - Lag 1, Lag 7, Lag 14, Lag 30
    - 7-day rolling mean (shifted to prevent leakage)
    - 30-day rolling mean (shifted to prevent leakage)
    - Day of week (0=Monday, 6=Sunday)
    - Month (1-12)
    - Weekend indicator (1 for Saturday/Sunday, 0 otherwise)
    """
    shifted = series.shift()
    return pd.DataFrame({
        "lag_1": series.shift(1),
        "lag_7": series.shift(7),
        "lag_14": series.shift(14),
        "lag_30": series.shift(30),
        "mean_7": shifted.rolling(7).mean(),
        "mean_30": shifted.rolling(30).mean(),
        "weekday": series.index.dayofweek,
        "month": series.index.month,
        "weekend": (series.index.dayofweek >= 5).astype(int),
    }, index=series.index)
