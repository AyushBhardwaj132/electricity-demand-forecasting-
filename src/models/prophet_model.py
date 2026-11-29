"""Prophet forecasting model with trend and weekly/annual seasonality."""
import pandas as pd
import numpy as np

from src.config import DEFAULT_FORECAST_HORIZON as HORIZON


def prophet_forecast(series: pd.Series, horizon: int = HORIZON) -> pd.Series:
    """Fits Prophet with weekly seasonality (and yearly seasonality if >= 730 days)
    and forecasts the next `horizon` days.
    """
    from prophet import Prophet

    dates = pd.date_range(series.index[-1] + pd.DateOffset(days=1), periods=horizon)
    model = Prophet(
        daily_seasonality=False,
        weekly_seasonality=True,
        yearly_seasonality=len(series) >= 730,
        uncertainty_samples=0
    )
    df_train = pd.DataFrame({"ds": series.index, "y": series.to_numpy()})
    model.fit(df_train)
    future_df = pd.DataFrame({"ds": dates})
    forecast_df = model.predict(future_df)
    return pd.Series(forecast_df["yhat"].to_numpy(), index=dates)
