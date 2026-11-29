"""Descriptive analysis on recorded demand and stationarity on aligned data."""
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss


def tests(series):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InterpolationWarning)
        adf = adfuller(series, autolag="AIC")
        kps = kpss(series, regression="c", nlags="auto")
    return {"adf_statistic": adf[0], "adf_p": adf[1],
            "kpss_statistic": kps[0], "kpss_p": kps[1]}


def describe(series, complete, plots):
    decomposition = STL(complete, period=7, robust=True).fit()
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), layout="constrained")
    axes[0].plot(series, label="Observed", alpha=0.65)
    axes[0].plot(decomposition.trend, label="STL trend")
    axes[0].set(title=f"{series.name} daily energy met", ylabel="MU")
    axes[0].legend()
    weekly = decomposition.seasonal.groupby(complete.index.dayofweek).mean()
    axes[1].bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], weekly)
    axes[1].set(ylabel="Weekly effect (MU)")
    fig.savefig(plots / f"{series.name}_history.png", dpi=130)
    plt.close(fig)
    return {
        "observations": int(series.count()), "missing_days": int(series.isna().sum()),
        "average": series.mean(), "minimum": series.min(), "maximum": series.max(),
        "std": series.std(), "iqr_outliers": int(((series < q1-1.5*iqr) | (series > q3+1.5*iqr)).sum()),
        "trend_change_mu": decomposition.trend.iloc[-1] - decomposition.trend.iloc[0],
        "weekly_effect_mu": weekly.tolist(),
        "levels": tests(complete), "first_difference": tests(complete.diff().dropna()),
    }
