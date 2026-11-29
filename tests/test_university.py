import numpy as np
import pandas as pd
import pytest

from src.data_loader import load_raw_data
from src.features import xgb_features as extract_xgb_features
from src.evaluation import calculate_mae, calculate_rmse, calculate_mape, calculate_wmape
from src.forecasting import origins, records_for, scores
from src.model_selector import ranking, finite
from src.models.demand import CONFIGS, forecast, xgb_features
from src.models.volatility import volatility_forecast
from src.models.classical import (
    seasonal_naive_forecast,
    arima_forecast,
    sarima_forecast,
    holt_winters_forecast,
)
from src.models.xgboost_model import xgboost_forecast
from src.models.lstm_model import lstm_forecast
from src.models.gru_model import gru_forecast
from src.models.prophet_model import prophet_forecast
from src.models.patchtst_model import patchtst_forecast
from src.models.var_model import var_forecast
from src.models.volatility_models import arch_forecast, garch_forecast
from src.preprocessing import REGIONS, align_demand, complete_history


def test_published_data_and_alignment():
    raw = load_raw_data()
    demand = align_demand(raw)
    assert list(demand) == list(REGIONS)
    assert len(demand) >= len(raw)
    date = raw.iloc[-1].date
    assert demand.loc[date, "India"] == raw.iloc[-1]["India: EnergyMet"]
    complete = complete_history(demand)
    assert complete.notna().all().all()
    assert complete.index.freqstr == "D"
    with pytest.raises(ValueError, match="Duplicate"):
        align_demand(pd.concat([raw, raw.iloc[:1]]))


def test_gap_is_preserved_and_excluded_from_training():
    days = pd.date_range("2024-01-01", periods=8)
    raw = pd.DataFrame({"date": days, **{f"{code}: EnergyMet": range(1, 9) for code in REGIONS}})
    demand = align_demand(raw.drop(index=2))
    assert demand.iloc[2].isna().all()
    assert complete_history(demand).index[0] == days[3]


def test_features_and_forecast_origin_do_not_leak():
    dates = pd.date_range("2024-01-01", periods=150)
    history = pd.DataFrame({"India": np.arange(150, dtype=float)}, index=dates)
    mutated = history.copy()
    mutated.iloc[100:] = 9999
    before = extract_xgb_features(history.India)
    after = extract_xgb_features(mutated.India)
    pd.testing.assert_frame_equal(before.iloc[:101], after.iloc[:101])
    assert before.iloc[100].lag_14 == 86
    assert before.iloc[100].mean_7 == 96
    for source in [history, mutated]:
        rows, _ = records_for(source, "Seasonal naive", "India", {}, 100, "test")
        assert [row["predicted"] for row in rows] == list(range(93, 100))
        assert rows[-1]["prediction_date"] == dates[106].date().isoformat()


def test_splits_are_chronological():
    split = origins(1000)
    assert split["validation"][0] >= 700
    assert split["validation"][-1] + 7 <= 850
    assert split["test"][0] >= 850
    for starts in split.values():
        assert np.all(np.diff(starts) >= 7)


def test_evaluation_metrics_module():
    y_true = np.array([100.0, 200.0, 300.0])
    y_pred = np.array([110.0, 190.0, 300.0])
    assert calculate_mae(y_true, y_pred) == pytest.approx(20.0 / 3.0)
    assert calculate_rmse(y_true, y_pred) == pytest.approx(np.sqrt(200.0 / 3.0))
    assert calculate_mape(y_true, y_pred) == pytest.approx((10.0 + 5.0) / 3.0)
    assert calculate_wmape(y_true, y_pred) == pytest.approx((20.0 / 600.0) * 100.0)


def test_metrics_and_validation_only_ranking():
    measured = scores([{"actual": 0, "predicted": 2}, {"actual": 10, "predicted": 6}])
    assert measured == {"mae": 3, "rmse": pytest.approx(np.sqrt(10)), "mape": 40}
    rows = [
        dict(region="NR", model=model, status=status, validation_rmse=rmse, validation_mae=mae, test_rmse=test)
        for model, status, rmse, mae, test in [
            ("a", "ok", 2, 1, 100), ("b", "ok", 2, 2, 1), ("c", "failed", None, None, None)]]
    assert [row["model"] for row in ranking(rows, "NR")] == ["a", "b"]


def test_modular_model_functions_and_shapes():
    history = complete_history(align_demand(load_raw_data())).tail(350)
    series = history["NR"]

    # 1. Seasonal Naive
    fc_sn = seasonal_naive_forecast(series, horizon=7)
    assert len(fc_sn) == 7 and np.isfinite(fc_sn).all()

    # 2. XGBoost modular
    fc_xgb = xgboost_forecast(series, max_depth=3, horizon=7)
    assert len(fc_xgb) == 7 and np.isfinite(fc_xgb).all()

    # 3. Holt-Winters modular
    fc_hw = holt_winters_forecast(series, damped_trend=False, horizon=7)
    assert len(fc_hw) == 7 and np.isfinite(fc_hw).all()

    # 4. VAR modular
    fc_var = var_forecast(history, region="NR", lags=2, horizon=7)
    assert len(fc_var) == 7 and np.isfinite(fc_var).all()

    # 5. Volatility modular
    arch_vals = arch_forecast(series, horizon=7)
    garch_vals = garch_forecast(series, horizon=7)
    assert len(arch_vals) == 7 and all(v >= 0 for v in arch_vals)
    assert len(garch_vals) == 7 and all(v >= 0 for v in garch_vals)


@pytest.mark.parametrize("model", CONFIGS)
def test_prediction_shapes(model):
    history = complete_history(align_demand(load_raw_data())).tail(350)
    values, _ = forecast(model, history, "NR", CONFIGS[model][0])
    assert len(values) == 7
    assert np.isfinite(values).all()
    assert values.index[0] == history.index[-1] + pd.DateOffset(days=1)


@pytest.mark.parametrize("model", ["ARCH", "GARCH"])
def test_volatility_shapes(model):
    history = complete_history(align_demand(load_raw_data())).NR
    values = volatility_forecast(history, model)
    assert len(values) == 7
    assert all(np.isfinite(value) and value >= 0 for value in values)


def test_xgboost_uses_only_values_available_at_origin():
    history = complete_history(align_demand(load_raw_data())).tail(350)
    altered = history.copy()
    altered.iloc[330:] *= 10
    config = CONFIGS["XGBoost"][0]
    original, _ = records_for(history, "XGBoost", "NR", config, 330, "test")
    changed, _ = records_for(altered, "XGBoost", "NR", config, 330, "test")
    assert [row["predicted"] for row in original] == [row["predicted"] for row in changed]
    assert [row["actual"] for row in original] != [row["actual"] for row in changed]
