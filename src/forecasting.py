"""Train and evaluate shared seven-day forecasting experiments offline."""
import argparse
import hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import os
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd

from src.config import BASE_DIR, RESULTS_DIR
from src.evaluate import calculate_mae, calculate_rmse
from src.model_selector import ranking
from src.models.demand import CONFIGS, HORIZON, forecast
from src.models.volatility import volatility_forecast
from src.preprocessing import DEMAND_PATH, REGIONS, complete_history, prepare


def origins(length):
    """Up to four evenly spaced, nonoverlapping evaluation weeks per split."""
    train_end, validation_end = int(length * 0.70), int(length * 0.85)
    if train_end < 100 or length - validation_end < HORIZON or validation_end - train_end < HORIZON:
        raise ValueError("Insufficient contiguous data for chronological evaluation")

    def sample(start, end):
        candidates = np.arange(start, end - HORIZON + 1, HORIZON)
        return candidates[np.linspace(0, len(candidates)-1, min(4, len(candidates)), dtype=int)]
    return {"validation": sample(train_end, validation_end),
            "test": sample(validation_end, length)}


def scores(records):
    actual = np.array([row["actual"] for row in records])
    predicted = np.array([row["predicted"] for row in records])
    nonzero = actual != 0
    mape = float(np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero]).mean() * 100) if nonzero.any() else None
    return {"mae": calculate_mae(actual, predicted),
            "rmse": calculate_rmse(actual, predicted),
            "mape": mape}


def records_for(history, model, region, config, start, split):
    predicted, details = forecast(model, history.iloc[:start], region, config)
    actual = history[region].reindex(predicted.index) if split != "future" else None
    return [
        {"region": region, "model": model, "forecast_origin": history.index[start-1].date().isoformat(),
         "prediction_date": date.date().isoformat(), "actual": None if actual is None else float(actual.loc[date]),
         "predicted": float(value), "split": split}
        for date, value in predicted.items()
    ], details


def evaluate(history, model, region, config, starts, split):
    records, details = [], []
    for start in starts:
        rows, diagnostics = records_for(history, model, region, config, start, split)
        records.extend(rows)
        if diagnostics:
            details.append({"origin": rows[0]["forecast_origin"], **diagnostics})
    return records, scores(records), details


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def plots_for(region, records, winner):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    points = pd.DataFrame(records)
    test = points[(points.model == winner) & (points.split == "test")]
    future = points[points.split == "future"]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), layout="constrained")
    for _, week in test.groupby("forecast_origin"):
        dates = pd.to_datetime(week.prediction_date)
        axes[0].plot(dates, week.actual, color="black")
        axes[0].plot(dates, week.predicted, color="teal")
    axes[0].set(title=f"{region} {winner} test weeks (black: actual, teal: forecast)", ylabel="MU")
    axes[1].plot(pd.to_datetime(future.prediction_date), future.predicted, marker="o")
    axes[1].set(title="Seven days after the last observation", ylabel="MU")
    fig.savefig(RESULTS_DIR / "plots" / f"{region}_forecast.png", dpi=130)
    plt.close(fig)


def train_region(region, history, splits, metadata):
    predictions, winners, volatility, diagnostics = [], {}, {}, {}
    artifacts = BASE_DIR / "saved_models"
    region_rows, configs = [], {}
    diagnostics[region] = {}
    for model, candidates in CONFIGS.items():
        row = {"region": region, "model": model, "horizon": HORIZON,
               **{f"{split}_{metric}": None for split in splits for metric in ("mae", "rmse", "mape")},
               "status": "ineligible", "message": None, "configuration": None}
        region_rows.append(row)
        if model == "VAR" and region == "India":
            row["message"] = "VAR targets the five published regional series"
            continue
        print(f"{region} | {model}", flush=True)
        trials, failures = [], []
        for config in candidates:
            try:
                records, measured, curve = evaluate(
                    history, model, region, config, splits["validation"], "validation")
                trials.append((measured, config, records, curve))
            except Exception as exc:
                failures.append(f"{config}: {exc}")
                print(f"  Validation failure: {failures[-1]}", flush=True)
        row["message"] = " | ".join(failures) or None
        if not trials:
            row["status"] = "failed"
            continue
        measured, config, records, curve = min(
            trials, key=lambda trial: (trial[0]["rmse"], trial[0]["mae"]))
        row.update(status="ok", configuration=json.dumps(config), **{f"validation_{k}": v for k, v in measured.items()})
        configs[model] = config
        predictions.extend(records)
        if curve:
            diagnostics[region][model] = {"validation": curve}
    ordered = ranking(region_rows, region)
    if ordered:
        winner = ordered[0]["model"]
        for place, row in enumerate(ordered, 1):
            row['validation_rank'] = place
            model = row["model"]
            try:
                records, measured, curve = evaluate(
                    history, model, region, configs[model], splits["test"], "test")
                row.update({f"test_{k}": v for k, v in measured.items()})
                predictions.extend(records)
                if curve:
                    diagnostics[region][model]["test"] = curve
            except Exception as exc:
                row["message"] = f"{row['message'] or ''} Test failure: {exc}".strip()
                print(f"  {region} {model} {row['message']}", flush=True)
        record = {"region": region, "selected_model": winner, "selection_metric": "validation_rmse",
                  "validation_score": ordered[0]["validation_rmse"], "final_test_score": ordered[0]["test_rmse"],
                  "training_date": datetime.now(timezone.utc).isoformat(), "forecast_horizon": HORIZON,
                  "model_artifact_path": None}
        winners[region] = record
        try:
            future, details = records_for(history, winner, region, configs[winner], len(history), "future")
        except Exception as exc:
            record["forecast_error"] = str(exc)
            print(f"  {region} {winner} future failure: {exc}", flush=True)
        else:
            path = artifacts / f"{region}_forecast.json"
            write_json(path, {"dataset": metadata, "model": winner, "configuration": configs[winner],
                              "forecast": future, "diagnostics": details})
            record["model_artifact_path"] = path.relative_to(BASE_DIR).as_posix()
            predictions.extend(future)
            plots_for(region, [point for point in predictions if point["region"] == region], winner)

    volatility[region] = {}
    for name in ("ARCH", "GARCH"):
        try:
            values = volatility_forecast(history[region], name)
            volatility[region][name] = {"status": "ok", "conditional_std_mu": values}
        except Exception as exc:
            print(f"  {region} {name} failure: {exc}", flush=True)
            volatility[region][name] = {"status": "failed", "message": str(exc)}
    return region_rows, predictions, winners, volatility, diagnostics


def train_or_resume(region, history, splits, metadata, checkpoint):
    path = checkpoint / f"{region}.json"
    if path.exists():
        print(f"{region} | using completed checkpoint", flush=True)
        return json.loads(path.read_text(encoding="utf-8"))
    output = train_region(region, history, splits, metadata)
    temporary = path.with_suffix(".tmp")
    write_json(temporary, output)
    temporary.replace(path)
    return output


def train(workers=1):
    metadata = prepare()
    history = complete_history(pd.read_csv(DEMAND_PATH, index_col="date", parse_dates=True))
    digest = hashlib.sha256(metadata["sha256"].encode())
    for path in (Path(__file__), *sorted((Path(__file__).parent / "models").glob("*.py"))):
        digest.update(path.read_bytes())
    checkpoint = RESULTS_DIR / ".checkpoints" / digest.hexdigest()
    checkpoint.mkdir(parents=True, exist_ok=True)
    fit = partial(train_or_resume, history=history, splits=origins(len(history)),
                  metadata=metadata, checkpoint=checkpoint)
    (BASE_DIR / "saved_models").mkdir(exist_ok=True)
    metrics, predictions, winners, volatility, diagnostics = [], [], {}, {}, {}
    if workers > 1:
        for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[variable] = "1"
        with ProcessPoolExecutor(max_workers=workers) as pool:
            outputs = list(pool.map(fit, REGIONS))
    else:
        outputs = list(map(fit, REGIONS))
    for rows, points, selected, uncertainty, curves in outputs:
        metrics.extend(rows)
        predictions.extend(points)
        winners.update(selected)
        volatility.update(uncertainty)
        diagnostics.update(curves)
    pd.DataFrame(metrics).to_csv(RESULTS_DIR / "metrics.csv", index=False)
    pd.DataFrame(predictions, columns=["region", "model", "forecast_origin", "prediction_date",
                                     "actual", "predicted", "split"]).to_csv(RESULTS_DIR / "predictions.csv", index=False)
    write_json(RESULTS_DIR / "volatility.json", volatility)
    write_json(RESULTS_DIR / "learning_curves.json", diagnostics)
    write_json(RESULTS_DIR / "best_models.json", winners)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    train(parser.parse_args().workers)





