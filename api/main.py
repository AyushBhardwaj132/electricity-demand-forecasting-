"""Read-only API for the TerraWatt university dashboard."""
from datetime import date, timedelta
from functools import lru_cache
import json
from pathlib import Path
from threading import Lock

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.config import BASE_DIR, DEFAULT_FORECAST_HORIZON, RESULTS_DIR
from src.model_selector import finite, ranking
from src.preprocessing import DEMAND_PATH, REGIONS, complete_history

calendar_forecast_lock = Lock()

app = FastAPI(title="TerraWatt")
app.add_middleware(CORSMiddleware, allow_origins=[
    "http://localhost:5173", "http://127.0.0.1:5173",
], allow_methods=["GET"])


def region_id(region):
    for code in REGIONS:
        if code.casefold() == region.casefold():
            return code
    raise HTTPException(404, "Unknown region")


def read_json(path):
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Expected a JSON object")
        return payload
    except (OSError, ValueError) as exc:
        raise HTTPException(503, f"{path.name} is unavailable. Run the offline pipeline.") from exc


def read_csv(path, **kwargs):
    try:
        return pd.read_csv(path, **kwargs)
    except (OSError, ValueError) as exc:
        raise HTTPException(503, f"{path.name} is unavailable. Run the offline pipeline.") from exc


def records(frame):
    return json.loads(frame.to_json(orient="records", double_precision=15))


@app.get("/api/regions")
def regions():
    return [{"id": code, "name": name} for code, name in REGIONS.items()]


@app.get("/api/history/{region}")
def history(region: str):
    code = region_id(region)
    frame = read_csv(DEMAND_PATH, usecols=["date", code]).rename(columns={code: "demand"})
    return {"region": code, "unit": "MU", "history": records(frame)}


@app.get("/api/analysis/{region}")
def analysis(region: str):
    code = region_id(region)
    saved = read_json(RESULTS_DIR / "analysis.json")
    try:
        return {"region": code, "dataset": saved["dataset"], **saved["regions"][code]}
    except (KeyError, TypeError) as exc:
        raise HTTPException(503, "Historical analysis is incomplete. Run data preparation.") from exc


@app.get("/api/models/{region}")
def models(region: str):
    code = region_id(region)
    metrics_frame = read_csv(RESULTS_DIR / "metrics.csv")
    predictions_frame = read_csv(RESULTS_DIR / "predictions.csv")
    metric_columns = {"region", "model", "status", "validation_rmse", "validation_mae"}
    if not metric_columns.issubset(metrics_frame) or not {"region", "split"}.issubset(predictions_frame):
        raise HTTPException(503, "Model comparison results are incomplete. Run the offline pipeline.")
    metrics = records(metrics_frame.query("region == @code"))
    predictions = records(predictions_frame.query("region == @code and split != 'future'"))
    selected = read_json(RESULTS_DIR / "best_models.json").get(code)
    volatility = read_json(RESULTS_DIR / "volatility.json").get(code, {})
    return {"region": code, "ranking": ranking(metrics, code), "selected": selected,
            "unavailable": [row for row in metrics if row["status"] != "ok"],
            "predictions": predictions, "volatility": volatility}


@lru_cache(maxsize=12)
def calendar_points(code, model, configuration, today, demand_path, data_version):
    from src.models.demand import forecast as predict

    demand = read_csv(demand_path, index_col="date", parse_dates=True)
    history = complete_history(demand.loc[:today.isoformat()])
    origin = history.index[-1].date()
    gap = (today - origin).days
    values, _ = predict(model, history, code, json.loads(configuration),
                        horizon=gap + DEFAULT_FORECAST_HORIZON)
    return [
        {"region": code, "model": model, "forecast_origin": origin.isoformat(),
         "prediction_date": target.date().isoformat(), "predicted": float(value)}
        for target, value in values.iloc[gap:].items()
    ]


@app.get("/api/forecast/{region}")
def forecast(region: str, from_today: bool = False):
    code = region_id(region)
    selected = read_json(RESULTS_DIR / "best_models.json").get(code)
    if not isinstance(selected, dict) or not isinstance(selected.get("model_artifact_path"), str):
        raise HTTPException(503, "Seven-day forecast unavailable for this region")
    relative = Path(selected["model_artifact_path"])
    if relative != Path("saved_models") / f"{code}_forecast.json":
        raise HTTPException(503, "Forecast artifact reference is invalid")
    artifact = read_json(BASE_DIR / relative)
    points = artifact.get("forecast", [])
    try:
        origin = date.fromisoformat(points[0]["forecast_origin"])
        valid = (len(points) == DEFAULT_FORECAST_HORIZON and artifact["model"] == selected["selected_model"]
                 and all(point["region"] == code and point["model"] == artifact["model"]
                         and point["forecast_origin"] == origin.isoformat()
                         and date.fromisoformat(point["prediction_date"]) == origin + timedelta(days=step)
                         and finite(point["predicted"])
                         for step, point in enumerate(points, 1)))
    except (KeyError, IndexError, TypeError, ValueError):
        valid = False
    if not valid:
        raise HTTPException(503, "Forecast artifact is incomplete or inconsistent")
    if from_today:
        today = pd.Timestamp.now(tz="Asia/Kolkata").date()
        if today != origin:
            try:
                with calendar_forecast_lock:
                    points = calendar_points(
                        code, artifact["model"], json.dumps(artifact["configuration"], sort_keys=True),
                        today, DEMAND_PATH, DEMAND_PATH.stat().st_mtime_ns,
                    )
            except (OSError, ValueError, KeyError, RuntimeError, ImportError) as exc:
                raise HTTPException(503, f"Calendar forecast unavailable for {code}: {exc}") from exc
        return {"region": code, "unit": "MU", "selected": selected, "forecast": points,
                "as_of": today.isoformat()}
    return {"region": code, "unit": "MU", "selected": selected, "forecast": points}



