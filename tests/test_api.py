"""API contract with isolated fixtures and real saved-result checks."""
import json

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from api import main
from src.forecasting import scores
from src.preprocessing import REGIONS

client = TestClient(main.app)


def test_regions_and_invalid_region():
    assert [row["id"] for row in client.get("/api/regions").json()] == list(REGIONS)
    for route in ("history", "models", "forecast", "analysis"):
        assert client.get(f"/api/{route}/invalid").status_code == 404


def test_saved_results(monkeypatch, tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    monkeypatch.setattr(main, "RESULTS_DIR", results)
    monkeypatch.setattr(main, "BASE_DIR", tmp_path)
    demand = tmp_path / "demand.csv"
    monkeypatch.setattr(main, "DEMAND_PATH", demand)
    pd.DataFrame({"date": ["2024-01-01", "2024-01-02"], "NR": [123, None]}).to_csv(demand, index=False)
    assert client.get("/api/history/nr").json()["history"][1]["demand"] is None
    assert client.get("/api/analysis/NR").status_code == 503
    (results / "analysis.json").write_text(json.dumps({"dataset": {"unit": "MU"}, "regions": {"NR": {"observations": 1}}}))
    assert client.get("/api/analysis/NR").json()["observations"] == 1
    pd.DataFrame([{"region": "NR", "model": "Seasonal naive", "status": "ok",
                   "validation_rmse": 1, "validation_mae": 1}]).to_csv(results / "metrics.csv", index=False)
    pd.DataFrame([{"region": "NR", "split": "test"}]).to_csv(results / "predictions.csv", index=False)
    selection = {"selected_model": "Seasonal naive", "model_artifact_path": "saved_models/NR_forecast.json"}
    (results / "best_models.json").write_text(json.dumps({"NR": selection}))
    (results / "volatility.json").write_text("{}")
    assert client.get("/api/models/NR").json()["ranking"][0]["model"] == selection["selected_model"]
    assert client.get("/api/forecast/NR").status_code == 503
    artifact = tmp_path / selection["model_artifact_path"]
    artifact.parent.mkdir()
    artifact.write_text(json.dumps({"model": selection["selected_model"], "forecast": [
        {"region": "NR", "model": selection["selected_model"], "forecast_origin": "2024-01-01", "prediction_date": f"2024-01-{day:02}", "predicted": 123}
        for day in range(2, 9)]}))
    assert len(client.get("/api/forecast/NR").json()["forecast"]) == 7

    artifact.write_text("[]")
    assert client.get("/api/forecast/NR").status_code == 503
    (results / "best_models.json").write_text('{"NR": {"selected_model": "Seasonal naive"}}')
    assert client.get("/api/forecast/NR").status_code == 503
    (results / "analysis.json").write_text("{}")
    assert client.get("/api/analysis/NR").status_code == 503
    (results / "metrics.csv").write_text("region,model\nNR,Seasonal naive\n")
    assert client.get("/api/models/NR").status_code == 503


@pytest.mark.parametrize("region", REGIONS)
def test_bundled_experiment(region):
    payloads = {}
    for endpoint in ("history", "analysis", "models", "forecast"):
        response = client.get(f"/api/{endpoint}/{region}")
        assert response.status_code == 200
        payloads[endpoint] = response.json()

    analysis = payloads["analysis"]
    comparison = payloads["models"]
    forecast = payloads["forecast"]
    assert payloads["history"]["history"][-1]["date"] >= analysis["dataset"]["model_end"]
    assert comparison["selected"] == forecast["selected"]
    assert comparison["ranking"][0]["model"] == forecast["selected"]["selected_model"]
    assert forecast["forecast"][0]["forecast_origin"] == analysis["dataset"]["model_end"]
    assert len(forecast["forecast"]) == 7
    for split in ("validation", "test"):
        origins = {}
        for point in comparison["predictions"]:
            if point["split"] == split:
                origins.setdefault(point["model"], []).append(
                    (point["forecast_origin"], point["prediction_date"], point["actual"]))
        assert origins
        reference = sorted(origins["Seasonal naive"])
        assert all(sorted(points) == reference for points in origins.values())
        for row in comparison["ranking"]:
            points = [point for point in comparison["predictions"]
                      if point["model"] == row["model"] and point["split"] == split]
            if points:
                for metric, value in scores(points).items():
                    assert row[f"{split}_{metric}"] == pytest.approx(value)

