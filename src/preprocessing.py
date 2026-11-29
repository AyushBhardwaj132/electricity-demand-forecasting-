"""Prepare six published daily EnergyMet series in MU."""
import hashlib
import json

import numpy as np
import pandas as pd

from src.config import PROCESSED_DATA_DIR, RAW_POSOCO_PATH, RESULTS_DIR, POSOCO_URL
from src.data_loader import load_raw_data, validate_data_integrity

REGIONS = {
    "India": "India",
    "NR": "Northern Region",
    "WR": "Western Region",
    "SR": "Southern Region",
    "ER": "Eastern Region",
    "NER": "North-Eastern Region",
}
DEMAND_PATH = PROCESSED_DATA_DIR / "demand.csv"


def align_demand(raw):
    validate_data_integrity(raw)
    if raw["date"].isna().any():
        raise ValueError("Missing dates in source data")
    columns = {f"{region}: EnergyMet": region for region in REGIONS}
    return (raw.set_index("date")[list(columns)].rename(columns=columns)
            .sort_index().asfreq("D"))


def complete_history(demand):
    """Keep the latest common uninterrupted observation block for modeling."""
    incomplete = np.flatnonzero(~np.isfinite(demand.to_numpy()).all(axis=1))
    valid = np.flatnonzero(np.isfinite(demand.to_numpy()).all(axis=1))
    if not len(valid):
        raise ValueError("No date has six finite published observations")
    end = valid[-1] + 1
    gaps = incomplete[incomplete < end]
    start = gaps[-1] + 1 if len(gaps) else 0
    return demand.iloc[start:end].asfreq("D")


def prepare():
    from src.stationarity import describe

    demand = align_demand(load_raw_data(str(RAW_POSOCO_PATH)))
    history = complete_history(demand)
    demand.to_csv(DEMAND_PATH, index_label="date")
    plots = RESULTS_DIR / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    report = {region: describe(demand[region], history[region], plots) for region in REGIONS}
    difference = (demand["India"] - demand[list(REGIONS)[1:]].sum(axis=1, min_count=5)).dropna()
    metadata = {
        "source": POSOCO_URL,
        "sha256": hashlib.sha256(RAW_POSOCO_PATH.read_bytes()).hexdigest(),
        "unit": "MU",
        "model_start": history.index[0].date().isoformat(),
        "model_end": history.index[-1].date().isoformat(),
        "model_days": len(history),
        "national_regional_max_difference_mu": float(difference.abs().max()),
        "national_regional_nonmatching_days_at_1_mu": int((difference.abs() > 1).sum()),
    }
    (RESULTS_DIR / "analysis.json").write_text(json.dumps(
        {"dataset": metadata, "regions": report}, allow_nan=False), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    print(prepare())

