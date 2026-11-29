"""Print the saved validation ranking and held-out errors."""
import math

import pandas as pd

from src.config import RESULTS_DIR
from src.model_selector import ranking
from src.preprocessing import REGIONS


def display(value):
    return f"{value:.2f} MU" if math.isfinite(value) else "unavailable"


if __name__ == "__main__":
    metrics = pd.read_csv(RESULTS_DIR / "metrics.csv").to_dict("records")
    for region in REGIONS:
        print(region)
        for place, row in enumerate(ranking(metrics, region), 1):
            print(f"  {place}. {row['model']}: validation RMSE {display(row['validation_rmse'])}, "
                  f"test RMSE {display(row['test_rmse'])}")
