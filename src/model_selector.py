"""Select demand models using validation results exclusively."""
import math


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def ranking(rows, region):
    eligible = [row for row in rows if row["region"] == region and row["status"] == "ok"
                and finite(row["validation_rmse"]) and finite(row["validation_mae"])]
    return sorted(eligible, key=lambda row: (
        row["validation_rmse"], row["validation_mae"], row["model"]))
