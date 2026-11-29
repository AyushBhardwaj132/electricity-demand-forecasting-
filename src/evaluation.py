"""Objective evaluation metrics for electricity demand forecasting models.
Implements MAE, RMSE, MAPE, and WMAPE metrics suitable for academic evaluation.
"""
from typing import Sequence, Union
import numpy as np


def calculate_mae(y_true: Union[Sequence[float], np.ndarray], y_pred: Union[Sequence[float], np.ndarray]) -> float:
    """Mean Absolute Error (MAE): mean(|actual - predicted|)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_t - y_p)))


def calculate_rmse(y_true: Union[Sequence[float], np.ndarray], y_pred: Union[Sequence[float], np.ndarray]) -> float:
    """Root Mean Squared Error (RMSE): sqrt(mean((actual - predicted)^2))."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_t - y_p) ** 2)))


def calculate_mape(
    y_true: Union[Sequence[float], np.ndarray],
    y_pred: Union[Sequence[float], np.ndarray],
    min_threshold: float = 1.0,
) -> float:
    """Mean Absolute Percentage Error (MAPE): mean(|(actual - predicted) / actual|) * 100.
    Safely ignores near-zero actual values below min_threshold to avoid division by zero.
    """
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    nonzero = np.abs(y_t) >= min_threshold
    if not nonzero.any():
        return float("nan")
    return float(np.mean(np.abs((y_t[nonzero] - y_p[nonzero]) / y_t[nonzero])) * 100.0)


def calculate_wmape(y_true: Union[Sequence[float], np.ndarray], y_pred: Union[Sequence[float], np.ndarray]) -> float:
    """Weighted Mean Absolute Percentage Error (WMAPE): sum(|actual - predicted|) / sum(|actual|) * 100."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    denom = float(np.sum(np.abs(y_t)))
    if denom == 0.0:
        return float("nan")
    return float(np.sum(np.abs(y_t - y_p)) / denom * 100.0)
