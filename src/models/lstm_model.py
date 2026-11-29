"""Compact Long Short-Term Memory (LSTM) network for electricity demand forecasting."""
from typing import Tuple, Dict, Any
import numpy as np
import torch
from torch import nn

from src.config import DEFAULT_FORECAST_HORIZON as HORIZON


class LSTMModel(nn.Module):
    """Compact LSTM model for 7-day direct demand sequence prediction."""

    def __init__(self, hidden_dim: int = 12, horizon: int = HORIZON):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq, _ = self.lstm(x)
        return self.head(seq[:, -1])


def lstm_forecast(values: np.ndarray, horizon: int = HORIZON, window: int = 30) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Forecasts horizon days ahead using LSTM with internal chronological early stopping."""
    from src.models.neural import neural_forecast
    return neural_forecast("LSTM", values, horizon, window=window)
