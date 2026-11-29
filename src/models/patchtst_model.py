"""Lightweight PatchTST (Patch Time Series Transformer) for electricity demand forecasting.
Divides univariate demand sequences into patches and applies a channel-independent transformer encoder.
"""
from typing import Tuple, Dict, Any
import numpy as np
import torch
from torch import nn

from src.config import DEFAULT_FORECAST_HORIZON as HORIZON


class PatchTST(nn.Module):
    """Univariate PatchTST with overlapping patches and a direct forecast head."""

    def __init__(self, window: int = 30, horizon: int = HORIZON, patch_len: int = 6, stride: int = 4):
        super().__init__()
        self.patch = patch_len
        self.stride = stride
        count = (window - self.patch) // self.stride + 1
        self.embedding = nn.Linear(self.patch, 12)
        self.position = nn.Parameter(torch.zeros(1, count, 12))
        block = nn.TransformerEncoderLayer(d_model=12, nhead=2, dim_feedforward=24, dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(block, num_layers=1)
        self.head = nn.Linear(count * 12, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        patches = x.squeeze(-1).unfold(1, self.patch, self.stride)
        return self.head(self.encoder(self.embedding(patches) + self.position).flatten(1))


def patchtst_forecast(values: np.ndarray, horizon: int = HORIZON, window: int = 30) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Forecasts horizon days ahead using PatchTST with internal chronological early stopping."""
    from src.models.neural import neural_forecast
    return neural_forecast("PatchTST", values, horizon, window=window)
