"""Compact recurrent and channel-independent patch Transformer models."""

import numpy as np
import torch
from torch import nn

from src.config import RANDOM_SEED


class PatchTST(nn.Module):
    """Univariate PatchTST with overlapping patches and a direct forecast head."""

    def __init__(self, window, horizon):
        super().__init__()
        self.patch = 6
        self.stride = 4
        count = (window - self.patch) // self.stride + 1
        self.embedding = nn.Linear(self.patch, 12)
        self.position = nn.Parameter(torch.zeros(1, count, 12))
        block = nn.TransformerEncoderLayer(12, 2, 24, dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(block, num_layers=1)
        self.head = nn.Linear(count * 12, horizon)

    def forward(self, x):
        patches = x.squeeze(-1).unfold(1, self.patch, self.stride)
        return self.head(self.encoder(self.embedding(patches) + self.position).flatten(1))


class Recurrent(nn.Module):
    def __init__(self, name, horizon):
        super().__init__()
        layer = nn.LSTM if name == "LSTM" else nn.GRU
        self.recurrent = layer(1, 12, batch_first=True)
        self.head = nn.Linear(12, horizon)

    def forward(self, x):
        sequence, _ = self.recurrent(x)
        return self.head(sequence[:, -1])


def neural_forecast(name, values, horizon, window=30):
    torch.manual_seed(RANDOM_SEED)
    torch.set_num_threads(1)
    cutoff = int(len(values) * 0.9)
    mean = values[:cutoff].mean()
    scale = values[:cutoff].std() or 1
    data = torch.tensor((values - mean) / scale, dtype=torch.float32)
    windows = data.unfold(0, window + horizon, 1)
    x = windows[:, :window].unsqueeze(-1)
    y = windows[:, window:]
    train_end = cutoff - window - horizon + 1
    validation_start = cutoff - window
    if train_end <= 0 or validation_start >= len(x):
        raise ValueError("Insufficient history for chronological neural validation")
    model = PatchTST(window, horizon) if name == "PatchTST" else Recurrent(name, horizon)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    loss = nn.MSELoss()
    curve = []
    best_loss = np.inf
    best_epoch = 0
    for epoch in range(10):
        model.train()
        training_loss = 0
        for start in range(0, train_end, 256):
            stop = min(start + 256, train_end)
            optimizer.zero_grad()
            error = loss(model(x[start:stop]), y[start:stop])
            error.backward()
            optimizer.step()
            training_loss += error.item() * (stop - start)
        model.eval()
        with torch.no_grad():
            validation_loss = loss(model(x[validation_start:]), y[validation_start:]).item()
        if not np.isfinite(validation_loss) or not np.isfinite(training_loss):
            raise ValueError('Neural training produced a nonfinite loss')
        curve.append({"epoch": epoch + 1, "train_mse": training_loss / train_end,
                      "validation_mse": validation_loss})
        if validation_loss < best_loss:
            best_loss, best_epoch = validation_loss, epoch + 1
        if epoch + 1 - best_epoch >= 3:
            break
    # The internal holdout chooses the epoch count. Refit on all data available at the origin.
    torch.manual_seed(RANDOM_SEED)
    mean, scale = values.mean(), values.std() or 1
    data = torch.tensor((values - mean) / scale, dtype=torch.float32)
    windows = data.unfold(0, window + horizon, 1)
    model = PatchTST(window, horizon) if name == "PatchTST" else Recurrent(name, horizon)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    for _ in range(best_epoch):
        for batch in windows.split(256):
            optimizer.zero_grad()
            loss(model(batch[:, :window].unsqueeze(-1)), batch[:, window:]).backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        prediction = model(data[-window:].reshape(1, window, 1)).numpy()[0]
    return prediction * scale + mean, {"learning_curve": curve, "selected_epoch": best_epoch}



