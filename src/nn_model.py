"""Run the PyTorch-trained neural network with NumPy only.

train_nn.py exports the network's weights and its preprocessing (medians,
means, standard deviations) to models/nn_weights.npz. This module replays the
forward pass, so the web app can use the network without installing PyTorch.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NN_WEIGHTS = ROOT / "models" / "nn_weights.npz"


class NNPredictor:
    def __init__(self, features, medians, means, stds, layers):
        self.features = list(features)
        self.medians, self.means, self.stds = medians, means, stds
        self.layers = layers  # list of (weight, bias), weight shaped (out, in) like torch

    @classmethod
    def load(cls, path: Path = NN_WEIGHTS) -> "NNPredictor":
        z = np.load(path, allow_pickle=False)
        n_layers = int(z["n_layers"])
        layers = [(z[f"w{i}"], z[f"b{i}"]) for i in range(n_layers)]
        return cls(z["features"].tolist(), z["medians"], z["means"], z["stds"], layers)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.features].to_numpy(dtype=np.float64)
        X = np.where(np.isnan(X), self.medians, X)
        return (X - self.means) / self.stds

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Probability that the home team wins, one value per row."""
        h = self.transform(df)
        for i, (w, b) in enumerate(self.layers):
            h = h @ w.T + b
            if i < len(self.layers) - 1:
                h = np.maximum(h, 0.0)  # ReLU
        return 1.0 / (1.0 + np.exp(-h[:, 0]))
