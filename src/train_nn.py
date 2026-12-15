"""Train a PyTorch neural network on the same features and test games as the
RandomForest, and add it to the reports for comparison.

Split (same seasons as train.py):
    train      2000 - 2018
    validation 2019 - 2021  (early stopping picks the number of epochs)
    test       2022 onward

The final network is then refit on every completed game for the chosen number
of epochs and exported to models/nn_weights.npz for the web app.

Usage:
    python src/train.py        # run first: writes the RandomForest reports
    python src/train_nn.py
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from torch import nn

from features import ROOT, numeric_feature_columns
from nn_model import NN_WEIGHTS, NNPredictor
from train import REPORTS, evaluate, load_training_games

HIDDEN = (32, 16)


class WinProbabilityNet(nn.Module):
    """Small feed-forward network: features -> 32 -> 16 -> 1 (logit of home win)."""

    def __init__(self, n_features: int, hidden=HIDDEN, dropout: float = 0.3):
        super().__init__()
        layers, prev = [], n_features
        for size in hidden:
            layers += [nn.Linear(prev, size), nn.ReLU(), nn.Dropout(dropout)]
            prev = size
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class Preprocessor:
    """Median imputation and standardization, fitted on training rows only."""

    def fit(self, X: np.ndarray) -> "Preprocessor":
        self.medians = np.nanmedian(X, axis=0)
        filled = np.where(np.isnan(X), self.medians, X)
        self.means = filled.mean(axis=0)
        self.stds = filled.std(axis=0)
        self.stds[self.stds == 0] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.where(np.isnan(X), self.medians, X) - self.means) / self.stds


def to_tensor(a) -> torch.Tensor:
    return torch.tensor(np.asarray(a), dtype=torch.float32)


def train_network(X, y, epochs, X_val=None, y_val=None, lr=1e-3, weight_decay=1e-3,
                  batch_size=128, patience=20, seed=42):
    """Train with Adam and binary cross-entropy. With validation data, stop when the
    validation loss has not improved for `patience` epochs and keep the best weights."""
    torch.manual_seed(seed)
    model = WinProbabilityNet(X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    Xt, yt = to_tensor(X), to_tensor(y)
    gen = torch.Generator().manual_seed(seed)

    best = {"loss": float("inf"), "epoch": epochs, "state": None}
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(Xt), generator=gen).split(batch_size):
            opt.zero_grad()
            loss_fn(model(Xt[idx]), yt[idx]).backward()
            opt.step()
        if X_val is not None:
            model.eval()
            with torch.no_grad():
                val_loss = loss_fn(model(to_tensor(X_val)), to_tensor(y_val)).item()
            history.append(round(val_loss, 5))
            if val_loss < best["loss"] - 1e-5:
                best = {"loss": val_loss, "epoch": epoch,
                        "state": {k: v.clone() for k, v in model.state_dict().items()}}
            elif epoch - best["epoch"] >= patience:
                break
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    model.eval()
    return model, best["epoch"], history


def predict(model: nn.Module, X: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return torch.sigmoid(model(to_tensor(X))).numpy()


def export(model: nn.Module, prep: Preprocessor, features: list[str]) -> None:
    linears = [m for m in model.net if isinstance(m, nn.Linear)]
    arrays = {f"w{i}": m.weight.detach().numpy().astype(np.float64) for i, m in enumerate(linears)}
    arrays |= {f"b{i}": m.bias.detach().numpy().astype(np.float64) for i, m in enumerate(linears)}
    NN_WEIGHTS.parent.mkdir(exist_ok=True)
    np.savez(NN_WEIGHTS, features=np.array(features), medians=prep.medians, means=prep.means,
             stds=prep.stds, n_layers=len(linears), **arrays)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-start", type=int, default=2022)
    parser.add_argument("--val-seasons", type=int, default=3)
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(1)  # keeps results reproducible run to run

    features = numeric_feature_columns()
    games = load_training_games()
    val_start = args.test_start - args.val_seasons
    train = games[games["season"] < val_start]
    val = games[(games["season"] >= val_start) & (games["season"] < args.test_start)]
    test = games[games["season"] >= args.test_start]
    print(f"Train {len(train)} | validation {len(val)} | test {len(test)} games")

    prep = Preprocessor().fit(train[features].to_numpy(float))
    X = lambda df: prep.transform(df[features].to_numpy(float))  # noqa: E731
    y = lambda df: df["home_win"].to_numpy(float)  # noqa: E731

    model, best_epoch, history = train_network(
        X(train), y(train), args.max_epochs, X(val), y(val), seed=args.seed
    )
    print(f"Early stopping chose {best_epoch} epochs (validation log loss {min(history):.4f})")
    test_proba = predict(model, X(test))
    result = evaluate("Neural network (PyTorch)", y(test).astype(int), test_proba)
    print("Test-set result:", result)

    # Add the network to the reports written by train.py.
    results_path = REPORTS / "test_results.csv"
    results = pd.read_csv(results_path) if results_path.exists() else pd.DataFrame()
    if not results.empty:
        results = results[results["model"] != result["model"]]
    pd.concat([results, pd.DataFrame([result])], ignore_index=True).to_csv(results_path, index=False)

    preds_path = REPORTS / "test_predictions.csv"
    if preds_path.exists():
        preds = pd.read_csv(preds_path).drop(columns=["nn_home_win_prob"], errors="ignore")
        nn_preds = pd.DataFrame({"game_id": test["game_id"].values, "nn_home_win_prob": test_proba.round(4)})
        preds.merge(nn_preds, on="game_id", how="left").to_csv(preds_path, index=False)

    # Final network: all completed games, the epoch count chosen above.
    prep = Preprocessor().fit(games[features].to_numpy(float))
    final, _, _ = train_network(X(games), y(games), best_epoch, seed=args.seed)
    export(final, prep, features)

    # The NumPy copy used by the app must match PyTorch.
    check = NNPredictor.load().predict_proba(test)
    assert np.allclose(check, predict(final, X(test)), atol=1e-5), "NumPy export does not match PyTorch"

    (REPORTS / "nn_training.json").write_text(json.dumps({
        "architecture": f"{len(features)} -> {' -> '.join(map(str, HIDDEN))} -> 1",
        "best_epoch": best_epoch,
        "validation_seasons": f"{val_start}-{args.test_start - 1}",
        "validation_loss_by_epoch": history,
    }, indent=2))
    print(f"Saved {NN_WEIGHTS.relative_to(ROOT)} and updated reports/")


if __name__ == "__main__":
    main()
