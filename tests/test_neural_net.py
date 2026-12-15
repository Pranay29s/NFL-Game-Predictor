"""Checks on the PyTorch neural network and its NumPy export used by the app."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from features import load_dataset, load_team_form, matchup_features
from nn_model import NN_WEIGHTS, NNPredictor

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not NN_WEIGHTS.exists(), reason="run src/train_nn.py first")


def test_numpy_predictor_gives_valid_probabilities():
    nn = NNPredictor.load()
    p = nn.predict_proba(matchup_features("KC", "BUF", load_team_form()))
    assert p.shape == (1,) and 0 < p[0] < 1


def test_neural_net_beats_always_home_baseline():
    results = pd.read_csv(ROOT / "reports" / "test_results.csv").set_index("model")
    assert results.loc["Neural network (PyTorch)", "accuracy"] > results.loc["Baseline: always pick home team", "accuracy"]
    assert results.loc["Neural network (PyTorch)", "roc_auc"] > 0.6


def test_numpy_forward_pass_matches_pytorch():
    torch = pytest.importorskip("torch")
    from train_nn import WinProbabilityNet

    nn_np = NNPredictor.load()
    z = np.load(NN_WEIGHTS)
    model = WinProbabilityNet(len(nn_np.features))
    linears = [m for m in model.net if isinstance(m, torch.nn.Linear)]
    with torch.no_grad():
        for i, layer in enumerate(linears):
            layer.weight.copy_(torch.tensor(z[f"w{i}"]))
            layer.bias.copy_(torch.tensor(z[f"b{i}"]))
    model.eval()

    games = load_dataset().query("played").tail(200)
    X = torch.tensor(nn_np.transform(games), dtype=torch.float32)
    with torch.no_grad():
        expected = torch.sigmoid(model(X)).numpy()
    np.testing.assert_allclose(nn_np.predict_proba(games), expected, atol=1e-5)
