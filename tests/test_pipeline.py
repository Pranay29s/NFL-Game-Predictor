"""End-to-end checks: train a small model, predict, and load the web app.
These run after `python src/train.py`, which creates the model file."""
from pathlib import Path

import joblib
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "rf_home_win.joblib"
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="run src/train.py first")


def test_model_beats_always_home_baseline():
    results = pd.read_csv(ROOT / "reports" / "test_results.csv").set_index("model")
    tuned = results.loc["RandomForest (tuned)"]
    baseline = results.loc["Baseline: always pick home team"]
    assert tuned["accuracy"] > baseline["accuracy"]
    assert tuned["roc_auc"] > 0.6


def test_model_predicts_probabilities():
    from features import current_team_form, matchup_features

    bundle = joblib.load(MODEL)
    X = matchup_features("KC", "BUF", current_team_form())
    p = bundle["model"].predict_proba(X[bundle["features"]])[0]
    assert p.sum() == pytest.approx(1.0)
    assert 0 < p[1] < 1


def test_streamlit_app_runs_without_errors():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not app.exception, app.exception
    assert app.title[0].value.endswith("NFL Game Winner Predictor")
