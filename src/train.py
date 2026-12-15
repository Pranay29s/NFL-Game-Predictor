"""Train, tune and evaluate a RandomForestClassifier that predicts home-team wins.

Split is by season, never random, so the model is always tested on games that
happened after everything it was trained on:
    train : 2000 - 2021 (hyperparameters tuned with TimeSeriesSplit inside it)
    test  : 2022 - most recent completed games

Usage:
    python src/train.py
    python src/train.py --test-start 2023 --n-iter 40
"""
import argparse
import json
from pathlib import Path

import joblib
import sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, classification_report, log_loss, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import CATEGORICAL, ROOT, TEAM_FEATURES, build_dataset, numeric_feature_columns

MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIRST_SEASON = 2000  # 1999 is used only to warm up the rolling stats


def make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    categorical = OneHotEncoder(handle_unknown="ignore")
    return ColumnTransformer(
        [("num", numeric, numeric_feature_columns()), ("cat", categorical, CATEGORICAL)]
    )


def evaluate(name: str, y_true, proba) -> dict:
    pred = (proba >= 0.5).astype(int)
    return {
        "model": name,
        "accuracy": round(accuracy_score(y_true, pred), 4),
        "roc_auc": round(roc_auc_score(y_true, proba), 4) if len(set(proba)) > 1 else 0.5,
        "log_loss": round(log_loss(y_true, np.clip(proba, 1e-6, 1 - 1e-6)), 4),
        "brier": round(brier_score_loss(y_true, proba), 4),
    }


def feature_importance(model: Pipeline, top: int = 20) -> pd.DataFrame:
    names = model.named_steps["prep"].get_feature_names_out()
    imp = model.named_steps["clf"].feature_importances_
    df = pd.DataFrame({"feature": names, "importance": imp})
    df["feature"] = df["feature"].str.replace(r"^(num|cat)__", "", regex=True)
    return df.sort_values("importance", ascending=False).head(top).reset_index(drop=True)


def load_training_games(data: pd.DataFrame | None = None) -> pd.DataFrame:
    """Completed, non-tied games from FIRST_SEASON on, in date order."""
    if data is None:
        data = build_dataset()
    games = data[data["played"] & ~data["tie"] & (data["season"] >= FIRST_SEASON)]
    return games.sort_values("gameday").reset_index(drop=True)


def fit_final_model(params: dict | None = None, games: pd.DataFrame | None = None, seed: int = 42) -> Pipeline:
    """Fit the RandomForest on every completed game and save it.

    Uses the tuned settings in reports/best_params.json unless params are given,
    so the web app can rebuild the model in seconds without re-running the search.
    """
    if params is None:
        path = REPORTS / "best_params.json"
        params = json.loads(path.read_text()) if path.exists() else {}
    if games is None:
        games = load_training_games()
    feature_cols = numeric_feature_columns() + CATEGORICAL
    model = Pipeline(
        [("prep", make_preprocessor()), ("clf", RandomForestClassifier(random_state=seed, n_jobs=-1))]
    ).set_params(**params)
    model.fit(games[feature_cols], games["home_win"].astype(int))
    MODELS.mkdir(exist_ok=True)
    joblib.dump(
        {"model": model, "features": feature_cols, "sklearn_version": sklearn.__version__},
        MODELS / "rf_home_win.joblib",
    )
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-start", type=int, default=2022)
    parser.add_argument("--n-iter", type=int, default=30, help="random-search candidates")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    games = load_training_games()

    feature_cols = numeric_feature_columns() + CATEGORICAL
    train = games[games["season"] < args.test_start]
    test = games[games["season"] >= args.test_start]
    X_train, y_train = train[feature_cols], train["home_win"].astype(int)
    X_test, y_test = test[feature_cols], test["home_win"].astype(int)
    print(f"Train: {len(train)} games ({train.season.min()}-{train.season.max()})")
    print(f"Test:  {len(test)} games ({test.season.min()}-{test.season.max()})")

    results = []
    # Baseline 1: always pick the home team.
    home_rate = y_train.mean()
    results.append(evaluate("Baseline: always pick home team", y_test, np.full(len(y_test), home_rate)))
    # Baseline 2: pick the team with the better rolling point differential.
    results.append(
        evaluate(
            "Baseline: better avg point diff",
            y_test,
            np.where(X_test["diff_avg_point_diff"] >= 0, 0.6, 0.4),
        )
    )

    # Untuned RandomForest.
    rf_default = Pipeline(
        [("prep", make_preprocessor()), ("clf", RandomForestClassifier(random_state=args.seed, n_jobs=-1))]
    )
    rf_default.fit(X_train, y_train)
    results.append(evaluate("RandomForest (default params)", y_test, rf_default.predict_proba(X_test)[:, 1]))

    # Tuned RandomForest. TimeSeriesSplit keeps each validation fold after its training fold.
    rf = Pipeline(
        [("prep", make_preprocessor()), ("clf", RandomForestClassifier(random_state=args.seed, n_jobs=-1))]
    )
    param_dist = {
        "clf__n_estimators": [200, 400, 600, 800],
        "clf__max_depth": [3, 4, 5, 6, 8, 10, None],
        "clf__min_samples_leaf": [5, 10, 20, 40, 80],
        "clf__max_features": ["sqrt", "log2", 0.2, 0.35, 0.5],
        "clf__class_weight": [None, "balanced"],
    }
    search = RandomizedSearchCV(
        rf,
        param_dist,
        n_iter=args.n_iter,
        cv=TimeSeriesSplit(n_splits=5),
        scoring="neg_log_loss",
        random_state=args.seed,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X_train, y_train)
    best_rf = search.best_estimator_
    rf_proba = best_rf.predict_proba(X_test)[:, 1]
    results.append(evaluate("RandomForest (tuned)", y_test, rf_proba))
    print("Best params:", search.best_params_)

    # Logistic regression for comparison (this is where standardization matters most).
    logreg = Pipeline(
        [("prep", make_preprocessor()), ("clf", LogisticRegression(C=0.05, max_iter=2000))]
    )
    logreg.fit(X_train, y_train)
    results.append(evaluate("LogisticRegression", y_test, logreg.predict_proba(X_test)[:, 1]))

    results_df = pd.DataFrame(results)
    print("\nTest-set results")
    print(results_df.to_string(index=False))

    # Accuracy by season shows how stable the model is year to year.
    test = test.assign(pred=(rf_proba >= 0.5).astype(int), home_win_prob=rf_proba.round(4))
    by_season = (
        test.assign(correct=test["pred"] == test["home_win"])
        .groupby("season")["correct"]
        .agg(["mean", "size"])
        .rename(columns={"mean": "accuracy", "size": "games"})
        .round(4)
    )
    print("\nTuned RandomForest accuracy by season")
    print(by_season.to_string())

    importance = feature_importance(best_rf)
    print("\nTop feature importances")
    print(importance.to_string(index=False))
    print("\n" + classification_report(y_test, test["pred"], target_names=["away win", "home win"]))

    # Refit the tuned model on every completed game for predicting upcoming games.
    fit_final_model(search.best_params_, games, seed=args.seed)
    REPORTS.mkdir(exist_ok=True)
    results_df.to_csv(REPORTS / "test_results.csv", index=False)
    by_season.to_csv(REPORTS / "accuracy_by_season.csv")
    importance.to_csv(REPORTS / "feature_importance.csv", index=False)
    test[["game_id", "season", "week", "gameday", "away_team", "home_team", "away_score",
          "home_score", "home_win", "home_win_prob", "pred"]].to_csv(
        REPORTS / "test_predictions.csv", index=False)
    (REPORTS / "best_params.json").write_text(json.dumps(search.best_params_, indent=2, default=str))
    print(f"Saved model to {MODELS / 'rf_home_win.joblib'} and reports to {REPORTS}/")


if __name__ == "__main__":
    main()
