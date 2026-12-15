"""Predict upcoming (unplayed) NFL games with the trained model.

Usage:
    python src/predict.py              # the next unplayed week
    python src/predict.py --all        # every unplayed game on the schedule
    python src/predict.py --season 2026 --week 16
"""
import argparse

import joblib
import pandas as pd

from features import build_dataset
from train import MODELS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", type=int)
    parser.add_argument("--week", type=int)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    bundle = joblib.load(MODELS / "rf_home_win.joblib")
    model, features = bundle["model"], bundle["features"]

    data = build_dataset(save=False)
    upcoming = data[~data["played"]].sort_values("gameday")
    if args.season is not None:
        upcoming = upcoming[upcoming["season"] == args.season]
    if args.week is not None:
        upcoming = upcoming[upcoming["week"] == args.week]
    elif not args.all and not upcoming.empty:
        first = upcoming.iloc[0]
        upcoming = upcoming[(upcoming["season"] == first["season"]) & (upcoming["week"] == first["week"])]
    if upcoming.empty:
        print("No unplayed games match. Run src/fetch_data.py to refresh the schedule.")
        return

    p_home = model.predict_proba(upcoming[features])[:, 1]
    out = pd.DataFrame(
        {
            "date": upcoming["gameday"].dt.date.values,
            "week": upcoming["week"].values,
            "away": upcoming["away_team"].values,
            "home": upcoming["home_team"].values,
            "home_win_prob": p_home.round(3),
        }
    )
    out["pick"] = out["home"].where(out["home_win_prob"] >= 0.5, out["away"])
    out["confidence"] = out["home_win_prob"].where(out["home_win_prob"] >= 0.5, 1 - out["home_win_prob"]).round(3)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
