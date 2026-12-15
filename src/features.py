"""Data cleaning and feature engineering.

Every feature describes what was known *before* kickoff: rolling stats are
shifted by one game, so a game's own result never leaks into its features.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
# Written by the PySpark pipeline (src/spark_pipeline.py).
FEATURES_DIR = ROOT / "data" / "features"
GAME_FEATURES_FILE = FEATURES_DIR / "game_features.csv"
TEAM_FORM_FILE = FEATURES_DIR / "team_form.csv"

# Relocated franchises are mapped to their current abbreviation so each team
# keeps a single history.
TEAM_ALIASES = {"OAK": "LV", "SD": "LAC", "STL": "LA"}

ROLL_WINDOW = 8   # games used for rolling averages
FORM_WINDOW = 3   # games used for "recent form"

# Per-team stats that get rolling averages, then a home-minus-away difference.
TEAM_FEATURES = [
    "form_last3",          # wins in the last 3 games
    "win_pct_season",      # season-to-date win percentage
    "avg_point_diff",      # rolling average point differential
    "avg_points_for",
    "avg_points_against",
    "avg_pass_yds",
    "avg_rush_yds",
    "avg_pass_yds_allowed",
    "avg_rush_yds_allowed",
    "avg_turnover_diff",   # takeaways minus giveaways
    "rest_days",
]

CATEGORICAL = ["home_team", "away_team", "roof", "surface"]

GAME_COLUMNS = [
    "game_id", "season", "week", "gameday", "home_team", "away_team", "home_score",
    "away_score", "played", "tie", "home_win", "roof", "surface", "home_field", "div_game",
]
OUTPUT_COLUMNS = GAME_COLUMNS + [
    f"{side}_{f}" for f in TEAM_FEATURES for side in ("home", "away", "diff")
]


# ---------------------------------------------------------------- cleaning
def load_games() -> pd.DataFrame:
    games = pd.read_csv(RAW / "games.csv")
    games = games.drop_duplicates(subset="game_id")
    for col in ("home_team", "away_team"):
        games[col] = games[col].replace(TEAM_ALIASES)
    games["gameday"] = pd.to_datetime(games["gameday"])
    games["played"] = games["home_score"].notna() & games["away_score"].notna()

    # Missing categorical values get their own label instead of being dropped.
    games["roof"] = games["roof"].fillna("unknown").str.lower()
    games["surface"] = (
        games["surface"].fillna("unknown").str.strip().str.lower().replace("", "unknown")
    )
    games["div_game"] = games["div_game"].fillna(0).astype(int)
    # Home-field advantage: 0 for neutral-site games (London, Super Bowl...).
    games["home_field"] = (games["location"].fillna("Home") == "Home").astype(int)
    return games.sort_values(["gameday", "game_id"]).reset_index(drop=True)


def load_team_stats() -> pd.DataFrame:
    files = sorted((RAW / "team_stats").glob("stats_team_week_*.csv"))
    if not files:
        raise FileNotFoundError("No team stats found. Run: python src/fetch_data.py")
    stats = pd.concat((pd.read_csv(f, low_memory=False) for f in files), ignore_index=True).copy()
    stats["team"] = stats["team"].replace(TEAM_ALIASES)

    fumble_cols = ["sack_fumbles_lost", "rushing_fumbles_lost", "receiving_fumbles_lost"]
    stats[fumble_cols + ["passing_interceptions"]] = (
        stats[fumble_cols + ["passing_interceptions"]].fillna(0)
    )
    stats["giveaways"] = stats["passing_interceptions"] + stats[fumble_cols].sum(axis=1)
    stats = stats.rename(columns={"passing_yards": "pass_yds", "rushing_yards": "rush_yds"})
    stats = stats[["game_id", "team", "pass_yds", "rush_yds", "giveaways"]]
    return stats.drop_duplicates(subset=["game_id", "team"])


# ----------------------------------------------------- feature engineering
def team_game_table(games: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    """One row per team per game, with that team's box score."""
    base = ["game_id", "season", "gameday", "played"]
    home = games[base + ["home_team", "away_team", "home_score", "away_score", "home_rest"]].copy()
    home.columns = base + ["team", "opp", "points_for", "points_against", "rest_days"]
    away = games[base + ["away_team", "home_team", "away_score", "home_score", "away_rest"]].copy()
    away.columns = base + ["team", "opp", "points_for", "points_against", "rest_days"]
    tg = pd.concat([home, away], ignore_index=True)

    tg = tg.merge(stats, on=["game_id", "team"], how="left")
    opp_stats = stats.rename(
        columns={
            "team": "opp",
            "pass_yds": "pass_yds_allowed",
            "rush_yds": "rush_yds_allowed",
            "giveaways": "takeaways",
        }
    )
    tg = tg.merge(opp_stats, on=["game_id", "opp"], how="left")

    tg["point_diff"] = tg["points_for"] - tg["points_against"]
    tg["turnover_diff"] = tg["takeaways"] - tg["giveaways"]
    tg["win"] = np.where(tg["played"], (tg["point_diff"] > 0).astype(float), np.nan)
    tg.loc[tg["played"] & (tg["point_diff"] == 0), "win"] = 0.5  # ties count as half
    return tg.sort_values(["team", "gameday", "game_id"]).reset_index(drop=True)


def add_rolling_features(tg: pd.DataFrame) -> pd.DataFrame:
    """Pre-game form features.

    Each stat is first computed as the team's state *after* every played game,
    then shifted one row and forward-filled. So a game's features only use games
    before it, and upcoming (unplayed) games get the team's latest form.
    """
    played = tg[tg["played"]]
    by_team = played.groupby("team", group_keys=False)
    after = pd.DataFrame(index=played.index)

    def rolling(col: str, window: int, how: str = "mean") -> pd.Series:
        return by_team[col].apply(lambda s: getattr(s.rolling(window, min_periods=1), how)())

    after["form_last3"] = rolling("win", FORM_WINDOW, "sum")
    after["avg_point_diff"] = rolling("point_diff", ROLL_WINDOW)
    after["avg_points_for"] = rolling("points_for", ROLL_WINDOW)
    after["avg_points_against"] = rolling("points_against", ROLL_WINDOW)
    after["avg_pass_yds"] = rolling("pass_yds", ROLL_WINDOW)
    after["avg_rush_yds"] = rolling("rush_yds", ROLL_WINDOW)
    after["avg_pass_yds_allowed"] = rolling("pass_yds_allowed", ROLL_WINDOW)
    after["avg_rush_yds_allowed"] = rolling("rush_yds_allowed", ROLL_WINDOW)
    after["avg_turnover_diff"] = rolling("turnover_diff", ROLL_WINDOW)
    after["win_pct_season"] = played.groupby(["team", "season"], group_keys=False)["win"].apply(
        lambda s: s.expanding().mean()
    )

    cols = list(after.columns)
    tg = tg.join(after)
    # Keep each team's form *after* its games, for predicting any matchup.
    tg.attrs["after_cols"] = cols
    tg[[f"after_{c}" for c in cols]] = tg[cols]
    season_col = "win_pct_season"
    career = [c for c in cols if c != season_col]
    # State after the previous game -> features for this game.
    tg[career] = tg.groupby("team")[career].transform(lambda s: s.shift(1).ffill())
    tg[season_col] = tg.groupby(["team", "season"])[season_col].transform(
        lambda s: s.shift(1).ffill()
    )
    # Week 1 has no season-to-date record yet; start everyone at .500.
    tg[season_col] = tg[season_col].fillna(0.5)
    return tg


def build_game_features(games: pd.DataFrame, tg: pd.DataFrame) -> pd.DataFrame:
    """One row per game: home features, away features and their differences."""
    feats = tg[["game_id", "team"] + TEAM_FEATURES]
    out = games.merge(
        feats.add_prefix("home_").rename(columns={"home_game_id": "game_id"}),
        on=["game_id", "home_team"],
        how="left",
    ).merge(
        feats.add_prefix("away_").rename(columns={"away_game_id": "game_id"}),
        on=["game_id", "away_team"],
        how="left",
    )
    for f in TEAM_FEATURES:
        out[f"diff_{f}"] = out[f"home_{f}"] - out[f"away_{f}"]

    # Target: did the home team win? Ties are dropped later (they are ~0.2% of games).
    out["home_win"] = np.where(
        out["played"], (out["home_score"] > out["away_score"]).astype(float), np.nan
    )
    out["tie"] = out["played"] & (out["home_score"] == out["away_score"])
    return out


def current_team_form() -> pd.DataFrame:
    """Each team's latest form (after its most recent played game), one row per team."""
    games = load_games()
    tg = add_rolling_features(team_game_table(games, load_team_stats()))
    latest = tg[tg["played"]].sort_values("gameday").groupby("team").tail(1)
    form = latest[["team", "season", "gameday"] + [f"after_{c}" for c in tg.attrs["after_cols"]]]
    form = form.rename(columns=lambda c: c.removeprefix("after_"))
    # A team whose last game was in an earlier season starts the new one at .500.
    current_season = int(games.loc[games["played"], "season"].max())
    form.loc[form["season"] < current_season, "win_pct_season"] = 0.5
    return form.set_index("team").sort_index()


def matchup_features(home: str, away: str, form: pd.DataFrame, home_rest: float = 7,
                     away_rest: float = 7, neutral: bool = False, div_game: bool = False,
                     roof: str = "outdoors", surface: str = "grass") -> pd.DataFrame:
    """Feature row for a hypothetical game, built from the teams' current form."""
    row = {"home_team": home, "away_team": away, "roof": roof, "surface": surface,
           "home_field": int(not neutral), "div_game": int(div_game)}
    for f in TEAM_FEATURES:
        h = home_rest if f == "rest_days" else form.loc[home, f]
        a = away_rest if f == "rest_days" else form.loc[away, f]
        row[f"home_{f}"], row[f"away_{f}"], row[f"diff_{f}"] = h, a, h - a
    return pd.DataFrame([row])


def numeric_feature_columns() -> list[str]:
    cols = ["home_field", "div_game"]
    for f in TEAM_FEATURES:
        cols += [f"home_{f}", f"away_{f}", f"diff_{f}"]
    return cols


def build_dataset(save: bool = True) -> pd.DataFrame:
    games = load_games()
    stats = load_team_stats()
    tg = add_rolling_features(team_game_table(games, stats))
    data = build_game_features(games, tg)
    if save:
        PROCESSED.mkdir(parents=True, exist_ok=True)
        data.to_csv(PROCESSED / "game_features.csv", index=False)
    return data


def _played_games_in_raw() -> int:
    games = pd.read_csv(RAW / "games.csv", usecols=["game_id", "home_score", "away_score"])
    games = games.drop_duplicates(subset="game_id")
    return int((games["home_score"].notna() & games["away_score"].notna()).sum())


def load_dataset() -> pd.DataFrame:
    """Game features from the PySpark pipeline's output.

    Falls back to building them with Pandas when the file is missing or older
    than the raw data (for example right after fetch_data.py, before Spark runs).
    """
    if GAME_FEATURES_FILE.exists():
        data = pd.read_csv(GAME_FEATURES_FILE, parse_dates=["gameday"])
        for col in ("played", "tie"):
            data[col] = data[col].astype(str).str.lower() == "true"
        if int(data["played"].sum()) == _played_games_in_raw():
            return data
        print("data/features is older than data/raw; building features with Pandas instead.")
    return build_dataset(save=False)[OUTPUT_COLUMNS]


def load_team_form() -> pd.DataFrame:
    """Each team's latest form, from the PySpark output when it is up to date."""
    if TEAM_FORM_FILE.exists():
        form = pd.read_csv(TEAM_FORM_FILE, parse_dates=["gameday"]).set_index("team").sort_index()
        latest = pd.read_csv(RAW / "games.csv", usecols=["gameday", "home_score"]).dropna()["gameday"].max()
        if form["gameday"].max() == pd.Timestamp(latest):
            return form
    return current_team_form()


if __name__ == "__main__":
    df = build_dataset()
    print(df[["game_id", "home_team", "away_team", "home_win"] + numeric_feature_columns()[:6]].tail())
    print(f"{len(df)} games, {int(df['played'].sum())} played")
