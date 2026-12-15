"""Checks on cleaning and feature engineering, most importantly that no feature
uses the result of the game it describes."""
import numpy as np
import pandas as pd
import pytest

from features import (
    CATEGORICAL,
    TEAM_FEATURES,
    add_rolling_features,
    build_game_features,
    current_team_form,
    load_games,
    load_team_stats,
    matchup_features,
    numeric_feature_columns,
    team_game_table,
)


@pytest.fixture(scope="module")
def raw():
    return load_games(), load_team_stats()


@pytest.fixture(scope="module")
def dataset(raw):
    games, stats = raw
    tg = add_rolling_features(team_game_table(games, stats))
    return build_game_features(games, tg)


def test_games_are_unique_and_relocations_merged(raw):
    games, _ = raw
    assert games["game_id"].is_unique
    teams = set(games["home_team"]) | set(games["away_team"])
    assert not teams & {"OAK", "SD", "STL"}
    assert len(teams) == 32


def test_target_matches_scores(dataset):
    played = dataset[dataset["played"] & ~dataset["tie"]]
    expected = (played["home_score"] > played["away_score"]).astype(float)
    assert (played["home_win"] == expected).all()
    assert dataset.loc[~dataset["played"], "home_win"].isna().all()


def test_no_missing_features_after_first_season(dataset):
    recent = dataset[dataset["played"] & (dataset["season"] >= 2000)]
    missing = recent[numeric_feature_columns()].isna().mean()
    assert missing.max() < 0.01, missing[missing > 0]


def test_week_one_starts_at_500(dataset):
    week1 = dataset[(dataset["week"] == 1) & (dataset["season"] >= 2000)]
    assert (week1["home_win_pct_season"] == 0.5).all()
    assert (week1["away_win_pct_season"] == 0.5).all()


def test_features_do_not_leak_the_games_own_result(raw):
    """Flip one game's score: its own features must not change, the next game's must."""
    games, stats = raw
    played = games[games["played"] & (games["season"] == 2015)]
    target = played.iloc[len(played) // 2]

    def features_for(g):
        tg = add_rolling_features(team_game_table(g, stats))
        return build_game_features(g, tg).set_index("game_id")

    before = features_for(games)
    changed = games.copy()
    idx = changed.index[changed["game_id"] == target["game_id"]][0]
    changed.loc[idx, ["home_score", "away_score"]] = [99, 0]
    after = features_for(changed)

    cols = numeric_feature_columns()
    pd.testing.assert_series_equal(before.loc[target["game_id"], cols], after.loc[target["game_id"], cols])

    later = games[
        (games["gameday"] > target["gameday"])
        & ((games["home_team"] == target["home_team"]) | (games["away_team"] == target["home_team"]))
    ].iloc[0]
    assert not np.allclose(
        before.loc[later["game_id"], cols].astype(float), after.loc[later["game_id"], cols].astype(float)
    )


def test_form_last3_counts_previous_three_wins(raw, dataset):
    games, _ = raw
    team = "KC"
    season = games[games["played"] & (games["season"] == 2019)]
    tgames = season[(season["home_team"] == team) | (season["away_team"] == team)].sort_values("gameday")
    won = np.where(
        tgames["home_team"] == team,
        tgames["home_score"] > tgames["away_score"],
        tgames["away_score"] > tgames["home_score"],
    ).astype(float)
    g = tgames.iloc[5]
    row = dataset.set_index("game_id").loc[g["game_id"]]
    side = "home" if g["home_team"] == team else "away"
    assert row[f"{side}_form_last3"] == won[2:5].sum()


def test_matchup_features_match_model_columns():
    form = current_team_form()
    assert len(form) == 32
    X = matchup_features("KC", "BUF", form)
    assert set(numeric_feature_columns() + CATEGORICAL) <= set(X.columns)
    for f in TEAM_FEATURES:
        assert X[f"diff_{f}"].iloc[0] == pytest.approx(X[f"home_{f}"].iloc[0] - X[f"away_{f}"].iloc[0])
