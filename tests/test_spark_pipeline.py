"""The PySpark pipeline must produce exactly the same features as the Pandas code."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyspark")

from features import OUTPUT_COLUMNS, build_dataset, current_team_form  # noqa: E402
from spark_pipeline import run, spark_session  # noqa: E402


@pytest.fixture(scope="module")
def spark_output():
    spark = spark_session()
    spark.sparkContext.setLogLevel("ERROR")
    games, form = run(spark)
    games_pd, form_pd = games.toPandas(), form.toPandas()
    spark.stop()
    games_pd["gameday"] = pd.to_datetime(games_pd["gameday"])
    return games_pd.set_index("game_id").sort_index(), form_pd.set_index("team").sort_index()


@pytest.fixture(scope="module")
def pandas_output():
    return build_dataset(save=False)[OUTPUT_COLUMNS].set_index("game_id").sort_index(), current_team_form()


def test_same_games(spark_output, pandas_output):
    assert spark_output[0].index.equals(pandas_output[0].index)


def test_same_numeric_features(spark_output, pandas_output):
    s, p = spark_output[0], pandas_output[0]
    numeric = [c for c in OUTPUT_COLUMNS[1:] if pd.api.types.is_numeric_dtype(p[c]) and p[c].dtype != bool]
    for col in numeric:
        np.testing.assert_allclose(
            s[col].astype(float), p[col].astype(float), rtol=1e-9, atol=1e-9, equal_nan=True, err_msg=col
        )


def test_same_labels_and_categories(spark_output, pandas_output):
    s, p = spark_output[0], pandas_output[0]
    for col in ["home_team", "away_team", "roof", "surface", "played", "tie", "gameday"]:
        assert (s[col] == p[col]).all(), col


def test_same_team_form(spark_output, pandas_output):
    s, p = spark_output[1], pandas_output[1]
    assert s.index.equals(p.index)
    cols = [c for c in p.columns if c not in ("season", "gameday")]
    np.testing.assert_allclose(s[cols].astype(float), p[cols].astype(float), rtol=1e-9, atol=1e-9)
