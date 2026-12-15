"""PySpark feature pipeline.

Builds the same pre-game features as src/features.py, with Spark DataFrames and
window functions, and writes them to data/features/:

    game_features.csv  one row per game: home, away and home-minus-away features
    team_form.csv      each team's latest form, used by the app's matchup tool

Training and the web app read these files (see features.load_dataset), so the
heavy lifting runs offline in GitHub Actions and the app stays on Pandas.

Usage:
    python src/spark_pipeline.py
"""
import shutil
import sys
import tempfile
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import (  # noqa: E402
    FEATURES_DIR,
    FORM_WINDOW,
    GAME_FEATURES_FILE,
    OUTPUT_COLUMNS,
    RAW,
    ROLL_WINDOW,
    TEAM_ALIASES,
    TEAM_FEATURES,
    TEAM_FORM_FILE,
)

ROLLING_STATS = {  # feature name -> (per-game column, window, aggregate)
    "form_last3": ("win", FORM_WINDOW, F.sum),
    "avg_point_diff": ("point_diff", ROLL_WINDOW, F.avg),
    "avg_points_for": ("points_for", ROLL_WINDOW, F.avg),
    "avg_points_against": ("points_against", ROLL_WINDOW, F.avg),
    "avg_pass_yds": ("pass_yds", ROLL_WINDOW, F.avg),
    "avg_rush_yds": ("rush_yds", ROLL_WINDOW, F.avg),
    "avg_pass_yds_allowed": ("pass_yds_allowed", ROLL_WINDOW, F.avg),
    "avg_rush_yds_allowed": ("rush_yds_allowed", ROLL_WINDOW, F.avg),
    "avg_turnover_diff": ("turnover_diff", ROLL_WINDOW, F.avg),
}
FORM_COLUMNS = list(ROLLING_STATS) + ["win_pct_season"]


def spark_session() -> SparkSession:
    return (
        SparkSession.builder.appName("nfl-features")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )


def replace_aliases(df: DataFrame, col: str) -> DataFrame:
    return df.replace(TEAM_ALIASES, subset=[col])


# ---------------------------------------------------------------- cleaning
def load_games(spark: SparkSession) -> DataFrame:
    games = spark.read.csv(str(RAW / "games.csv"), header=True, inferSchema=True)
    games = games.dropDuplicates(["game_id"])
    games = replace_aliases(replace_aliases(games, "home_team"), "away_team")
    surface = F.lower(F.trim(F.coalesce(F.col("surface"), F.lit("unknown"))))
    return games.select(
        "game_id",
        "season",
        "week",
        F.to_date("gameday").alias("gameday"),
        "home_team",
        "away_team",
        F.col("home_score").cast("double").alias("home_score"),
        F.col("away_score").cast("double").alias("away_score"),
        (F.col("home_score").isNotNull() & F.col("away_score").isNotNull()).alias("played"),
        F.lower(F.coalesce(F.col("roof"), F.lit("unknown"))).alias("roof"),
        F.when(surface == "", "unknown").otherwise(surface).alias("surface"),
        F.coalesce(F.col("div_game"), F.lit(0)).cast("int").alias("div_game"),
        (F.coalesce(F.col("location"), F.lit("Home")) == "Home").cast("int").alias("home_field"),
        F.col("home_rest").cast("double").alias("home_rest"),
        F.col("away_rest").cast("double").alias("away_rest"),
    )


def load_team_stats(spark: SparkSession) -> DataFrame:
    stats = spark.read.csv(str(RAW / "team_stats" / "stats_team_week_*.csv"), header=True, inferSchema=True)
    stats = replace_aliases(stats, "team")
    lost = ["passing_interceptions", "sack_fumbles_lost", "rushing_fumbles_lost", "receiving_fumbles_lost"]
    giveaways = sum(F.coalesce(F.col(c).cast("double"), F.lit(0.0)) for c in lost)
    return stats.select(
        "game_id",
        "team",
        F.col("passing_yards").cast("double").alias("pass_yds"),
        F.col("rushing_yards").cast("double").alias("rush_yds"),
        giveaways.alias("giveaways"),
    ).dropDuplicates(["game_id", "team"])


# ----------------------------------------------------- feature engineering
def team_game_table(games: DataFrame, stats: DataFrame) -> DataFrame:
    """One row per team per game, with that team's and its opponent's box score."""
    base = ["game_id", "season", "gameday", "played"]
    home = games.select(
        *base,
        F.col("home_team").alias("team"),
        F.col("away_team").alias("opp"),
        F.col("home_score").alias("points_for"),
        F.col("away_score").alias("points_against"),
        F.col("home_rest").alias("rest_days"),
    )
    away = games.select(
        *base,
        F.col("away_team").alias("team"),
        F.col("home_team").alias("opp"),
        F.col("away_score").alias("points_for"),
        F.col("home_score").alias("points_against"),
        F.col("away_rest").alias("rest_days"),
    )
    opp_stats = stats.select(
        "game_id",
        F.col("team").alias("opp"),
        F.col("pass_yds").alias("pass_yds_allowed"),
        F.col("rush_yds").alias("rush_yds_allowed"),
        F.col("giveaways").alias("takeaways"),
    )
    tg = home.unionByName(away).join(stats, ["game_id", "team"], "left").join(opp_stats, ["game_id", "opp"], "left")
    point_diff = F.col("points_for") - F.col("points_against")
    return (
        tg.withColumn("point_diff", point_diff)
        .withColumn("turnover_diff", F.col("takeaways") - F.col("giveaways"))
        .withColumn(
            "win",
            F.when(~F.col("played"), None)
            .when(point_diff > 0, 1.0)
            .when(point_diff == 0, 0.5)
            .otherwise(0.0),
        )
    )


def add_rolling_features(tg: DataFrame) -> DataFrame:
    """Pre-game form features.

    1. Over played games only, compute each team's state *after* every game
       (rolling window ending at the current game).
    2. For every game, take the latest state from strictly earlier rows, skipping
       unplayed games. A game's own result therefore never reaches its features.
    """
    order = ["gameday", "game_id"]
    played = tg.filter("played")
    after = played.select("game_id", "team")
    exprs = []
    for name, (col, window, agg) in ROLLING_STATS.items():
        w = Window.partitionBy("team").orderBy(*order).rowsBetween(-(window - 1), 0)
        exprs.append(agg(col).over(w).alias(f"after_{name}"))
    season_w = Window.partitionBy("team", "season").orderBy(*order).rowsBetween(Window.unboundedPreceding, 0)
    exprs.append(F.avg("win").over(season_w).alias("after_win_pct_season"))
    after = played.select("game_id", "team", *exprs)

    tg = tg.join(after, ["game_id", "team"], "left")
    prev_team = Window.partitionBy("team").orderBy(*order).rowsBetween(Window.unboundedPreceding, -1)
    prev_season = Window.partitionBy("team", "season").orderBy(*order).rowsBetween(Window.unboundedPreceding, -1)
    for name in ROLLING_STATS:
        tg = tg.withColumn(name, F.last(f"after_{name}", ignorenulls=True).over(prev_team))
    # Week 1 has no season-to-date record yet; start everyone at .500.
    tg = tg.withColumn(
        "win_pct_season",
        F.coalesce(F.last("after_win_pct_season", ignorenulls=True).over(prev_season), F.lit(0.5)),
    )
    return tg


def build_game_features(games: DataFrame, tg: DataFrame) -> DataFrame:
    feats = tg.select("game_id", "team", *TEAM_FEATURES)
    home = feats.select(
        "game_id", F.col("team").alias("home_team"), *[F.col(f).alias(f"home_{f}") for f in TEAM_FEATURES]
    )
    away = feats.select(
        "game_id", F.col("team").alias("away_team"), *[F.col(f).alias(f"away_{f}") for f in TEAM_FEATURES]
    )
    out = games.join(home, ["game_id", "home_team"], "left").join(away, ["game_id", "away_team"], "left")
    for f in TEAM_FEATURES:
        out = out.withColumn(f"diff_{f}", F.col(f"home_{f}") - F.col(f"away_{f}"))
    return (
        out.withColumn(
            "home_win",
            F.when(F.col("played"), (F.col("home_score") > F.col("away_score")).cast("double")),
        )
        .withColumn("tie", F.col("played") & (F.col("home_score") == F.col("away_score")))
        .select(*OUTPUT_COLUMNS)
        .orderBy("gameday", "game_id")
    )


def current_team_form(games: DataFrame, tg: DataFrame) -> DataFrame:
    """Each team's form after its most recent played game."""
    latest = Window.partitionBy("team").orderBy(F.col("gameday").desc(), F.col("game_id").desc())
    form = (
        tg.filter("played")
        .withColumn("rank", F.row_number().over(latest))
        .filter("rank = 1")
        .select("team", "season", "gameday", *[F.col(f"after_{c}").alias(c) for c in FORM_COLUMNS])
    )
    current_season = games.filter("played").agg(F.max("season")).first()[0]
    form = form.withColumn(
        "win_pct_season", F.when(F.col("season") < current_season, 0.5).otherwise(F.col("win_pct_season"))
    )
    return form.orderBy("team")


def write_csv(df: DataFrame, path: Path) -> None:
    """Write a single CSV file (Spark writes a folder of part files by default)."""
    tmp = Path(tempfile.mkdtemp())
    df.coalesce(1).write.mode("overwrite").csv(str(tmp / "out"), header=True)
    part = next((tmp / "out").glob("part-*.csv"))
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(part), path)
    shutil.rmtree(tmp)


def run(spark: SparkSession | None = None) -> tuple[DataFrame, DataFrame]:
    spark = spark or spark_session()
    games = load_games(spark).cache()
    tg = add_rolling_features(team_game_table(games, load_team_stats(spark))).cache()
    return build_game_features(games, tg), current_team_form(games, tg)


def main() -> None:
    spark = spark_session()
    spark.sparkContext.setLogLevel("WARN")
    game_features, team_form = run(spark)
    write_csv(game_features, GAME_FEATURES_FILE)
    write_csv(team_form, TEAM_FORM_FILE)
    print(f"Wrote {game_features.count()} games to {GAME_FEATURES_FILE.relative_to(FEATURES_DIR.parents[1])}")
    print(f"Wrote {team_form.count()} teams to {TEAM_FORM_FILE.relative_to(FEATURES_DIR.parents[1])}")
    spark.stop()


if __name__ == "__main__":
    main()
