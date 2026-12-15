# NFL Game Winner Predictor

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://pranay29s-nfl-predictor.streamlit.app)
[![CI](https://github.com/Pranay29s/NFL-Game-Predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/Pranay29s/NFL-Game-Predictor/actions/workflows/ci.yml)

**Live demo:** https://pranay29s-nfl-predictor.streamlit.app

A machine learning project that predicts whether the **home team wins** an NFL game.
It covers the full workflow: collecting data, a **PySpark** feature pipeline, a tuned **scikit-learn** RandomForest, a **PyTorch** neural network, evaluation on held-out seasons, and a **Streamlit** web app.

## Results (test set: 2022 season to Week 14 of 2026, 1,343 games)

| Model | Accuracy | ROC AUC | Log loss |
|---|---|---|---|
| Baseline: always pick home team | 54.9% | 0.500 | 0.689 |
| Baseline: team with better avg point diff | 62.6% | 0.626 | 0.663 |
| RandomForest (default params) | 62.3% | 0.658 | 0.650 |
| **RandomForest (tuned)** | **62.5%** | **0.673** | **0.641** |
| **Neural network (PyTorch)** | **62.4%** | **0.672** | **0.642** |
| LogisticRegression | 60.8% | 0.666 | 0.644 |

Accuracy by season for the tuned forest: 2022 62.4%, 2023 60.0%, 2024 64.9%, 2025 63.7%, 2026 60.9%.
For context, sportsbook favorites win roughly 65 to 67% of NFL games, so low 60s is a realistic level for a model that uses only box-score data.
Tuning mostly improves how well the **probabilities** are calibrated (AUC and log loss), not raw accuracy.
The RandomForest and the neural network score almost the same, which suggests the limit is the information in the features rather than the model.

## Project layout

```
src/fetch_data.py   download game results and team stats
src/features.py     cleaning and feature engineering (Pandas reference version)
src/spark_pipeline.py  the same features built with PySpark, written to data/features/
src/train.py        train, tune (RandomizedSearchCV + TimeSeriesSplit), evaluate, save model
src/train_nn.py     train the PyTorch neural network and export its weights
src/nn_model.py     NumPy forward pass for the network, so the app doesn't need PyTorch
src/predict.py      predict upcoming games with the saved model
app.py              Streamlit web front end
tests/              pytest checks (features, leakage, model, web app)
data/raw/           downloaded CSVs
data/features/      game_features.csv and team_form.csv from the PySpark pipeline
models/             nn_weights.npz (committed), rf_home_win.joblib (built by train.py or the app)
reports/            test_predictions.csv, test_results.csv, accuracy_by_season.csv, feature_importance.csv, best_params.json, nn_training.json
```

## Quick start

```bash
pip install -r requirements-pipeline.txt --extra-index-url https://download.pytorch.org/whl/cpu
python src/fetch_data.py       # refresh data (optional, data/raw is already included)
python src/spark_pipeline.py   # build features with PySpark (needs Java 17+)
python src/train.py            # RandomForest, about 2 minutes on 4 CPU cores
python src/train_nn.py         # neural network, about 10 seconds
python src/predict.py          # picks for the next unplayed week
streamlit run app.py         # open the web front end at http://localhost:8501
```

## Web front end

`app.py` is a Streamlit app with four tabs:
- **Upcoming picks**: the model's pick and win probability for every game in an upcoming week.
- **Matchup predictor**: choose any two teams (plus neutral site, division game and rest days) and get a prediction with a side-by-side stat comparison.
- **Model performance**: test accuracy against the baselines, accuracy by season, and the top feature importances.
- **Past results**: week-by-week picks on held-out games, marked correct or wrong.

On first launch the app trains the model from the tuned settings in `reports/best_params.json` (about 20 seconds), so no large model file needs to be committed.

### Deploying the live demo (Streamlit Community Cloud, free)

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub.
2. Click **Create app**, then **Deploy a public app from GitHub**.
3. Repository `Pranay29s/NFL-Game-Predictor`, branch `main`, main file `app.py`.
4. Set **App URL** to `pranay29s-nfl-predictor` and, under **Advanced settings**, Python **3.12**.
5. Click **Deploy**. The app redeploys on every push to `main`.

A weekly GitHub Action (`.github/workflows/refresh.yml`) downloads new results every Tuesday, retrains, runs the tests and commits the updated data, so the live picks stay current.

![Upcoming picks](docs/screenshots/picks.png)
![Model performance](docs/screenshots/perf.png)

## Tests

```bash
pytest tests/test_features.py tests/test_spark_pipeline.py   # cleaning, leakage, Spark matches Pandas
python src/train.py && python src/train_nn.py                 # creates both models
pytest tests/test_pipeline.py tests/test_neural_net.py        # models beat the baseline, app loads
```

GitHub Actions runs all of this on every push and pull request (`.github/workflows/ci.yml`), using a shorter tuning run, and uploads the models and reports as a build artifact.
It also rebuilds the features with PySpark and fails if they differ from the committed `data/features/` files.
The key test changes the score of one game and checks that the game's own features stay the same, which proves no feature uses the result it is predicting.

## Data

Public [nflverse](https://github.com/nflverse) data (1999 to the current season), which needs no login:
- `games.csv`: date, teams, final scores, home/away/neutral location, rest days, divisional game flag, roof and surface.
- `stats_team_week_<season>.csv`: per-game passing yards, rushing yards, interceptions and fumbles lost for each team.

It has the same kinds of fields as the common Kaggle NFL results datasets (points scored and allowed, turnovers, passing and rushing yards, home/away).
To use a Kaggle file instead, change `load_games()` and `load_team_stats()` in `src/features.py` to map its columns to the same names.

## Cleaning

- Drops duplicate games and maps relocated franchises to one history (OAK to LV, SD to LAC, STL to LA).
- Fills missing roof and surface values with an `unknown` label, and missing turnover counts with 0.
- Imputes any remaining missing numeric value with the training-set median inside the pipeline.
- Removes ties (about 0.2% of games) from training and testing.
- One-hot encodes team names, roof and surface. Standardizes all numeric features with `StandardScaler`.

## Features

Every feature uses only games played **before** kickoff. Stats are computed after each game, then shifted one game forward, so a game's own result never leaks into its own features.

For both the home and away team, plus the home-minus-away difference:

| Feature | Meaning |
|---|---|
| `form_last3` | wins in the last 3 games |
| `win_pct_season` | season-to-date win percentage (week 1 starts at .500) |
| `avg_point_diff` | average point differential, last 8 games |
| `avg_points_for` / `avg_points_against` | average points scored and allowed, last 8 games |
| `avg_pass_yds` / `avg_rush_yds` | offensive yards, last 8 games |
| `avg_pass_yds_allowed` / `avg_rush_yds_allowed` | defensive yards allowed, last 8 games |
| `avg_turnover_diff` | takeaways minus giveaways, last 8 games |
| `rest_days` | days since the previous game |

Game-level features: `home_field` (0 at a neutral site), `div_game`, and the team, roof and surface categories.

## PySpark feature pipeline

`src/spark_pipeline.py` rebuilds the cleaning and feature engineering with Spark DataFrames:
- Window functions over each team's games (`rowsBetween(-7, 0)`) compute rolling averages after every game.
- `last(..., ignorenulls=True)` over the *previous* rows turns those into pre-game features, skipping unplayed games, so a game's own result never reaches its features.
- Output goes to `data/features/`, which training and the app read. If that file is older than `data/raw/`, they fall back to the Pandas version.

`tests/test_spark_pipeline.py` checks that every Spark feature matches the Pandas version to within 1e-9.
The app stays on Pandas because about 7,500 games fit easily in memory and Spark doesn't run on Streamlit's free hosting.

## Neural network (PyTorch)

- Feed-forward network: 35 numeric features, then 32 and 16 hidden units (ReLU, 30% dropout), then 1 output (home win logit).
- Adam optimizer, binary cross-entropy, weight decay 1e-3, batch size 128.
- Trains on 2000 to 2018. Early stopping on 2019 to 2021 picks the number of epochs. Tested on the same 2022+ games as the RandomForest.
- The final network is refit on every completed game and exported to `models/nn_weights.npz`. `src/nn_model.py` replays it in NumPy, so the deployed app doesn't install PyTorch. A test checks the NumPy and PyTorch outputs match.

## RandomForest model

- Binary classification. The target is `home_win` (1 if the home team won).
- `RandomForestClassifier` in a `Pipeline` with the preprocessing, so the same transforms run at training and prediction time.
- **Time-based split**: trains on 2000 to 2021 and tests on 2022 onward, so the model never sees the future. A random split would let the model learn from games played after the ones it is tested on.
- Hyperparameters are tuned with `RandomizedSearchCV` (30 candidates) using `TimeSeriesSplit(5)` on the training seasons, scored by log loss. The best settings are in `reports/best_params.json`.
- Feature importances are saved to `reports/feature_importance.csv`. Point differential, points scored and season win percentage matter most.

## Ideas to improve it

- Add an Elo or power rating that carries across seasons.
- Add quarterback changes and injuries.
- Use efficiency stats (EPA per play, success rate) instead of raw yards.
- Add the betting spread as a feature, or as a benchmark to beat.
