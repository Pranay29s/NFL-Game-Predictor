"""Streamlit front end for the NFL game winner predictor.

Run:  streamlit run app.py
"""
import json
import sys
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import sklearn
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from features import load_dataset, load_games, load_team_form, matchup_features  # noqa: E402
from nn_model import NN_WEIGHTS, NNPredictor  # noqa: E402
from train import fit_final_model  # noqa: E402

MODEL_PATH = ROOT / "models" / "rf_home_win.joblib"
REPORTS = ROOT / "reports"

TEAM_NAMES = {
    "ARI": "Arizona Cardinals", "ATL": "Atlanta Falcons", "BAL": "Baltimore Ravens",
    "BUF": "Buffalo Bills", "CAR": "Carolina Panthers", "CHI": "Chicago Bears",
    "CIN": "Cincinnati Bengals", "CLE": "Cleveland Browns", "DAL": "Dallas Cowboys",
    "DEN": "Denver Broncos", "DET": "Detroit Lions", "GB": "Green Bay Packers",
    "HOU": "Houston Texans", "IND": "Indianapolis Colts", "JAX": "Jacksonville Jaguars",
    "KC": "Kansas City Chiefs", "LA": "Los Angeles Rams", "LAC": "Los Angeles Chargers",
    "LV": "Las Vegas Raiders", "MIA": "Miami Dolphins", "MIN": "Minnesota Vikings",
    "NE": "New England Patriots", "NO": "New Orleans Saints", "NYG": "New York Giants",
    "NYJ": "New York Jets", "PHI": "Philadelphia Eagles", "PIT": "Pittsburgh Steelers",
    "SEA": "Seattle Seahawks", "SF": "San Francisco 49ers", "TB": "Tampa Bay Buccaneers",
    "TEN": "Tennessee Titans", "WAS": "Washington Commanders",
}
HOME_COLOR, AWAY_COLOR = "#1f6feb", "#d1495b"

st.set_page_config(page_title="NFL Game Predictor", page_icon="🏈", layout="wide")


# ------------------------------------------------------------------ loading
@st.cache_resource(show_spinner=False)
def load_model():
    """Load the saved model, or build it from the tuned settings if it is missing
    or was saved by a different scikit-learn version (as on a fresh deploy)."""
    if MODEL_PATH.exists():
        try:
            bundle = joblib.load(MODEL_PATH)
            if bundle.get("sklearn_version") == sklearn.__version__:
                return bundle
        except Exception:
            pass
    with st.spinner("Training the model for the first time (about 20 seconds)..."):
        fit_final_model()
    return joblib.load(MODEL_PATH)


@st.cache_resource(show_spinner=False)
def load_nn():
    """The PyTorch network, replayed in NumPy (see src/nn_model.py)."""
    return NNPredictor.load() if NN_WEIGHTS.exists() else None


@st.cache_data
def load_data():
    data = load_dataset()  # features built by the PySpark pipeline
    form = load_team_form()
    games = load_games()
    # Each team's usual venue, from its most recent home game.
    venues = (
        games[games["played"] & (games["home_field"] == 1)]
        .sort_values("gameday")
        .groupby("home_team")[["roof", "surface"]]
        .last()
    )
    return data, form, venues


@st.cache_data
def load_reports():
    def read(name):
        path = REPORTS / name
        return pd.read_csv(path) if path.exists() else None

    params = REPORTS / "best_params.json"
    return {
        "results": read("test_results.csv"),
        "by_season": read("accuracy_by_season.csv"),
        "importance": read("feature_importance.csv"),
        "predictions": read("test_predictions.csv"),
        "params": json.loads(params.read_text()) if params.exists() else {},
    }


def name(abbr: str) -> str:
    return TEAM_NAMES.get(abbr, abbr)


def prob_bar(away: str, home: str, p_home: float) -> alt.Chart:
    df = pd.DataFrame(
        {"team": [name(away), name(home)], "prob": [1 - p_home, p_home], "side": ["Away", "Home"]}
    )
    return (
        alt.Chart(df)
        .mark_bar(height=34)
        .encode(
            x=alt.X("prob:Q", stack="normalize", axis=None),
            color=alt.Color("side:N", scale=alt.Scale(domain=["Away", "Home"], range=[AWAY_COLOR, HOME_COLOR]), legend=None),
            order=alt.Order("side:N"),
            tooltip=["team", alt.Tooltip("prob:Q", format=".1%")],
        )
        .properties(height=50)
    )


bundle = load_model()
model, feature_cols = bundle["model"], bundle["features"]
nn_model = load_nn()
data, form, venues = load_data()
reports = load_reports()

st.title("🏈 NFL Game Winner Predictor")
st.caption(
    "Two models predict whether the home team wins: a scikit-learn RandomForest and a PyTorch "
    "neural network. Both use each team's recent form, point differential, yards, turnovers, "
    "rest and home-field advantage, built by a PySpark feature pipeline."
)

last_game = data.loc[data["played"], "gameday"].max()
st.caption(f"Data through {last_game:%B %d, %Y}. Refreshed weekly from public nflverse data.")

tab_picks, tab_matchup, tab_perf, tab_history = st.tabs(
    ["📅 Upcoming picks", "⚔️ Matchup predictor", "📊 Model performance", "🗂️ Past results"]
)

# ------------------------------------------------------------ upcoming picks
with tab_picks:
    upcoming = data[~data["played"]].sort_values("gameday")
    if upcoming.empty:
        st.info("No unplayed games on the schedule. Run `python src/fetch_data.py` to refresh.")
    else:
        weeks = upcoming[["season", "week"]].drop_duplicates()
        labels = [f"{s} season, Week {w}" for s, w in weeks.itertuples(index=False)]
        choice = st.selectbox("Week", labels)
        season, week = weeks.iloc[labels.index(choice)]
        wk = upcoming[(upcoming["season"] == season) & (upcoming["week"] == week)].copy()
        wk["p_home"] = model.predict_proba(wk[feature_cols])[:, 1]
        wk["pick"] = wk["home_team"].where(wk["p_home"] >= 0.5, wk["away_team"])
        wk["conf"] = wk["p_home"].where(wk["p_home"] >= 0.5, 1 - wk["p_home"])
        wk["nn_p_home"] = nn_model.predict_proba(wk) if nn_model else float("nan")
        wk["agree"] = (wk["p_home"] >= 0.5) == (wk["nn_p_home"] >= 0.5)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Games", len(wk))
        c2.metric("Home teams picked", int((wk["p_home"] >= 0.5).sum()))
        best = wk.loc[wk["conf"].idxmax()]
        c3.metric("Most confident pick", best["pick"], f"{best['conf']:.0%}")
        if nn_model:
            c4.metric("Models agree", f"{int(wk['agree'].sum())} of {len(wk)}")
        st.caption("Bars and picks are from the RandomForest. The neural network's probability is shown under each bar.")

        st.write("")
        for _, g in wk.sort_values("gameday").iterrows():
            with st.container(border=True):
                left, mid, right = st.columns([3, 5, 2])
                left.markdown(
                    f"**{name(g['away_team'])}**  \n@ **{name(g['home_team'])}**  \n"
                    f"<span style='color:gray'>{g['gameday']:%a %b %d}</span>",
                    unsafe_allow_html=True,
                )
                mid.altair_chart(prob_bar(g["away_team"], g["home_team"], g["p_home"]), width="stretch")
                caption = f"Random Forest: {g['away_team']} {1 - g['p_home']:.0%} · {g['home_team']} {g['p_home']:.0%}"
                if nn_model:
                    caption += (f"  \nNeural net: {g['away_team']} {1 - g['nn_p_home']:.0%} · "
                                f"{g['home_team']} {g['nn_p_home']:.0%}")
                mid.caption(caption)
                status = "" if not nn_model else ("🤝 Models agree" if g["agree"] else "⚠️ Models split")
                right.markdown(f"Pick: **{g['pick']}**  \n{g['conf']:.0%} confidence  \n{status}")

# -------------------------------------------------------- matchup predictor
with tab_matchup:
    st.write("Pick any two teams. Both models use each team's form after its most recent game.")
    teams = sorted(form.index)
    c1, c2 = st.columns(2)
    away = c1.selectbox("Away team", teams, index=teams.index("BUF") if "BUF" in teams else 0, format_func=name)
    home = c2.selectbox("Home team", teams, index=teams.index("KC") if "KC" in teams else 1, format_func=name)

    with st.expander("Game details"):
        d1, d2, d3, d4 = st.columns(4)
        neutral = d1.checkbox("Neutral site")
        div_game = d2.checkbox("Division game")
        away_rest = d3.number_input("Away rest days", 3, 21, 7)
        home_rest = d4.number_input("Home rest days", 3, 21, 7)

    if home == away:
        st.warning("Pick two different teams.")
    else:
        venue = venues.loc[home] if home in venues.index else {"roof": "outdoors", "surface": "grass"}
        X = matchup_features(home, away, form, home_rest, away_rest, neutral, div_game,
                             venue["roof"], venue["surface"])
        p_home = float(model.predict_proba(X[feature_cols])[:, 1][0])
        winner = home if p_home >= 0.5 else away
        st.subheader(f"Random Forest pick: {name(winner)} ({max(p_home, 1 - p_home):.0%})")
        st.altair_chart(prob_bar(away, home, p_home), width="stretch")
        st.caption(f"🟥 {name(away)} {1 - p_home:.0%}  ·  🟦 {name(home)} {p_home:.0%}")
        m1, m2 = st.columns(2)
        m1.metric(f"Random Forest: {home} win chance", f"{p_home:.0%}")
        if nn_model:
            nn_p = float(nn_model.predict_proba(X)[0])
            m2.metric(f"Neural network: {home} win chance", f"{nn_p:.0%}", f"{nn_p - p_home:+.0%} vs Random Forest",
                      delta_color="off")

        stats = {
            "form_last3": "Wins in last 3 games",
            "win_pct_season": "Season win %",
            "avg_point_diff": "Avg point differential",
            "avg_points_for": "Avg points scored",
            "avg_points_against": "Avg points allowed",
            "avg_pass_yds": "Avg passing yards",
            "avg_rush_yds": "Avg rushing yards",
            "avg_pass_yds_allowed": "Avg passing yards allowed",
            "avg_rush_yds_allowed": "Avg rushing yards allowed",
            "avg_turnover_diff": "Avg turnover differential",
        }
        table = pd.DataFrame(
            {name(away): [form.loc[away, k] for k in stats], name(home): [form.loc[home, k] for k in stats]},
            index=list(stats.values()),
        )
        table.loc["Season win %"] *= 100
        st.dataframe(table.round(1), width="stretch")
        st.caption("Rolling stats cover each team's last 8 games.")

# -------------------------------------------------------- model performance
with tab_perf:
    res, by_season, imp = reports["results"], reports["by_season"], reports["importance"]
    if res is None:
        st.info("Run `python src/train.py` to create the evaluation reports.")
    else:
        tuned = res[res["model"] == "RandomForest (tuned)"].iloc[0]
        base = res[res["model"].str.contains("always pick home")].iloc[0]
        n_test = len(reports["predictions"]) if reports["predictions"] is not None else None
        nn_row = res[res["model"] == "Neural network (PyTorch)"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Random Forest accuracy", f"{tuned['accuracy']:.1%}", f"{tuned['accuracy'] - base['accuracy']:+.1%} vs always-home")
        c2.metric("Random Forest ROC AUC", f"{tuned['roc_auc']:.3f}")
        c3.metric("Random Forest log loss", f"{tuned['log_loss']:.3f}")
        if not nn_row.empty:
            c4.metric("Neural net accuracy", f"{nn_row.iloc[0]['accuracy']:.1%}",
                      f"AUC {nn_row.iloc[0]['roc_auc']:.3f}", delta_color="off")
        st.caption(f"Tested on {n_test:,} games from 2022 on that neither model saw in training." if n_test else "")

        left, right = st.columns(2)
        with left:
            st.markdown("**Accuracy on the test set**")
            chart_df = res.assign(highlight=res["model"].isin(["RandomForest (tuned)", "Neural network (PyTorch)"]))
            st.altair_chart(
                alt.Chart(chart_df)
                .mark_bar(clip=True)
                .encode(
                    x=alt.X("accuracy:Q", scale=alt.Scale(domain=[0.5, 0.66]), axis=alt.Axis(format="%"), title=None),
                    y=alt.Y("model:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
                    color=alt.condition("datum.highlight", alt.value(HOME_COLOR), alt.value("#9aa4b2")),
                    tooltip=["model", alt.Tooltip("accuracy:Q", format=".1%"), "roc_auc", "log_loss"],
                )
                .properties(height=220),
                width="stretch",
            )
        with right:
            st.markdown("**Tuned RandomForest accuracy by season**")
            st.altair_chart(
                alt.Chart(by_season)
                .mark_bar(color=HOME_COLOR, clip=True)
                .encode(
                    x=alt.X("season:O", title=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("accuracy:Q", scale=alt.Scale(domain=[0.5, 0.7]), axis=alt.Axis(format="%"), title=None),
                    tooltip=["season", alt.Tooltip("accuracy:Q", format=".1%"), "games"],
                )
                .properties(height=220),
                width="stretch",
            )

        st.markdown("**Top 15 feature importances**")
        st.altair_chart(
            alt.Chart(imp.head(15))
            .mark_bar(color=HOME_COLOR)
            .encode(
                x=alt.X("importance:Q", title="Importance"),
                y=alt.Y("feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
                tooltip=["feature", alt.Tooltip("importance:Q", format=".3f")],
            )
            .properties(height=380),
            width="stretch",
        )
        with st.expander("All metrics and tuned hyperparameters"):
            st.dataframe(res, width="stretch", hide_index=True)
            st.json(reports["params"])

# ------------------------------------------------------------- past results
with tab_history:
    preds = reports["predictions"]
    if preds is None:
        st.info("Run `python src/train.py` to create the test-set predictions.")
    else:
        preds["correct"] = preds["pred"] == preds["home_win"]
        seasons = sorted(preds["season"].unique(), reverse=True)
        c1, c2 = st.columns(2)
        season = c1.selectbox("Season", seasons)
        weeks = sorted(preds.loc[preds["season"] == season, "week"].unique(), reverse=True)
        week = c2.selectbox("Week", weeks)
        wk = preds[(preds["season"] == season) & (preds["week"] == week)]
        has_nn = "nn_home_win_prob" in wk
        r1, r2 = st.columns(2)
        r1.metric(f"Random Forest, Week {week}", f"{int(wk['correct'].sum())}-{int((~wk['correct']).sum())}",
                  f"{wk['correct'].mean():.0%} correct")
        if has_nn:
            nn_correct = (wk["nn_home_win_prob"] >= 0.5).astype(int) == wk["home_win"]
            r2.metric(f"Neural network, Week {week}", f"{int(nn_correct.sum())}-{int((~nn_correct).sum())}",
                      f"{nn_correct.mean():.0%} correct")
        show = pd.DataFrame(
            {
                "Matchup": wk["away_team"] + " @ " + wk["home_team"],
                "Score": wk["away_score"].astype(int).astype(str) + " - " + wk["home_score"].astype(int).astype(str),
                "RF pick": wk["home_team"].where(wk["pred"] == 1, wk["away_team"]),
                "Home win prob": wk["home_win_prob"],
                **({"NN home win prob": wk["nn_home_win_prob"]} if has_nn else {}),
                "RF result": wk["correct"].map({True: "✅ Correct", False: "❌ Wrong"}),
            }
        )
        st.dataframe(
            show,
            width="stretch",
            hide_index=True,
            height=38 * (len(show) + 1),
            column_config={
                "Home win prob": st.column_config.ProgressColumn("RF home win prob", format="%.2f", min_value=0, max_value=1),
                "NN home win prob": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1),
            },
        )
        st.caption("These games were held out from training, so this is how the model does on games it never saw.")
