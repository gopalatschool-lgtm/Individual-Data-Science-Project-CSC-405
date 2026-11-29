import json
import os
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

import analysis as a

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "report" / "ai_log.json"
NOTES = ROOT / "report" / "notes.json"
FIGS = ROOT / "figures"
FIGS.mkdir(exist_ok=True)
load_dotenv(ROOT / ".env")
st.set_page_config(page_title="Steam Game Popularity", layout="wide")


@st.cache_data
def get_data():
    raw = a.load_raw()
    df, log = a.clean(raw)
    missing = (raw.isna().mean() * 100).sort_values(ascending=False)
    return raw.shape, missing[missing > 0], df, log


@st.cache_resource
def get_models(_df):
    return a.train_models(_df)


def read(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write(path, obj):
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def ask_gemini(prompt):
    model = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
    reply = ChatGoogleGenerativeAI(model=model).invoke(prompt)
    return reply.text if isinstance(reply.text, str) else reply.text()


def show(fig, filename, key):
    fig.tight_layout()
    fig.savefig(FIGS / filename, dpi=150)
    st.pyplot(fig)
    plt.close(fig)
    note(key, "Your interpretation of this figure")


def note(key, label):
    notes = read(NOTES, {})
    text = st.text_area(label, notes.get(key, ""), key=key)
    if text != notes.get(key, ""):
        notes[key] = text
        write(NOTES, notes)


def ai_panel(topic, context, question):
    """Prompt -> response -> your evaluation, saved to report/ai_log.json."""
    st.markdown("**AI assistant**")
    prompt = st.text_area("Prompt (edit before sending)",
                          f"{question}\n\nUse only these results:\n{context}", key=f"p_{topic}")
    if st.button("Ask Gemini", key=f"b_{topic}"):
        try:
            st.session_state[f"r_{topic}"] = (prompt, ask_gemini(prompt))
        except Exception as e:
            st.error(f"Gemini call failed: {e}")
    if f"r_{topic}" in st.session_state:
        sent, answer = st.session_state[f"r_{topic}"]
        st.info(answer)
        verdict = st.radio("Decision", ["Accepted", "Modified", "Rejected"],
                           index=None, key=f"v_{topic}")
        why = st.text_area("Why? (your own reasoning)", key=f"w_{topic}")
        if st.button("Save to AI log", key=f"s_{topic}"):
            if verdict and why.strip():
                log = read(LOG, [])
                log.append({"time": datetime.now().isoformat(timespec="minutes"),
                            "topic": topic, "prompt": sent, "response": answer,
                            "decision": verdict, "justification": why})
                write(LOG, log)
                st.success("Saved")
            else:
                st.warning("Choose a decision and explain why.")
    for e in [e for e in read(LOG, []) if e["topic"] == topic]:
        with st.expander(f"{e['decision']} · {e['time']}", expanded=True):
            st.markdown(f"**Prompt**\n\n{e['prompt']}\n\n**Response**\n\n{e['response']}"
                        f"\n\n**Decision: {e['decision']}.** {e['justification']}")


if not a.DATA_PATH.exists():
    st.error(f"Put games.csv at {a.DATA_PATH} (download link in README).")
    st.stop()

shape, missing, df, clog = get_data()

st.title("What is associated with a game's popularity on Steam?")
st.write("Research question: what factors are associated with a video game's success on "
         "Steam, and can we predict its popularity using information available at release?")

st.header("1. Dataset overview")
st.markdown("Source: https://www.kaggle.com/datasets/fronkongames/steam-games-dataset")
st.write(f"Raw data: {shape[0]:,} rows, {shape[1]} columns. After cleaning: {len(df):,} rows. "
         "Target: log10 of the midpoint of the estimated owner range.")
st.dataframe(df[["Name", "Release date", "Estimated owners", "Price", "Genres"]].head())

st.header("2. Cleaning, missing values and outliers")
st.dataframe(clog)
st.subheader("Missing values in the raw data (%)")
st.dataframe(missing.round(1).rename("% missing"))
st.write("Text, URL and score-rank columns are not used. Missing genres become 'Unknown'. "
         "Missing language counts are filled with the training median.")
out = a.outlier_table(df)
st.subheader("Outliers (1.5 × IQR rule)")
st.dataframe(out.round(2))
st.write("Outliers are kept: they are real hit games or real prices. The target is "
         "log-transformed, and the tests are rank-based.")
ai_panel("cleaning", f"{clog.to_string()}\n{out.to_string()}",
         "Critique these cleaning and outlier decisions. What would you change and why?")

st.header("3. Exploratory analysis")
st.subheader("Descriptive statistics")
st.dataframe(df[["owners_mid", "Price", "Positive", "Negative",
                 "Average playtime forever"]].describe().round(2))
by_genre = (df.groupby("primary_genre")["owners_mid"].agg(["count", "median", "mean"])
            .query("count >= 200").sort_values("mean", ascending=False))
st.subheader("Group-by: first listed genre")
st.dataframe(by_genre.round(0))

fig, ax = plt.subplots(figsize=(8, 4))
df["owners_mid"].value_counts().sort_index().plot.bar(ax=ax)
ax.set(title="Figure 1. Games per owner range", xlabel="Owner range midpoint",
       ylabel="Games (log scale)", yscale="log")
show(fig, "fig1_owners.png", "fig1")

fig, ax = plt.subplots(figsize=(8, 4))
by_genre["mean"].sort_values().plot.barh(ax=ax)
ax.set(title="Figure 2. Mean estimated owners by first listed genre",
       xlabel="Mean owners (midpoint)", ylabel="")
show(fig, "fig2_genre.png", "fig2")

fig, ax = plt.subplots(figsize=(8, 4))
bands = pd.cut(df["Price"], [-0.01, 0, 5, 10, 20, 40, float("inf")],
               labels=["Free", "$0-5", "$5-10", "$10-20", "$20-40", "$40+"])
df.groupby(bands, observed=True)["owners_mid"].mean().plot.bar(ax=ax)
ax.set(title="Figure 3. Mean estimated owners by price band", xlabel="Price",
       ylabel="Mean owners")
show(fig, "fig3_price.png", "fig3")

fig, ax = plt.subplots(figsize=(8, 4))
ax.hexbin(df["Positive"] + 1, df["owners_mid"], xscale="log", yscale="log",
          gridsize=40, bins="log")
ax.set(title="Figure 4. Positive reviews and estimated owners",
       xlabel="Positive reviews + 1", ylabel="Owners (midpoint)")
show(fig, "fig4_reviews.png", "fig4")

yearly = df.groupby("release_year").agg(games=("AppID", "size"), mean=("owners_mid", "mean"))
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
yearly["games"].plot(ax=axes[0], title="Figure 5a. Releases per year", ylabel="Games")
yearly["mean"].plot(ax=axes[1], title="Figure 5b. Mean owners by release year",
                    ylabel="Mean owners", logy=True)
show(fig, "fig5_year.png", "fig5")

st.header("4. Hypothesis tests (significance level 0.05)")
kw = a.kruskal_by_genre(df)
st.subheader("Kruskal-Wallis: popularity across genres")
st.write("H0: the distribution of owners is the same in every first-listed genre group. "
         "Why this test: it compares more than two independent groups without assuming "
         "normality, which suits skewed, binned data. Each game is counted once.")
st.write(f"H = {kw['H']:.1f}, p = {kw['p']:.3g}, groups = {kw['groups']}, n = {kw['n']:,}, "
         f"epsilon² = {kw['epsilon_squared']:.4f}")
note("kw", "Interpretation (consider effect size, not only p)")
sp = a.spearman_table(df)
st.subheader("Spearman correlation with estimated owners")
st.write("H0 (one per variable): there is no monotonic association with estimated owners. "
         "Why this test: it uses ranks, so it handles skew, outliers and ordered ranges.")
st.dataframe(sp.style.format({"Spearman rho": "{:.3f}", "p-value": "{:.3g}"}))
note("sp", "Interpretation (association, not causation)")
ai_panel("statistics", f"Kruskal-Wallis: {kw}\n{sp.to_string()}",
         "Interpret these results, including effect sizes and limitations.")

st.header("5. Machine learning")
with st.spinner("Training models..."):
    m = get_models(df)
st.write(f"Split: random 80/20, seed 42 ({m['n_train']:,} train, {m['n_test']:,} test). "
         "Preprocessing is fitted on training data only, and the best model is chosen "
         "by 3-fold cross-validation on the training set.")
st.write("Features: " + ", ".join(a.FEATURES))
st.write("Leakage control: reviews, playtime, peak players, recommendations and scores are "
         "excluded because they result from popularity. Limitation: price, languages and "
         "genres are values at data collection and may have changed since release.")
st.dataframe(m["results"].round(3))
st.write(f"Best model by cross-validation: {m['best']}")

fig, ax = plt.subplots(figsize=(8, 5))
m["importance"].head(10).sort_values().plot.barh(ax=ax)
ax.set(title="Figure 6. Permutation importance (test sample)", xlabel="Drop in R²")
show(fig, "fig6_importance.png", "fig6")

fig, ax = plt.subplots(figsize=(8, 4))
ax.scatter(m["y_test"], m["pred"], s=5, alpha=0.1)
lim = [m["y_test"].min(), m["y_test"].max()]
ax.plot(lim, lim, "k--")
ax.set(title="Figure 7. Predicted vs actual (dashed = perfect)",
       xlabel="Actual log10 owners", ylabel="Predicted log10 owners")
show(fig, "fig7_pred.png", "fig7")
ai_panel("models", f"{m['results'].to_string()}\n{m['importance'].head(10).to_string()}",
         "Compare these models and explain what the results can and cannot show.")

st.header("6. Conclusions")
st.write("Limitations: owner counts are broad third-party estimates; marketing is not "
         "measured; older games have had longer to gain owners; results show association only.")
note("conclusion", "Your conclusions")
