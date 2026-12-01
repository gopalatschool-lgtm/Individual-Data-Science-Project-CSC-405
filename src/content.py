"""Report text, tables and figures, shared by the Streamlit app and the PDF."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import analysis as a

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "figures"
URL = "https://www.kaggle.com/datasets/fronkongames/steam-games-dataset"
TITLE = "What Is Associated with a Game's Popularity on Steam?"
QUESTION = ("What factors are associated with a video game's success on Steam, and can we "
            "predict its popularity using information available at release?")
PROJECT = ("Project context: Steam games dataset. Target = log10 of the midpoint of the "
           "estimated owner range (a binned third-party estimate). Positive and Negative are "
           "counts of user reviews, not sentiment scores. Analysis is observational.")

# Every topic that has an AI panel in the app (and a section in the PDF).
AI_TOPICS = ["missing", "cleaning", "visualization", "test_choice", "statistics",
             "features", "model_choice", "models"]
GENERIC = {"good", "good reason", "ok", "okay", "fine", "yes", "agree", "makes sense",
           "correct", "right", "no", "none"}


# ---------------------------------------------------------------- helpers
def save(fig, name):
    FIGS.mkdir(exist_ok=True)
    fig.tight_layout()
    path = FIGS / name
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def pf(p):
    """Format a p-value. Values below 0.001 (including an underflowed 0.0) become p < 0.001."""
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def eps_label(e):
    """Rough descriptive label only. The cut-offs are borrowed from common eta-squared
    conventions; they are not an established standard for epsilon-squared, so the report
    always shows the epsilon-squared value itself next to the label."""
    e = abs(e)
    return "negligible" if e < 0.01 else "small" if e < 0.06 else "moderate" if e < 0.14 else "large"


def rho_label(r):
    """Rule of thumb for |rho| (Cohen, 1988 style cut-offs)."""
    r = abs(r)
    return "negligible" if r < 0.1 else "weak" if r < 0.3 else "moderate" if r < 0.5 else "strong"


def _weak(text, min_words):
    t = (text or "").strip()
    return t.lower().strip(" .!") in GENERIC or len(t.split()) < min_words


def ai_problems(e):
    """Flag AI evaluation entries that lack real substance or evidence."""
    out = []
    if e.get("decision") not in ("Accepted", "Modified", "Rejected"):
        out.append("Pick Accepted, Modified, or Rejected.")
    if _weak(e.get("summary"), 12):
        out.append("Summarize the main points Groq recommended in your own words.")
    ev = e.get("evidence") or ""
    if _weak(ev, 12) or not any(ch.isdigit() for ch in ev):
        out.append("Cite actual numbers, tables, or figures from the report as evidence.")
    if _weak(e.get("justification"), 20):
        out.append("Explain why you accepted, modified, or rejected the advice and what holds up or doesn't.")
    if _weak(e.get("action"), 5):
        out.append("Note what you changed in the project—or what you left as-is and why.")
    return out


def build():
    """Return a list of (section title, blocks)."""
    raw = a.load_raw()
    df, log = a.clean(raw)
    out = a.outlier_table(df)
    kw = a.kruskal_by_genre(df)
    sp = a.spearman_table(df)
    m = a.train_models(df)
    res = m["results"].set_index("Model")
    imp = m["importance"]
    n, nraw = len(df), len(raw)
    r = sp.set_index("Variable")["Spearman rho"]
    eps = kw["epsilon_squared"]
    removed = dict(zip(log["Step"], log["Removed"]))
    counts = raw.isna().sum()
    missing = pd.DataFrame({"Column": counts.index, "Missing": counts.values,
                            "% missing": (counts.values / nraw * 100).round(2)})
    missing = missing[missing["Missing"] > 0].sort_values("Missing", ascending=False)
    cols = ["owners_mid", "Price", "Positive", "Negative", "Average playtime forever"]
    desc = df[cols].describe().T.round(1)
    desc.insert(0, "Variable", desc.index)
    by_genre = (df.groupby("primary_genre")["owners_mid"].agg(["count", "median", "mean"])
                .query("count >= 200").sort_values("mean", ascending=False))
    bands = pd.cut(df["Price"], [-0.01, 0, 5, 10, 20, 40, float("inf")],
                   labels=["Free", "$0.01-5", "$5-10", "$10-20", "$20-40", "$40+"])
    price = df.groupby(bands, observed=True)["owners_mid"].agg(["count", "median", "mean"])
    yearly = df.groupby("release_year")["owners_mid"].agg(["count", "median", "mean"])
    low = (df["owners_mid"] == df["owners_mid"].min()).mean() * 100
    best = m["best"]
    b, lin = res.loc[best], res.loc["Linear Regression (baseline)"]
    dummy = res.loc["Mean predictor (reference)"]
    # MAE is in log10 units, so 10**MAE is a multiplicative error factor on the owners scale.
    factor = 10 ** b["Test MAE (log10)"]
    top = ", ".join(f"{k} ({v:.3f})" for k, v in imp.head(3).items())
    half = len(yearly) // 2
    year_dir = "lower" if yearly["mean"].iloc[half:].mean() < yearly["mean"].iloc[:half].mean() \
        else "higher"

    # Tail behaviour of the best model: how badly are the biggest hits under-predicted?
    yt, pr = np.asarray(m["y_test"]), np.asarray(m["pred"])
    cut = np.quantile(yt, 0.95)
    tail = yt >= cut
    tail_actual, tail_pred = yt[tail].mean(), pr[tail].mean()
    # Direct hit-identification check: flag the model's own top 5% of predictions and see
    # how many of them are actual top-5% games (precision) and how many actual hits it finds (recall).
    flagged = pr >= np.quantile(pr, 0.95)
    hits_found = int((flagged & tail).sum())
    precision = hits_found / max(int(flagged.sum()), 1)
    recall = hits_found / max(int(tail.sum()), 1)

    S = []

    def section(title):
        S.append((title, []))
        return S[-1][1]

    def table(blocks, frame):
        blocks.append(("table", frame.copy()))

    def named(frame, label):
        out_ = frame.round(1).reset_index()
        out_.columns = [label] + list(frame.columns)
        return out_

    # ------------------------------------------------------------ Overview
    s = section("Overview")
    s.append(("p", f"Research question: {QUESTION}"))
    s.append(("p", "Goals: (1) see how estimated ownership varies by genre, price, and release year; "
              "(2) run formal association tests; (3) check how well release-related details "
              "predict ownership."))
    s.append(("p", f"Summary: after cleaning, {n:,} games remained. Review counts and playtime "
              "track closely with ownership, though both build up after release. Genre "
              f"(epsilon² = {eps:.4f}) and price (rho = {r['Price']:.2f}) showed relatively weak "
              f"relationships with estimated ownership. {best} had the top test R² at "
              f"{b['Test R²']:.3f} (vs. {lin['Test R²']:.3f} for linear regression). The "
              "prediction results show that release-related information is useful, but it leaves "
              "most differences in game popularity unexplained."))

    # ------------------------------------------------------------ 1. Dataset
    s = section("1. Dataset overview")
    s.append(("p", f"Source: Steam Games Dataset (Fronkon Games), {URL}. The games.csv file here has "
              f"{nraw:,} rows. Its header lists 39 column names for 40 fields because a comma is "
              "missing between Discount and DLC count—fixing that gives 40 columns."))
    s.append(("p", "Target: log10 of the midpoint of the Estimated owners range. That reflects estimated "
              "ownership brackets, not exact sales numbers."))
    defs = [("Estimated owners", "Owner range; source of the target"), ("Price", "US dollars"),
            ("Release date", "Gives release year and month"),
            ("Genres", "Comma-separated list; one indicator per major genre"),
            ("Supported languages", "Used as a count of languages"),
            ("Windows / Mac / Linux", "Platform support"), ("Required age", "Age rating"),
            ("Positive / Negative", "Counts of user reviews"),
            ("Average playtime forever", "Average playtime, in minutes"),
            ("Peak CCU", "Peak concurrent users")]
    table(s, pd.DataFrame(defs, columns=["Variable", "Meaning"]))
    types = raw.dtypes.astype(str)
    table(s, pd.DataFrame({"Column": types.index, "Data type": types.values}))

    # ------------------------------------------------------------ 2. Cleaning
    s = section("2. Cleaning, missing values and outliers")
    table(s, log)
    s.append(("p", f"Playtests ({removed['Playtests']:,}) aren't full releases, so they come out. "
              "Rows with an owner range of 0 - 0 have no usable ownership estimate and are dropped "
              "rather than imputed, since guessing them would make up the target. That likely skews "
              "the sample a bit away from brand-new or very obscure titles."))
    s.append(("h", "Missing values (raw data)"))
    table(s, missing)
    fig, ax = plt.subplots(figsize=(8, 5))
    missing.set_index("Column")["% missing"].sort_values().plot.barh(ax=ax)
    ax.set(title="Missing values by column (raw data)", xlabel="% of raw rows missing",
           ylabel="Column")
    s.append(("fig", save(fig, "fig_missing.png"),
              "Share of raw rows missing a value for each column with any missingness.",
              "Most missing values sit in text and web columns we don't use anyway, so we don't "
              "drop rows over them. For our question, model inputs are nearly complete, and the "
              "few gaps we do see (like genres and languages) get handled directly."))
    s.append(("p", "How we handle them: missing genres get marked as Unknown (genre flags stay 0). A "
              "language count of 0 is treated as missing and filled with the training-set median. "
              "Unused text, URL, and score-rank columns stay out."))
    s.append(("ai", "missing", "Evaluate this missing-value treatment and suggest changes.",
              missing.to_string(index=False)))
    s.append(("h", "Outliers (1.5 × IQR rule)"))
    table(s, out.round(2))
    fig, axes = plt.subplots(1, 3, figsize=(9, 4))
    for ax, col in zip(axes, ["Price", "owners_mid", "Positive"]):
        ax.boxplot(df[col] + 1)
        ax.set(yscale="log", title=col, ylabel="value + 1 (log scale)", xticks=[],
               xlabel="All games")
    fig.suptitle("Outliers in price, estimated owners and positive reviews")
    s.append(("fig", save(fig, "fig_outliers.png"),
              "Log-scale box plots for three skewed columns; points past the whiskers sit outside "
              "the 1.5 × IQR fence.",
              "All three have heavy upper tails. Those spikes look like real hit games and higher "
              "price points rather than data bugs—and hits are the whole point of the question—so "
              "we keep them."))
    s.append(("p", "How we handle them: we keep outliers since big hits matter to the question. We "
              "log-transform the target, use rank-based tests, and lean on tree models that handle "
              "skew better than plain linear regression, where price extremes can still pull fits."))
    s.append(("ai", "cleaning", "Critique these cleaning and outlier decisions.",
              f"{log.to_string()}\n{out.to_string()}"))

    # ------------------------------------------------------------ 3. EDA
    s = section("3. Exploratory analysis")
    s.append(("h", "Descriptive statistics (50% is the median)"))
    table(s, desc)
    s.append(("p", f"Ownership is heavily skewed: the median sits at {df['owners_mid'].median():,.0f} "
              f"while the mean is {df['owners_mid'].mean():,.0f}, and {low:.1f}% of games land in "
              "the bottom bracket."))
    s.append(("h", "Group-by: first listed genre (groups with at least 200 games)"))
    table(s, named(by_genre, "Genre"))
    s.append(("h", "Group-by: price band"))
    table(s, named(price, "Price band"))

    fig, ax = plt.subplots(figsize=(8, 4))
    vc = df["owners_mid"].value_counts().sort_index()
    ax.bar([f"{v:,.0f}" for v in vc.index], vc.values)
    ax.set(title="Number of games in each estimated-owner range",
           xlabel="Owner range midpoint", ylabel="Games (log scale)", yscale="log")
    ax.tick_params(axis="x", rotation=60)
    s.append(("fig", save(fig, "fig1_owners.png"),
              "Game count per owner-range midpoint on a log y-axis.",
              f"{low:.1f}% of titles sit in the lowest bracket, while only a handful reach millions "
              "of owners. Because popularity is so skewed and heavy-tailed, a log10 target and "
              "rank tests make sense."))
    fig, ax = plt.subplots(figsize=(8, 4))
    by_genre["mean"].sort_values().plot.barh(ax=ax)
    ax.set(title="Mean estimated owners by first listed genre", xlabel="Mean estimated owners",
           ylabel="First listed genre")
    s.append(("fig", save(fig, "fig2_genre.png"),
              "Mean estimated owners across genres with at least 200 games.",
              f"{', '.join(by_genre.index[:3])} top the chart on mean owners. A few blockbuster "
              "outliers lift those averages, so check the medians in the table too. Genre relates "
              "to ownership, and the Kruskal-Wallis effect size in Section 4 shows how strongly."))
    fig, ax = plt.subplots(figsize=(8, 4))
    price["mean"].plot.bar(ax=ax)
    ax.set(title="Mean estimated owners by price band", xlabel="Price band (US dollars)",
           ylabel="Mean estimated owners")
    s.append(("fig", save(fig, "fig3_price.png"),
              "Mean estimated owners across price brackets.",
              f"Mean ownership peaks in the {price['mean'].idxmax()} band and is lowest in "
              f"{price['mean'].idxmin()}. The trend isn't monotonic and doesn't tell us what "
              "repricing a game would do; price is just one weak signal here."))
    fig, ax = plt.subplots(figsize=(8, 4))
    hb = ax.hexbin(df["Positive"] + 1, df["owners_mid"], xscale="log", yscale="log",
                   gridsize=40, bins="log")
    fig.colorbar(hb, ax=ax, label="Games (log scale)")
    ax.set(title="Positive reviews and estimated owners", xlabel="Positive reviews + 1 (log scale)",
           ylabel="Owner midpoint (log scale)")
    s.append(("fig", save(fig, "fig4_reviews.png"),
              "Log-log hexbin plot comparing positive review counts against estimated owners.",
              "Higher positive review counts line up with higher ownership. Since both grow as "
              "more players buy and play a game, reviews are partly a downstream result rather "
              "than something we can observe at launch."))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    yearly["count"].plot(ax=axes[0], title="Games per release year", ylabel="Games",
                         xlabel="Release year")
    yearly["mean"].plot(ax=axes[1], title="Mean owners by release year", logy=True,
                        ylabel="Mean owners (log scale)", xlabel="Release year")
    s.append(("fig", save(fig, "fig5_year.png"),
              "Releases per year (left) and log-scale mean estimated owners per year (right).",
              f"Release volume climbed fast while mean ownership is {year_dir} in the second half "
              "of the timeline than the first. Older games have had longer to accumulate owners, "
              "survivorship may favor older hits still listed, and the final year is partial, so "
              "release year partly reflects exposure time."))
    s.append(("ai", "visualization", "Which visualizations best answer the research question, "
              "and what is misleading in the current ones?",
              "Charts: owner distribution (log), mean owners by genre, mean owners by price "
              f"band, reviews vs owners hexbin, yearly trends.\n{price.to_string()}\n"
              f"{by_genre.to_string()}"))

    # ------------------------------------------------------------ 4. Statistics
    s = section("4. Statistical analysis")
    s.append(("ai", "test_choice", "Which statistical tests suit these questions? Consider "
              "assumptions.", f"Target is binned and skewed; {low:.1f}% in lowest bin. "
              "Questions: do genres differ; are price, reviews and playtime associated with it?"))

    s.append(("h", "Kruskal-Wallis test across genres (significance level α = 0.05)"))
    s.append(("p", "H0 (null hypothesis): every first-listed genre group shares the same "
              "ownership distribution."))
    s.append(("p", "H1 (alternative hypothesis): at least one genre group tends to have higher or "
              "lower ownership than the others."))
    s.append(("p", "I used the Kruskal-Wallis test because ownership is heavily skewed and the "
              "analysis compares several genre groups. It lets me compare the groups without "
              "assuming normally distributed ownership values. Each game falls into one group, "
              f"and each of the {kw['groups']} groups has at least 200 games. One caveat is that "
              "games from the same studio aren't strictly independent. The test also isn't a "
              "direct comparison of medians."))
    decision = "reject H0" if kw["p"] < 0.05 else "fail to reject H0"
    s.append(("p", f"Result: H = {kw['H']:.1f}, df = {kw['groups'] - 1}, {pf(kw['p'])}, "
              f"n = {kw['n']:,}, epsilon² = {eps:.4f}. At α = 0.05, we {decision}."))
    if kw["p"] < 0.001:
        raw_note = ("Here SciPy returned 0.0 because of underflow."
                    if kw["p"] == 0.0 else
                    f"Here SciPy returned p = {kw['p']:.3g}.")
        s.append(("p", f"About the p-value: the chi-square tail is evaluated with {kw['groups'] - 1} "
                  "degrees of freedom. With a very large H, the exact p-value can fall below the "
                  "smallest positive float (~1e-308) and print as 0.0. That is underflow, not an "
                  f"exact probability of zero, so I report p < 0.001 instead. {raw_note}"))
    s.append(("p", f"Effect size: epsilon² = {eps:.4f}, so genre lines up with roughly "
              f"{eps * 100:.1f}% of the rank variation in ownership (epsilon² = (H − k + 1) / "
              "(n − k)). As a very rough guide I borrowed eta-squared style cut-offs "
              f"(under 0.01 negligible, under 0.06 small), which would call this {eps_label(eps)}. "
              "Those cut-offs are only a rule of thumb for epsilon-squared, so the value itself "
              f"matters more than the label. With n = {kw['n']:,}, even tiny shifts become "
              "statistically significant, so the p-value says the genres aren't identical while "
              "epsilon² shows how big the gap is."))
    if eps < 0.06:
        meaning = ("genre differences exist, but they account for little of the spread in "
                   "ownership, so genre alone won't tell you much about a game's popularity")
    else:
        meaning = "genre accounts for a meaningful share of the rank variation in ownership"
    s.append(("p", f"Takeaway: {meaning}. Because I didn't run post-hoc pairwise tests, I don't "
              "claim specific genre pairs differ."))

    s.append(("h", "Spearman correlations with estimated owners"))
    s.append(("p", "For each variable, H0: rho = 0 (no monotonic association) against H1: rho ≠ 0. "
              "I used Spearman correlation because the ownership estimates are skewed and contain "
              "many extreme values. It measures whether two variables generally rise or fall "
              "together without requiring a linear relationship. Across four tests, the "
              "Bonferroni threshold is 0.05 / 4 = 0.0125."))
    show_sp = sp.copy()
    for col in ["Spearman rho", "CI low", "CI high"]:
        show_sp[col] = show_sp[col].map("{:.3f}".format)
    show_sp["p-value"] = sp["p-value"].map(pf)
    show_sp["Reject H0"] = (sp["p-value"] < 0.0125).map({True: "Yes", False: "No"})
    table(s, show_sp)
    s.append(("p", "Effect size: rho itself measures strength (rough cutoffs: |rho| < 0.1 negligible, "
              "0.1 to < 0.3 weak, 0.3 to < 0.5 moderate, >= 0.5 strong)."))
    for _, row in sp.iterrows():
        direction = "positive" if row["Spearman rho"] > 0 else "negative"
        verdict = "rejects H0" if row["p-value"] < 0.0125 else "fails to reject H0"
        s.append(("p", f"{row['Variable']}: rho = {row['Spearman rho']:.2f} (95% CI "
                  f"{row['CI low']:.2f} to {row['CI high']:.2f}), a "
                  f"{rho_label(row['Spearman rho'])} {direction} monotonic link; it {verdict} "
                  "at the Bonferroni cutoff."))
    s.append(("p", "Takeaway: review counts and playtime move up with ownership because bigger "
              "player bases generate more reviews (positive and negative) and more total hours "
              "played, so negative reviews aren't simply a sign of a flop. Price has a "
              f"{rho_label(r['Price'])} correlation ({r['Price']:.2f}); low p-values mostly reflect "
              "sample size rather than strong effects, and correlation isn't causation."))
    s.append(("ai", "statistics", "Interpret these results, with effect sizes and limits.",
              f"Kruskal-Wallis: H={kw['H']:.1f}, {pf(kw['p'])}, groups=first listed genre, "
              f"epsilon^2={eps:.4f}\n{show_sp.to_string(index=False)}"))

    # ------------------------------------------------------------ 5. ML
    s = section("5. Machine learning")
    s.append(("p", "Setup: predicting log10 owners. Linear Regression gives an interpretable baseline; "
              "Random Forest and Gradient Boosting add non-linearity and feature interactions; a "
              "mean predictor serves as a basic reference."))
    s.append(("p", f"Features ({len(a.FEATURES)}): " + ", ".join(a.FEATURES) + ". These are "
              "release-related features: they are meant to represent what is known around launch, "
              "but see the scrape-time caveat below."))
    s.append(("p", "Leakage check: I stick to details broadly known around release. Reviews, "
              "playtime, peak concurrent users, recommendations, and review scores are left out "
              "because they accumulate after release and reflect popularity itself. Tags, DLC "
              "count, achievements, categories, developers, and publishers are excluded too. One "
              "important caveat: price, languages, and genres come from scrape time and may have "
              "changed after launch, so I can't claim every input was available at launch and some "
              "leakage is possible."))
    s.append(("p", f"Prep and split: genres and platforms are encoded as 0/1 indicators, and "
              f"median imputation runs inside each pipeline. I use a random 80/20 split with seed "
              f"42 ({m['n_train']:,} train, {m['n_test']:,} test), without stratifying a continuous "
              "target. Model selection uses 3-fold CV on the training set with fixed hyperparameters "
              "rather than tuning."))
    s.append(("ai", "features", "Evaluate this feature selection for data leakage.",
              f"Features: {a.FEATURES}. Excluded: reviews, playtime, peak CCU, "
              "recommendations, scores, tags, DLC count, achievements, developers."))
    s.append(("ai", "model_choice", "Suggest and justify models and metrics for this task.",
              f"Regression, {m['n_train']:,} training rows, {len(a.FEATURES)} features, skewed "
              "binned target."))

    s.append(("h", "Model performance (baseline and advanced models)"))
    results = m["results"].copy()
    table(s, results.round(3))
    s.append(("p", "Metrics: R² is the share of log10 owner variance explained (0 matches the "
              "training mean; below 0 is worse). MAE is mean absolute error in log10 units; "
              "10^MAE converts it to a multiplicative error factor on the original ownership "
              "scale. RMSE is also in log10 units and penalizes big misses harder."))
    for name, rw in res.iterrows():
        s.append(("p", f"{name}: CV R² {rw['CV R² (train)']:.3f}; test R² {rw['Test R²']:.3f}; "
                  f"MAE {rw['Test MAE (log10)']:.3f} (a multiplicative error factor of about "
                  f"{10 ** rw['Test MAE (log10)']:.1f} on the ownership scale); "
                  f"RMSE {rw['Test RMSE (log10)']:.3f}."))
    gap = abs(b["CV R² (train)"] - b["Test R²"])
    s.append(("h", "Which model performed best, and why"))
    s.append(("p", f"{best} came out on top. It led the real models on training CV R² and held "
              f"up on the test set with R² {b['Test R²']:.3f}, MAE {b['Test MAE (log10)']:.3f}, "
              f"and RMSE {b['Test RMSE (log10)']:.3f}. That beats the mean predictor's R² "
              f"({dummy['Test R²']:.3f}) by {b['Test R²'] - dummy['Test R²']:.3f} and edges out "
              f"linear regression by {b['Test R²'] - lin['Test R²']:+.3f} R² "
              f"({lin['Test MAE (log10)'] - b['Test MAE (log10)']:+.3f} MAE). The {gap:.3f} "
              "gap between CV and test R² means "
              + ("the score holds steady rather than looking like a fluke of one split."
                 if gap < 0.02 else
                 "it's worth treating the test number with some caution.")))
    if best != "Linear Regression (baseline)":
        s.append(("p", "The ensemble model performed better than linear regression, which suggests "
                  "some relationships in the data may not be linear. However, the improvement was "
                  "fairly small, so the extra model complexity did not solve the main prediction "
                  "problem: most of the variance is still unexplained. Linear regression remains "
                  "easier to interpret."))
    else:
        s.append(("p", "The extra flexibility of the tree models didn't improve on linear "
                  "regression, which suggests the release-related signals are weak and mostly "
                  "additive."))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    res["Test R²"].plot.barh(ax=axes[0], title="Test R² (higher is better)", xlabel="R²")
    res["Test MAE (log10)"].plot.barh(ax=axes[1], title="Test MAE (lower is better)",
                                      xlabel="MAE (log10 owners)")
    axes[0].set_ylabel("Model")
    axes[1].set_ylabel("")
    axes[1].set_yticklabels([])
    fig.suptitle("Model comparison on the held-out test set")
    s.append(("fig", save(fig, "fig_models.png"),
              "Held-out test R² (left) and log10 MAE (right) across the reference, baseline, "
              "and ensemble models.",
              f"{best} leads with test R² {b['Test R²']:.3f}, MAE {b['Test MAE (log10)']:.3f}, "
              f"and RMSE {b['Test RMSE (log10)']:.3f}. The MAE corresponds to a multiplicative "
              f"error factor of about {factor:.1f} on the original ownership scale. Release-related "
              "details beat guessing the average, just not by a wide margin."))
    fig, ax = plt.subplots(figsize=(8, 5))
    imp.head(10).sort_values().plot.barh(ax=ax)
    ax.set(title=f"Permutation importance: {best}",
           xlabel="Drop in R² when the feature is shuffled", ylabel="Feature")
    s.append(("fig", save(fig, "fig6_importance.png"),
              "Top ten features ranked by how much test R² drops when shuffled.",
              f"Top drivers here are {top}. Permutation importance shows what the model leans "
              "on, not what causes success—release year partly tracks time on the store, and "
              "hits often gain languages later."))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(m["y_test"], m["pred"], s=5, alpha=0.1)
    lim = [m["y_test"].min(), m["y_test"].max()]
    ax.plot(lim, lim, "k--")
    ax.set(title="Predicted against actual log10 owners (dashed line = perfect)",
           xlabel="Actual log10 owners", ylabel="Predicted log10 owners")
    s.append(("fig", save(fig, "fig7_pred.png"), f"Test-set predictions from {best}.",
              "Predictions shrink toward the middle and come out too low for the biggest hits. "
              "The model picks up a modest signal, but it underestimates the games that end up "
              "most successful."))

    s.append(("h", "Limitations of predicting popularity from release-related features"))
    s.append(("p", f"1. Low variance explained. A test R² of {b['Test R²']:.3f} leaves around "
              f"{(1 - b['Test R²']) * 100:.0f}% of log10 owner variance unexplained. The MAE "
              f"corresponds to a multiplicative error factor of about {factor:.1f} on the "
              "ownership scale."))
    s.append(("p", "2. Missing real-world drivers. Marketing spend, publisher/franchise clout, "
              "wishlists, press/streamer buzz, game quality, and word of mouth matter a lot and "
              "aren't in these release-related columns."))
    s.append(("p", "3. Blunt features. Genre flags and basic counts are rough summaries; tags, art "
              "direction, scope, and past studio track records aren't included."))
    s.append(("p", f"4. Big hits get pulled down. Across the {int(tail.sum()):,} test games in "
              f"the top {tail.mean() * 100:.1f}% of ownership (log10 owners >= {cut:.2f}), actual "
              f"mean log10 owners is {tail_actual:.2f} vs. {tail_pred:.2f} predicted, a gap of "
              f"roughly {10 ** (tail_actual - tail_pred):.0f}× on the ownership scale. As a more "
              "direct check, I flagged the model's own top 5% of predictions: "
              f"precision is {precision:.2f} and recall is {recall:.2f} for finding the actual "
              "top 5% of games."))
    s.append(("p", "5. Possible scrape-time leakage. Price, languages, and genres reflect when the "
              "dataset was collected, not necessarily launch day, and bigger hits tend to add "
              "languages over time."))
    s.append(("p", "6. Noisy target brackets. Estimated owners come in wide third-party ranges, "
              "so midpoints add noise and cap achievable accuracy."))
    s.append(("p", "7. Random train/test split. Train and test rows span the same years, so this "
              "doesn't test forward-in-time forecasting on upcoming releases."))
    s.append(("p", "8. Prediction isn't causation. A feature ranking high in importance doesn't "
              "mean changing it would boost ownership."))
    s.append(("ai", "models", "Compare these models; what can and cannot be concluded?",
              f"{results.to_string(index=False)}\n{imp.head(10).to_string()}"))

    # ------------------------------------------------------------ 6. Conclusions
    s = section("6. Conclusions")
    s.append(("h", "Findings"))
    s.append(("p", f"1. Review counts and playtime. These have the strongest association with "
              f"ownership. Spearman rho is {r['Positive']:.2f} for positive reviews "
              f"({rho_label(r['Positive'])}), {r['Negative']:.2f} for negative reviews "
              f"({rho_label(r['Negative'])}) and {r['Average playtime forever']:.2f} for "
              f"average playtime ({rho_label(r['Average playtime forever'])}). They measure "
              "existing player engagement, so they are not information available before release."))

    s.append(("p", f"2. Genre. Genre has a statistically significant relationship with "
              f"ownership (H = {kw['H']:.1f}, {pf(kw['p'])}), but the effect is small: "
              f"epsilon² = {eps:.4f}, about {eps * 100:.1f}% of rank variability "
              f"(a rough label of '{eps_label(eps)}'). {', '.join(by_genre.index[:3])} have the "
              "highest mean ownership, but genre alone says little about a game's success."))

    s.append(("p", f"3. Price. Price has a {rho_label(r['Price'])} relationship with "
              f"ownership (rho = {r['Price']:.2f}). Mean ownership is highest in the "
              f"{price['mean'].idxmax()} band and lowest in {price['mean'].idxmin()}, but this "
              "does not show that price determines popularity."))

    s.append(("p", f"4. Prediction at release. {best} performs better than linear regression "
              f"and the mean baseline, with a test R² of {b['Test R²']:.2f} on unseen games "
              f"(linear regression: {lin['Test R²']:.2f}; mean predictor: {dummy['Test R²']:.2f}). "
              f"Its MAE corresponds to a multiplicative error factor of about {factor:.1f} on "
              f"the ownership scale. The most important features are "
              f"{', '.join(imp.index[:3])}. Release-related features carry some useful signal, "
              "but not enough for accurate ownership estimates."))

    s.append(("p", f"5. Major hits. The model substantially underestimates ownership among the "
              f"most successful games: in the top {tail.mean() * 100:.1f}% of test games, "
              f"predicted ownership is about {10 ** (tail_actual - tail_pred):.0f} times too low "
              f"on average. Flagging the model's own top 5% of predictions gives precision "
              f"{precision:.2f} and recall {recall:.2f} for the actual top 5%, so the available "
              "features do not separate hits from ordinary releases well."))

    s.append(("p", "Overall conclusion. Player engagement is far more strongly associated with "
              "Steam ownership than genre or price, but engagement is only observable after "
              "release. Using release-related features alone, the model explains a limited share "
              "of popularity and underestimates the biggest hits. Factors such as marketing, game "
              "quality and word of mouth probably matter a lot, but they are not measured here."))

    s.append(("h", "Limitations and sources of bias"))
    s.append(("p", "Owner values are broad third-party estimates; using their midpoints "
              "introduces measurement error. Removing games without ownership estimates may "
              "cause selection bias. Older games have had more time to accumulate owners. "
              "Using only the first listed genre simplifies multi-genre games. A random "
              "train-test split does not evaluate forecasting of future releases. Price, "
              "languages and genres come from scrape time, not necessarily launch. Marketing, "
              "community activity and game quality are not directly measured. Finally, the "
              "observational design identifies associations rather than causal relationships."))

    s.append(("h", "Future work"))
    s.append(("p", "Future research should use a time-based train-test split to better "
              "simulate predictions of upcoming releases. Additional features should include "
              "launch-date prices, supported languages, marketing activity, wishlists and "
              "developer publishing history, using only information available before release. "
              "Hyperparameter tuning, alternative prediction models and post-hoc genre "
              "comparisons could further improve the analysis."))
    s.append(("p", "GitHub repository: https://github.com/gopalatschool-lgtm/Individual-Data-Science-Project-CSC-405/tree/main"))

    return S