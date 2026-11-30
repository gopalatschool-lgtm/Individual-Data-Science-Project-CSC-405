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
    """Rule of thumb (Cohen's eta-squared benchmarks applied to epsilon-squared)."""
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
    """Return a list of reasons why an AI-log entry is too thin to count as critical evaluation."""
    out = []
    if e.get("decision") not in ("Accepted", "Modified", "Rejected"):
        out.append("Choose Accepted, Modified or Rejected.")
    if _weak(e.get("summary"), 12):
        out.append("What Groq recommended: summarize its main recommendations in your own "
                   "words (at least 12 words).")
    ev = e.get("evidence") or ""
    if _weak(ev, 12) or not any(ch.isdigit() for ch in ev):
        out.append("Evidence: name what you checked and cite at least one number, table or "
                   "figure (at least 12 words).")
    if _weak(e.get("justification"), 20):
        out.append("Why: explain your reasoning for this decision (at least 20 words). "
                   "'Good' or 'good reason' is not enough.")
    if _weak(e.get("action"), 5):
        out.append("Change made: say what you changed in the project, or what you kept and why.")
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
    s.append(("p", "Objectives: (1) describe how estimated ownership differs across genres, "
              "prices and release years; (2) test associations formally; (3) measure how well "
              "release-time information predicts ownership."))
    s.append(("p", f"Summary: after cleaning, {n:,} games were analyzed. Review counts and "
              "playtime have the strongest monotonic associations with ownership but arise "
              f"after release; genre (epsilon² = {eps:.4f}) and price (rho = {r['Price']:.2f}) "
              f"carry little information alone. The best model, {best}, reached a test R² of "
              f"{b['Test R²']:.3f}, against {lin['Test R²']:.3f} for linear regression, so "
              "release-time information predicts popularity only partially."))

    # ------------------------------------------------------------ 1. Dataset
    s = section("1. Dataset overview")
    s.append(("p", f"Source: Steam Games Dataset (Fronkon Games), {URL}. The file games.csv used "
              f"here has {nraw:,} rows. Its header lists 39 names for 40 data fields because a "
              "comma is missing between Discount and DLC count; repairing it gives 40 columns."))
    s.append(("p", "Correction to the proposal: it reported 88,899 rows and 47 columns. Those "
              "figures do not describe this file and were not produced by any cleaning step "
              f"here. The correct raw size is {nraw:,} rows and 40 columns."))
    s.append(("p", "Target: log10 of the midpoint of the Estimated owners range. It measures "
              "popularity as estimated ownership, not exact sales."))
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
    s.append(("p", f"Playtests ({removed['Playtests']:,}) are not released products. Games with "
              "an owner range of 0 - 0 were removed because they carry no usable ownership "
              "estimate; imputing a value would invent the target. This may bias the sample "
              "away from very new or obscure games."))
    s.append(("h", "Missing values (raw data)"))
    table(s, missing)
    fig, ax = plt.subplots(figsize=(8, 5))
    missing.set_index("Column")["% missing"].sort_values().plot.barh(ax=ax)
    ax.set(title="Missing values by column (raw data)", xlabel="% of raw rows missing",
           ylabel="Column")
    s.append(("fig", save(fig, "fig_missing.png"),
              "Percentage of raw rows with a missing value, for each column that has any.",
              "Missingness is concentrated in text and web fields that the analysis does not "
              "use, so no rows are dropped for it. For the research question this means the "
              "model's inputs are almost complete and the few gaps (genres, languages) are "
              "handled explicitly rather than hidden."))
    s.append(("p", "Treatment: missing genres are labeled Unknown (genre indicators are 0). A "
              "language count of zero is treated as missing and filled with the median, fitted "
              "on training data only. Unused text, URL and score-rank columns are left out."))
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
              "Box plots (log scale) of three skewed variables; points beyond the whiskers "
              "exceed the 1.5 × IQR fence.",
              "All three variables have long upper tails. These are plausible hit games and "
              "premium prices, not clear errors, and hits are exactly what the research "
              "question is about, so they are kept."))
    s.append(("p", "Treatment: outliers are retained, since hits are central to the question. "
              "The target is log-transformed, the tests use ranks, and tree models are less "
              "sensitive to extreme feature values. Price extremes can still affect linear "
              "regression."))
    s.append(("ai", "cleaning", "Critique these cleaning and outlier decisions.",
              f"{log.to_string()}\n{out.to_string()}"))

    # ------------------------------------------------------------ 3. EDA
    s = section("3. Exploratory analysis")
    s.append(("h", "Descriptive statistics (50% is the median)"))
    table(s, desc)
    s.append(("p", f"Ownership is extremely skewed: the median is {df['owners_mid'].median():,.0f} "
              f"but the mean is {df['owners_mid'].mean():,.0f}, and {low:.1f}% of games are in "
              "the lowest bracket."))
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
              "Count of games per owner-range midpoint (log-scaled y axis).",
              f"{low:.1f}% of games fall in the lowest range and very few reach millions of "
              "owners. Popularity is therefore a rare, heavy-tailed outcome, which justifies "
              "the log10 target and rank-based tests."))
    fig, ax = plt.subplots(figsize=(8, 4))
    by_genre["mean"].sort_values().plot.barh(ax=ax)
    ax.set(title="Mean estimated owners by first listed genre", xlabel="Mean estimated owners",
           ylabel="First listed genre")
    s.append(("fig", save(fig, "fig2_genre.png"),
              "Mean estimated owners for each genre with at least 200 games.",
              f"{', '.join(by_genre.index[:3])} have the highest means. Means are pulled up by "
              "a few hits, so compare the medians in the table before ranking genres. For the "
              "research question, genre is related to ownership but the Kruskal-Wallis effect "
              "size (section 4) shows how much."))
    fig, ax = plt.subplots(figsize=(8, 4))
    price["mean"].plot.bar(ax=ax)
    ax.set(title="Mean estimated owners by price band", xlabel="Price band (US dollars)",
           ylabel="Mean estimated owners")
    s.append(("fig", save(fig, "fig3_price.png"),
              "Mean estimated owners within each price band.",
              f"The highest mean is in the {price['mean'].idxmax()} band and the lowest in the "
              f"{price['mean'].idxmin()} band. The pattern is not a straight line and does not "
              "show that changing a price would change ownership; price is one weak signal "
              "among many for the research question."))
    fig, ax = plt.subplots(figsize=(8, 4))
    hb = ax.hexbin(df["Positive"] + 1, df["owners_mid"], xscale="log", yscale="log",
                   gridsize=40, bins="log")
    fig.colorbar(hb, ax=ax, label="Games (log scale)")
    ax.set(title="Positive reviews and estimated owners", xlabel="Positive reviews + 1 (log scale)",
           ylabel="Owner midpoint (log scale)")
    s.append(("fig", save(fig, "fig4_reviews.png"),
              "Hexagonal density plot of positive review counts against estimated owners.",
              "Games with more positive reviews tend to have more owners. Both grow with a "
              "game's audience, so reviews are a consequence as much as a possible driver, "
              "and they cannot be used to predict popularity at release."))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    yearly["count"].plot(ax=axes[0], title="Games per release year", ylabel="Games",
                         xlabel="Release year")
    yearly["mean"].plot(ax=axes[1], title="Mean owners by release year", logy=True,
                        ylabel="Mean owners (log scale)", xlabel="Release year")
    s.append(("fig", save(fig, "fig5_year.png"),
              "Number of releases per year (left) and mean estimated owners per release year "
              "(right).",
              f"Releases grew sharply while mean ownership is {year_dir} in the later half of "
              "the years than in the earlier half. Older games have had more time to gain "
              "owners, older titles still listed may be the more successful ones, and the "
              "latest year is incomplete, so release year partly measures time on sale."))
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
    s.append(("p", "H0 (null hypothesis): ownership has the same distribution in every "
              "first-listed genre group."))
    s.append(("p", "H1 (alternative hypothesis): at least one genre group tends to have higher "
              "or lower ownership than another."))
    s.append(("p", "Why Kruskal-Wallis is appropriate: it compares more than two independent "
              "groups using ranks, without assuming normality or equal variances, so ANOVA is "
              "less suitable for this extremely skewed, binned outcome. Assumption checks: the "
              f"outcome is ordinal; each game is in one group; the {kw['groups']} groups each "
              "have at least 200 games. Games from one developer may not be fully independent, "
              "ties are heavy (SciPy applies a tie correction), and the test is not read as a "
              "comparison of medians."))
    decision = "reject H0" if kw["p"] < 0.05 else "fail to reject H0"
    s.append(("p", f"Result: test statistic H = {kw['H']:.1f}, df = {kw['groups'] - 1}, "
              f"{pf(kw['p'])}, n = {kw['n']:,}, epsilon² = {eps:.4f}. Decision at α = 0.05: "
              f"{decision}."))
    if kw["p"] < 0.001:
        raw_note = ("In this run SciPy returned exactly 0.0, which is this underflow."
                    if kw["p"] == 0.0 else
                    f"In this run SciPy returned p = {kw['p']:.3g}.")
        s.append(("p", "Note on the p-value: SciPy obtains p from the chi-square distribution "
                  "with df degrees of freedom. When H is very large the true p-value is "
                  "smaller than the smallest positive number a computer can store (about "
                  "1e-308), so a printed value of 0.0 is numerical underflow, not a probability "
                  "of exactly zero. A p-value is never exactly zero, so it is reported as "
                  f"p < 0.001. {raw_note}"))
    s.append(("p", f"Effect size: epsilon² = {eps:.4f}, which is {eps_label(eps)} by the rule "
              "of thumb below. Epsilon² = (H − k + 1) / (n − k) estimates the share of "
              f"variability in ownership ranks associated with genre; here about {eps * 100:.1f}%. "
              "Rule of thumb (Cohen's eta-squared benchmarks applied to epsilon-squared): below "
              "0.01 negligible, 0.01 to 0.06 small, 0.06 to 0.14 moderate, 0.14 or more large. "
              f"With n = {kw['n']:,}, even tiny differences are statistically significant, so "
              "the p-value only says the genres are not identical; the effect size says how "
              "much that matters."))
    if eps < 0.06:
        meaning = ("genre differences are real but explain very little of the variation in "
                   "ownership, so genre alone says little about how popular a particular game "
                   "will be")
    else:
        meaning = "genre explains a substantial share of the variation in ownership ranks"
    s.append(("p", f"Interpretation: {meaning}. No post-hoc test was run, so no specific pair "
              "of genres is claimed to differ."))

    s.append(("h", "Spearman correlations with estimated owners"))
    s.append(("p", "For each variable, H0: rho = 0 (no monotonic association). H1: rho ≠ 0. "
              "Spearman uses ranks, so it suits skewed and ordinal data with outliers. It "
              "assumes paired, independent observations and describes monotonic patterns only. "
              "Four tests are run, so the Bonferroni level is 0.05 / 4 = 0.0125."))
    show_sp = sp.copy()
    for col in ["Spearman rho", "CI low", "CI high"]:
        show_sp[col] = show_sp[col].map("{:.3f}".format)
    show_sp["p-value"] = sp["p-value"].map(pf)
    show_sp["Reject H0"] = (sp["p-value"] < 0.0125).map({True: "Yes", False: "No"})
    table(s, show_sp)
    s.append(("p", "Effect size: rho itself is the effect size (rule of thumb: |rho| below 0.1 "
              "negligible, 0.1 to 0.3 weak, 0.3 to 0.5 moderate, 0.5 or more strong)."))
    for _, row in sp.iterrows():
        direction = "positive" if row["Spearman rho"] > 0 else "negative"
        verdict = "rejects H0" if row["p-value"] < 0.0125 else "does not reject H0"
        s.append(("p", f"{row['Variable']}: rho = {row['Spearman rho']:.2f} (95% CI "
                  f"{row['CI low']:.2f} to {row['CI high']:.2f}), a "
                  f"{rho_label(row['Spearman rho'])} {direction} monotonic association; the "
                  f"test {verdict} at the Bonferroni level."))
    s.append(("p", "Interpretation: review counts and playtime rise with ownership because "
              "larger audiences write more reviews of both kinds and play more in total, so "
              "negative reviews are not a sign of failure. Price has "
              f"a {rho_label(r['Price'])} association ({r['Price']:.2f}); any small p-value "
              "reflects the large sample, not a large effect. None of these results shows "
              "causation."))
    s.append(("ai", "statistics", "Interpret these results, with effect sizes and limits.",
              f"Kruskal-Wallis: H={kw['H']:.1f}, {pf(kw['p'])}, groups=first listed genre, "
              f"epsilon^2={eps:.4f}\n{show_sp.to_string(index=False)}"))

    # ------------------------------------------------------------ 5. ML
    s = section("5. Machine learning")
    s.append(("p", "Task: regression on log10 owners. Linear Regression is the interpretable "
              "baseline. Random Forest and Gradient Boosting can capture non-linear effects and "
              "interactions. A mean predictor is included as a reference."))
    s.append(("p", f"Features ({len(a.FEATURES)}): " + ", ".join(a.FEATURES) + "."))
    s.append(("p", "Feature selection and leakage: only information broadly known at release is "
              "used. Reviews, playtime, peak players, recommendations and scores are excluded "
              "because they arise after release and reflect popularity itself. Tags, DLC count, "
              "achievements, categories, developers and publishers are also left out. Caveat: "
              "price, languages and genres are values at data collection and may have changed "
              "after release, so some leakage may remain."))
    s.append(("p", f"Preprocessing and split: genres become 0/1 indicators; platforms are 0/1; "
              f"median imputation sits inside each pipeline. Random 80/20 split, seed 42 "
              f"({m['n_train']:,} train, {m['n_test']:,} test). Stratification is not applied "
              "to this continuous target. The best model is chosen by 3-fold cross-validation "
              "on training data. Hyperparameters were set in advance and not tuned."))
    s.append(("ai", "features", "Evaluate this feature selection for data leakage.",
              f"Features: {a.FEATURES}. Excluded: reviews, playtime, peak CCU, "
              "recommendations, scores, tags, DLC count, achievements, developers."))
    s.append(("ai", "model_choice", "Suggest and justify models and metrics for this task.",
              f"Regression, {m['n_train']:,} training rows, {len(a.FEATURES)} features, skewed "
              "binned target."))

    s.append(("h", "Model performance (baseline and advanced models)"))
    results = m["results"].copy()
    table(s, results.round(3))
    s.append(("p", "Metrics: R² is the share of variance in log10 owners explained (0 equals "
              "always predicting the training mean; negative is worse than that). MAE is the "
              "average absolute error in log10 owners; 10^MAE is the typical multiplicative "
              "error in owners. RMSE is also in log10 units and penalizes large errors more."))
    for name, rw in res.iterrows():
        s.append(("p", f"{name}: cross-validated R² {rw['CV R² (train)']:.3f}; test R² "
                  f"{rw['Test R²']:.3f}; MAE {rw['Test MAE (log10)']:.3f} (typical error "
                  f"about {10 ** rw['Test MAE (log10)']:.1f}× in owners); RMSE "
                  f"{rw['Test RMSE (log10)']:.3f}."))
    gap = abs(b["CV R² (train)"] - b["Test R²"])
    s.append(("h", "Which model performed best, and why"))
    s.append(("p", f"{best} performed best. It had the highest cross-validated R² among the "
              "three real models (selection used training data only) and was then confirmed on "
              f"the untouched test set: R² {b['Test R²']:.3f}, MAE {b['Test MAE (log10)']:.3f}, "
              f"RMSE {b['Test RMSE (log10)']:.3f}. It improves on the mean predictor (R² "
              f"{dummy['Test R²']:.3f}) by {b['Test R²'] - dummy['Test R²']:.3f} and on linear "
              f"regression by {b['Test R²'] - lin['Test R²']:+.3f} R² "
              f"({lin['Test MAE (log10)'] - b['Test MAE (log10)']:+.3f} lower MAE). The "
              f"cross-validated and test R² differ by {gap:.3f}, "
              + ("so the result is stable and not an artifact of one split."
                 if gap < 0.02 else
                 "a gap large enough that the test score should be read with caution.")))
    if best != "Linear Regression (baseline)":
        s.append(("p", "Likely reason: tree ensembles can capture non-linear effects and "
                  "interactions (for example, a genre may matter differently depending on "
                  "release year or price) that a linear model cannot. The improvement over "
                  "linear regression suggests some such structure exists, but it is modest, "
                  "so most of the variation in popularity is not captured by these features. "
                  "Linear regression remains useful for its interpretability."))
    else:
        s.append(("p", "Likely reason: the extra flexibility of tree ensembles did not help, "
                  "suggesting the release-time effects are mostly additive and weak."))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    res["Test R²"].plot.barh(ax=axes[0], title="Test R² (higher is better)", xlabel="R²")
    res["Test MAE (log10)"].plot.barh(ax=axes[1], title="Test MAE (lower is better)",
                                      xlabel="MAE (log10 owners)")
    axes[0].set_ylabel("Model")
    axes[1].set_ylabel("")
    axes[1].set_yticklabels([])
    fig.suptitle("Model comparison on the held-out test set")
    s.append(("fig", save(fig, "fig_models.png"),
              "Test-set R² (left) and mean absolute error in log10 owners (right) for the "
              "reference, baseline and advanced models.",
              f"{best} performs best: R² {b['Test R²']:.3f}, MAE {b['Test MAE (log10)']:.3f}, "
              f"RMSE {b['Test RMSE (log10)']:.3f}. That MAE corresponds to a typical error of "
              f"a factor of about {factor:.1f} in owners. For the research question: release "
              "information beats guessing the average, but not by much."))
    fig, ax = plt.subplots(figsize=(8, 5))
    imp.head(10).sort_values().plot.barh(ax=ax)
    ax.set(title=f"Permutation importance: {best}",
           xlabel="Drop in R² when the feature is shuffled", ylabel="Feature")
    s.append(("fig", save(fig, "fig6_importance.png"),
              "How much test-sample R² falls when each feature is randomly shuffled (top ten).",
              f"The largest are {top}. Importance shows what the model relies on, not what "
              "causes popularity. Release year partly measures time on sale, and successful "
              "games may add languages later."))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(m["y_test"], m["pred"], s=5, alpha=0.1)
    lim = [m["y_test"].min(), m["y_test"].max()]
    ax.plot(lim, lim, "k--")
    ax.set(title="Predicted against actual log10 owners (dashed line = perfect)",
           xlabel="Actual log10 owners", ylabel="Predicted log10 owners")
    s.append(("fig", save(fig, "fig7_pred.png"), f"Test-set predictions from {best}.",
              "Predictions are compressed toward the middle: the biggest hits are strongly "
              "under-predicted. The model is not suitable for forecasting hit games, which "
              "is the answer to the 'can we predict' half of the research question."))

    s.append(("h", "Limitations of predicting popularity from release-time features"))
    s.append(("p", f"1. Limited explanatory power. A test R² of {b['Test R²']:.3f} leaves about "
              f"{(1 - b['Test R²']) * 100:.0f}% of the variance in log owners unexplained, and "
              f"the typical error is a factor of about {factor:.1f} in owners."))
    s.append(("p", "2. Missing drivers. Marketing spend, publisher and franchise reputation, "
              "wishlists, press and streamer coverage, quality and word of mouth strongly "
              "influence popularity but are not in the release-time features."))
    s.append(("p", "3. Coarse features. Genre flags and counts are crude descriptions of what a "
              "game is; tags, art style, scope and developer history are not used."))
    s.append(("p", f"4. Hits are under-predicted. Among the {int(tail.sum()):,} test games in "
              f"the top {tail.mean() * 100:.1f}% of ownership (log10 owners ≥ {cut:.2f}), the "
              f"average actual value is {tail_actual:.2f} but the average prediction is "
              f"{tail_pred:.2f}, about {10 ** (tail_actual - tail_pred):.0f} times too low."))
    s.append(("p", "5. Possible residual leakage. Price, languages and genres were recorded at "
              "collection time and may differ from release time; successful games tend to add "
              "languages later."))
    s.append(("p", "6. Noisy target. Owner ranges are broad third-party estimates; midpoints add "
              "measurement error and cap how well any model can score."))
    s.append(("p", "7. Random split. Training and test games come from the same years, so the "
              "score does not show how well future releases would be predicted."))
    s.append(("p", "8. Prediction is not causation. Feature importance does not mean changing "
              "a feature would change popularity."))
    s.append(("ai", "models", "Compare these models; what can and cannot be concluded?",
              f"{results.to_string(index=False)}\n{imp.head(10).to_string()}"))

    # ------------------------------------------------------------ 6. Conclusions
    s = section("6. Conclusions")
    s.append(("h", "Answer to the research question"))
    s.append(("p", f"{QUESTION}"))
    s.append(("p", "Short answer: popularity is clearly associated with audience-driven "
              "measures such as review counts and playtime, only weakly with genre and price, "
              "and is predictable from release-time information only to a limited degree."))
    s.append(("h", "Findings"))
    s.append(("p", f"1. Review counts and playtime. Spearman rho with estimated owners is "
              f"{r['Positive']:.2f} for positive reviews ({rho_label(r['Positive'])}), "
              f"{r['Negative']:.2f} for negative reviews ({rho_label(r['Negative'])}) and "
              f"{r['Average playtime forever']:.2f} for average playtime "
              f"({rho_label(r['Average playtime forever'])}). These develop alongside "
              "popularity, so they describe popular games rather than explain or predict them."))
    s.append(("p", f"2. Genre. The Kruskal-Wallis test rejects H0 (H = {kw['H']:.1f}, "
              f"{pf(kw['p'])}) but epsilon² = {eps:.4f} is {eps_label(eps)}: genre accounts "
              f"for about {eps * 100:.1f}% of rank variability. {', '.join(by_genre.index[:3])} "
              "have the highest mean ownership, but means are driven by a few hits."))
    s.append(("p", f"3. Price. The monotonic association is {rho_label(r['Price'])} "
              f"(rho = {r['Price']:.2f}). Mean ownership differs across price bands, highest in "
              f"{price['mean'].idxmax()} and lowest in {price['mean'].idxmin()}, but this does "
              "not show that price changes cause ownership to change."))
    s.append(("p", f"4. Prediction at release. {best} explains about {b['Test R²'] * 100:.0f}% "
              f"of the variance in log ownership on unseen games (linear regression: "
              f"{lin['Test R²'] * 100:.0f}%; mean predictor: {dummy['Test R²'] * 100:.0f}%), "
              f"with a typical error of about {factor:.1f}× in owners. Its most important "
              f"features are {', '.join(imp.index[:3])}."))
    s.append(("p", f"5. Hits are not predictable with these features. The top "
              f"{tail.mean() * 100:.1f}% of test games are under-predicted by about "
              f"{10 ** (tail_actual - tail_pred):.0f} times on average."))
    s.append(("p", "Overall: the objective of identifying associations was met. Accurate "
              "prediction, especially of hits, was not achieved with release-time features; "
              "most variation in popularity is left unexplained, which points to unmeasured "
              "factors such as marketing, community and quality."))
    s.append(("h", "Limitations and sources of bias"))
    s.append(("p", "Owner values are broad third-party estimates; midpoints add measurement "
              "error. Removing games without an estimate may cause selection bias. Older games "
              "have had longer to gain owners. Using only the first listed genre in the test "
              "simplifies multi-genre games. A random split does not test forecasting of future "
              "releases. Marketing and community activity are not measured. The study is "
              "observational."))
    s.append(("h", "Future work"))
    s.append(("p", "Use a time-based split; collect launch-date prices and languages; add "
              "marketing, wishlist and developer-history data computed only from earlier games; "
              "tune hyperparameters; compare ordinal models; run post-hoc genre comparisons."))
    return S