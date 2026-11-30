"""Data cleaning, statistics and modelling for the Steam project."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "games.csv"
GENRES = ["Indie", "Action", "Casual", "Adventure", "Simulation", "Strategy", "RPG",
          "Early Access", "Free To Play", "Sports", "Racing", "Massively Multiplayer"]
# Only information that is (mostly) known when a game is released.
FEATURES = (["Price", "release_year", "release_month", "Required age", "Windows",
             "Mac", "Linux", "n_languages", "n_genres"]
            + [f"genre_{g}" for g in GENRES])


def load_raw(path=DATA_PATH):
    cols = pd.read_csv(path, nrows=0).columns.tolist()
    if "DiscountDLC count" in cols:  # missing comma in the source header
        i = cols.index("DiscountDLC count")
        cols[i:i + 1] = ["Discount", "DLC count"]
    return pd.read_csv(path, header=0, names=cols, index_col=False)


def owner_midpoint(s):
    parts = s.str.replace(",", "").str.split(" - ", expand=True).astype(float)
    return parts.mean(axis=1)


def clean(raw):
    """Return (clean data, log of rows removed at each step)."""
    log = [("Raw data", 0, len(raw), "Header repaired: Discount / DLC count")]

    def step(df, mask, name, why):
        out = df[mask]
        log.append((name, len(df) - len(out), len(out), why))
        return out

    df = step(raw, ~raw.duplicated("AppID"), "Duplicate AppID",
              "Same game listed twice. Duplicate names are kept.")
    df = step(df, ~df["Name"].fillna("").str.contains(r"\bplaytest\b", case=False),
              "Playtests", "Test builds are not released products")
    df = df.assign(owners_mid=owner_midpoint(df["Estimated owners"]))
    df = step(df, df["owners_mid"] > 0, "Owners '0 - 0' or missing",
              "No ownership estimate to predict")
    dates = pd.to_datetime(df["Release date"], format="mixed", errors="coerce")
    df = df.assign(release_date=dates)
    df = step(df, df["release_date"].notna(), "Unreadable release date",
              "Release year is a model feature")
    df = df.copy()
    df["log_owners"] = np.log10(df["owners_mid"])
    df["release_year"] = df["release_date"].dt.year
    df["release_month"] = df["release_date"].dt.month
    df["n_languages"] = df["Supported languages"].fillna("").str.count(r"'[^']+'")
    df.loc[df["n_languages"] == 0, "n_languages"] = np.nan  # imputed inside the pipeline
    lists = df["Genres"].fillna("").map(lambda s: [g for g in s.split(",") if g])
    df["n_genres"] = lists.str.len()
    df["primary_genre"] = lists.str[0].fillna("Unknown")
    for g in GENRES:
        df[f"genre_{g}"] = lists.map(lambda x: int(g in x))
    return df, pd.DataFrame(log, columns=["Step", "Removed", "Remaining", "Justification"])


def outlier_table(df):
    rows = []
    for c in ["Price", "owners_mid", "Peak CCU", "Positive", "Negative",
              "Average playtime forever"]:
        q1, q3 = df[c].quantile([0.25, 0.75])
        hi = q3 + 1.5 * (q3 - q1)
        rows.append((c, hi, int((df[c] > hi).sum()), (df[c] > hi).mean() * 100, df[c].max()))
    return pd.DataFrame(rows, columns=["Column", "IQR upper fence", "Count above",
                                       "% above", "Maximum"])


def kruskal_by_genre(df, min_n=200):
    groups = [g["log_owners"].values for _, g in df.groupby("primary_genre") if len(g) >= min_n]
    h, p = stats.kruskal(*groups)
    n, k = sum(map(len, groups)), len(groups)
    return {"H": h, "p": p, "groups": k, "n": n, "epsilon_squared": (h - k + 1) / (n - k)}


def spearman_table(df):
    rows = []
    for c in ["Price", "Positive", "Negative", "Average playtime forever"]:
        rho, p = stats.spearmanr(df[c], df["owners_mid"])
        n = len(df)  # approximate 95% CI (Fisher z, Bonett-Wright standard error)
        half = 1.96 * np.sqrt((1 + rho ** 2 / 2) / (n - 3))
        lo, hi = np.tanh(np.arctanh(rho) + np.array([-half, half]))
        rows.append((c, rho, lo, hi, p, n))
    return pd.DataFrame(rows, columns=["Variable", "Spearman rho", "CI low", "CI high", "p-value", "n"])


def train_models(df, seed=42):
    X, y = df[FEATURES].astype(float), df["log_owners"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=seed)
    models = {
        "Mean predictor (reference)": DummyRegressor(),
        "Linear Regression (baseline)": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=20,
                                               n_jobs=2, random_state=seed),
        "Gradient Boosting": GradientBoostingRegressor(random_state=seed),
    }
    cv = KFold(3, shuffle=True, random_state=seed)
    rows, fitted, preds = [], {}, {}
    for name, model in models.items():
        # The imputer sits inside the pipeline, so it only learns from training folds.
        pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("model", model)])
        cv_r2 = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="r2").mean()
        pipe.fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        rows.append((name, cv_r2, r2_score(yte, pred), mean_absolute_error(yte, pred),
                     mean_squared_error(yte, pred) ** 0.5))
        fitted[name], preds[name] = pipe, pred
    res = pd.DataFrame(rows, columns=["Model", "CV R² (train)", "Test R²", "Test MAE (log10)", "Test RMSE (log10)"])
    best = res.iloc[1:].sort_values("CV R² (train)", ascending=False)["Model"].iloc[0]
    sample = Xte.sample(min(5000, len(Xte)), random_state=seed)
    imp = permutation_importance(fitted[best], sample, yte.loc[sample.index],
                                 n_repeats=5, random_state=seed)
    importance = pd.Series(imp.importances_mean, index=FEATURES).sort_values(ascending=False)
    return {"results": res, "best": best, "importance": importance,
            "y_test": yte, "pred": preds[best], "n_train": len(Xtr), "n_test": len(Xte)}
