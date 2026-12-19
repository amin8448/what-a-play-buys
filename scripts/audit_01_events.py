"""Audit part 1: shot, closeout and pick events across the 10 published games.

Reads only the dynamic events JSON, game metadata and the season aggregates.
Tracking files are not opened. Writes reports/audit_01_events.md.

Run: uv run python scripts/audit_01_events.py
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from analytics_cup import io
from analytics_cup import shots as sh
from analytics_cup.paths import GAME_IDS, REPORTS_DIR
from analytics_cup.stats import (
    adjusted_r2,
    binary_metrics,
    make_rate_table,
    wilson_interval,
)

SEED = 20260921
random.seed(SEED)
np.random.seed(SEED)

OUT_PATH = REPORTS_DIR / "audit_01_events.md"
SPARSE_CELL = 30  # below this many shots a coverage cell is flagged as sparse


# ---------------------------------------------------------------------------
# Markdown helpers
# ---------------------------------------------------------------------------
class Report:
    """Accumulates markdown sections and writes them once at the end."""

    def __init__(self) -> None:
        self.parts: list[str] = []

    def h(self, level: int, text: str) -> None:
        self.parts.append(f"\n{'#' * level} {text}\n")

    def p(self, text: str) -> None:
        self.parts.append(text + "\n")

    def table(self, df: pd.DataFrame, floatfmt: str = ".3f", index: bool = False) -> None:
        if df.empty:
            self.parts.append("_(empty)_\n")
            return
        # object dtype keeps integer columns as integers in mixed tables
        self.parts.append(df.astype(object).to_markdown(index=index, floatfmt=floatfmt) + "\n")

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.parts), encoding="utf-8")


def rate_table(df: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    """make_rate_table with the interval formatted as a single column."""
    t = make_rate_table(df, by)
    t["wilson_95"] = [f"[{lo:.3f}, {hi:.3f}]" for lo, hi in zip(t["ci_low"], t["ci_high"])]
    return t.drop(columns=["ci_low", "ci_high"])


def missingness(df: pd.DataFrame) -> pd.DataFrame:
    """Null count and share per column; empty lists count as missing."""
    rows = []
    for col in df.columns:
        s = df[col]
        is_list = s.map(lambda v: isinstance(v, list)).any()
        if is_list:
            miss = s.map(lambda v: v is None or (isinstance(v, list) and len(v) == 0) or (not isinstance(v, list) and pd.isna(v)))
        else:
            miss = s.isna()
        rows.append(
            {
                "field": col,
                "dtype": "list" if is_list else str(s.dtype),
                "missing": int(miss.sum()),
                "missing_pct": 100 * miss.mean(),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------
def section_counts(r: Report, s: pd.DataFrame, chances: pd.DataFrame) -> None:
    r.h(2, "1. Shot counts per game")
    r.p(
        "Definitions. `FGA` = not (fouled and missed), the FIBA box-score convention; "
        "fouled makes (and-ones) stay in. `usable_a` = FGA in a chance with "
        "`chances.usable == True` (qualityIndex >= 3). `usable_b` (headline) = "
        "`usable_a`, `shotType != heave`, region not backcourt or far, and "
        "`closestDefDist` not null. Blocked shots stay in as misses."
    )
    g = s.groupby("gameId")
    t = pd.DataFrame(
        {
            "raw_rows": g.size(),
            "fouled_make": g["fouled_make"].sum(),
            "fouled_miss": g["fouled_miss"].sum(),
            "fga": g["is_fga"].sum(),
            "chance_usable": g["chance_usable"].sum(),
            "usable_a": g["usable_a"].sum(),
            "heave_or_far": (g.apply(lambda d: (d["shotType"].eq("heave") | d["region"].isin(["backcourt", "far"])).sum())),
            "null_def_dist": g["closestDefDist"].apply(lambda x: x.isna().sum()),
            "usable_b": g["usable_b"].sum(),
        }
    )
    t.loc["total"] = t.sum()
    t = t.astype(int).reset_index()
    r.table(t)
    r.p(
        f"Headline: {int(s['usable_b'].sum())} shots in the `usable_b` sample "
        f"out of {len(s)} raw rows ({int(s['is_fga'].sum())} FGA)."
    )

    r.h(3, "1a. Chance quality index")
    ch = chances.groupby("qualityIndex").size().rename("chances")
    sq = s.groupby("chance_quality").size().rename("shots")
    fq = s[s["is_fga"]].groupby("chance_quality").size().rename("fga")
    t = pd.concat([ch, sq, fq], axis=1).fillna(0).astype(int).reset_index().rename(columns={"index": "qualityIndex"})
    r.table(t)
    n_unmatched = int(s["chance_usable"].isna().sum())
    r.p(f"Shots whose `chanceId` is missing from `chances`: {n_unmatched}.")

    r.h(3, "1b. Special shot types")
    tips = s["complexShotType"].eq("tip")
    no_touch = ~s["touch_found"]
    no_touch_def = s["touch_found"] & s["touch_defenderId"].isna()
    no_touch_loc = s["touch_found"] & s["touch_closestDefLoc"].isna()
    t = pd.DataFrame(
        {
            "flag": [
                "complexShotType == tip",
                "touchId null or touch not found",
                "touch found, touch.defenderId null",
                "touch found, touch.closestDefLoc null",
                "blocked (outcome-determined contestLevel)",
                "shotType == heave",
                "region backcourt or far",
            ],
            "all_rows": [int(x.sum()) for x in (tips, no_touch, no_touch_def, no_touch_loc, s["blocked"], s["shotType"].eq("heave"), s["region"].isin(["backcourt", "far"]))],
            "in_usable_b": [int((x & s["usable_b"]).sum()) for x in (tips, no_touch, no_touch_def, no_touch_loc, s["blocked"], s["shotType"].eq("heave"), s["region"].isin(["backcourt", "far"]))],
        }
    )
    r.table(t)
    r.h(3, "1c. Shots with no touch context, by complex shot type (all rows)")
    r.table(
        pd.crosstab(s["complexShotType"].fillna("null"), no_touch.map({True: "no_touch", False: "touch"}))
        .reset_index()
        .sort_values("no_touch", ascending=False),
        floatfmt=".0f",
    )
    r.p(
        "`contestLevel == blocked` is assigned from the outcome (the shot was blocked), "
        "so it is not a pre-release predictor. Blocked shots are kept as misses; the "
        "contest level for modeling must come from defender geometry, not this label."
    )


def section_make_rates(r: Report, s: pd.DataFrame) -> None:
    u = s[s["usable_b"]]
    r.h(2, "2. Make rates on the usable_b sample")
    r.p(f"n = {len(u)}. Overall make rate {u['outcome'].mean():.3f}, Wilson 95% {wilson_interval(int(u['outcome'].sum()), len(u))}.")
    r.h(3, "2a. By raw region (primary)")
    r.table(rate_table(u, "region"))
    r.h(3, "2b. By provisional zone (mapping is an assumption, not documented)")
    m = pd.DataFrame({"region": list(sh.REGION_TO_ZONE), "zone": list(sh.REGION_TO_ZONE.values())})
    r.table(m)
    r.table(rate_table(u, "zone"))
    r.h(3, "2c. By contest level")
    r.table(rate_table(u, "contestLevel"))
    r.h(3, "2d. By shot type")
    r.table(rate_table(u, "shotType"))
    r.h(3, "2e. By complex shot type")
    r.table(rate_table(u, "complexShotType"))
    r.h(3, "2f. By two or three")
    r.table(rate_table(u, "three"))
    r.h(3, "2g. By closest defender distance (feet)")
    bins = [0, 2, 4, 6, 8, 12, np.inf]
    labels = ["[0,2)", "[2,4)", "[4,6)", "[6,8)", "[8,12)", "12+"]
    u = u.assign(def_dist_bin=pd.cut(u["closestDefDist"], bins=bins, labels=labels, right=False))
    t = rate_table(u, "def_dist_bin")
    t["def_dist_bin"] = pd.Categorical(t["def_dist_bin"], categories=labels, ordered=True)
    r.table(t.sort_values("def_dist_bin"))
    r.h(3, "2h. Contest level by closest defender distance (counts)")
    r.table(pd.crosstab(u["def_dist_bin"], u["contestLevel"]).reset_index(), floatfmt=".0f")


def section_shot_quality(r: Report, s: pd.DataFrame) -> None:
    r.h(2, "3. SkillCorner shotQuality field")
    u = s[s["usable_b"]]
    r.p(
        f"Missing on {int(s['shotQuality'].isna().sum())} of {len(s)} raw rows and "
        f"{int(u['shotQuality'].isna().sum())} of {len(u)} usable_b rows."
    )
    d = u["shotQuality"].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).to_frame().T
    r.table(d, floatfmt=".2f")
    q = u.dropna(subset=["shotQuality"]).copy()
    q["sq_decile"] = pd.qcut(q["shotQuality"], 10, labels=False, duplicates="drop") + 1
    t = make_rate_table(q, "sq_decile")
    rng = q.groupby("sq_decile")["shotQuality"].agg(["min", "max", "mean"]).reset_index()
    t = t.merge(rng, on="sq_decile").sort_values("sq_decile")
    t["mean_sq_as_rate"] = t["mean"] / 100
    t["wilson_95"] = [f"[{lo:.3f}, {hi:.3f}]" for lo, hi in zip(t["ci_low"], t["ci_high"])]
    t = t[["sq_decile", "min", "max", "mean_sq_as_rate", "attempts", "makes", "make_rate", "wilson_95"]]
    r.h(3, "3a. Make rate by shotQuality decile (calibration check)")
    r.p("If shotQuality is a calibrated make probability on a 0 to 100 scale, `mean_sq_as_rate` should sit inside the Wilson interval of `make_rate`.")
    r.table(t)
    r.h(3, "3b. shotQuality by contest level")
    r.table(q.groupby("contestLevel")["shotQuality"].agg(["count", "mean", "std", "min", "max"]).reset_index(), floatfmt=".2f")


# ---------------------------------------------------------------------------
# 3c and 3d: what explains shotQuality and how well it predicts makes
# ---------------------------------------------------------------------------
FEATURE_SETS: list[tuple[str, list[str], list[str]]] = [
    ("(1) distance + three", ["distance"], ["three"]),
    ("(2) + complexShotType", ["distance"], ["three", "complexShotType"]),
    ("(3) + closestDefDist", ["distance", "closestDefDist"], ["three", "complexShotType"]),
    (
        "(4) + catchAndShoot, dribblesBefore, shotClock, releaseTime",
        ["distance", "closestDefDist", "dribblesBefore", "shotClock", "releaseTime"],
        ["three", "complexShotType", "catchAndShoot"],
    ),
    (
        "(5) + contestLevel (blocked set aside)",
        ["distance", "closestDefDist", "dribblesBefore", "shotClock", "releaseTime"],
        ["three", "complexShotType", "catchAndShoot", "contestLevel"],
    ),
]


def _design(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    """Scaled numeric columns plus one-hot categoricals with the first level dropped."""
    return ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), categorical),
        ]
    )


def _prep(df: pd.DataFrame, categorical: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in categorical:
        out[c] = out[c].astype(str)
    return out


def section_shot_quality_drivers(r: Report, s: pd.DataFrame) -> None:
    r.h(3, "3c. What explains shotQuality (usable_b sample)")
    u = s[s["usable_b"]].copy()
    rows = []
    n_full = len(u)
    for label, numeric, categorical in FEATURE_SETS:
        d = u.dropna(subset=numeric + categorical)
        if "contestLevel" in categorical:
            d = d[d["contestLevel"].ne("blocked")]
        d = _prep(d, categorical)
        pipe = Pipeline([("design", _design(numeric, categorical)), ("ols", LinearRegression())])
        pipe.fit(d[numeric + categorical], d["shotQuality"])
        pred = pipe.predict(d[numeric + categorical])
        p = pipe.named_steps["design"].transform(d[numeric + categorical]).shape[1]
        r2 = r2_score(d["shotQuality"], pred)
        resid = d["shotQuality"] - pred
        rows.append(
            {
                "feature_set": label,
                "n": len(d),
                "slopes": p,
                "r2": r2,
                "adj_r2": adjusted_r2(r2, len(d), p),
                "resid_sd": float(resid.std(ddof=p + 1)),
            }
        )
    ols = pd.DataFrame(rows)
    r.p(f"OLS in-sample fit. Sets (1) to (3) use all {n_full} usable_b shots. Set (4) drops rows with a null in any of its fields. Set (5) also sets blocked shots aside. shotQuality SD on the full sample: {u['shotQuality'].std():.2f}.")
    r.table(ols, floatfmt=".3f")

    # Flexible upper bound on set (4): gradient boosting, 5-fold CV grouped by game.
    _, numeric, categorical = FEATURE_SETS[3]
    d = _prep(u.dropna(subset=numeric + categorical), categorical)
    x = d[numeric + categorical]
    y = d["shotQuality"].to_numpy()
    oof = np.zeros(len(d))
    fold_r2 = []
    for train, test in GroupKFold(n_splits=5).split(x, y, groups=d["gameId"]):
        pipe = Pipeline(
            [
                ("design", _design(numeric, categorical)),
                ("hgb", HistGradientBoostingRegressor(random_state=SEED)),
            ]
        )
        pipe.fit(x.iloc[train], y[train])
        oof[test] = pipe.predict(x.iloc[test])
        fold_r2.append(r2_score(y[test], oof[test]))
    cv_r2 = r2_score(y, oof)
    resid_sd = float(np.std(y - oof, ddof=1))
    r.table(
        pd.DataFrame(
            {
                "model": ["HistGradientBoostingRegressor, defaults, set (4)"],
                "n": [len(d)],
                "cv_r2_pooled": [cv_r2],
                "cv_r2_fold_mean": [float(np.mean(fold_r2))],
                "cv_r2_fold_min": [float(np.min(fold_r2))],
                "oof_resid_sd": [resid_sd],
            }
        ),
        floatfmt=".3f",
    )
    ols3 = ols.loc[2, "r2"]
    ols4 = ols.loc[3, "r2"]
    r.p(
        f"Reading. Location and shot type alone explain about {100 * ols.loc[1, 'r2']:.0f}% of shotQuality; "
        f"adding closest defender distance at release lifts that to {100 * ols3:.0f}%, and the remaining "
        f"release-time fields to {100 * ols4:.0f}% (linear). A boosted model on the same fields reaches "
        f"{100 * cv_r2:.0f}% out of sample, so roughly {100 * (1 - cv_r2):.0f}% of the variance in "
        f"shotQuality (residual SD about {resid_sd:.0f} points on a 0 to 100 scale) is not a function "
        "of the snapshot fields in the shots table. Whatever fills that gap is either defender geometry "
        "beyond distance (angle, height, motion, help), shooter identity, or model noise. That is the "
        "room a trajectory-based contest feature has to work in; it does not mean the room is empty."
    )


def _cell_mean_predictor(train: pd.DataFrame, test: pd.DataFrame, min_cell: int = 10) -> pd.Series:
    """region x shotType cell mean, falling back to region mean then overall mean."""
    overall = train["outcome"].mean()
    cell = train.groupby(["region", "shotType"])["outcome"].agg(["mean", "size"])
    cell = cell[cell["size"] >= min_cell]["mean"]
    region = train.groupby("region")["outcome"].mean()
    keys = list(zip(test["region"], test["shotType"]))
    pred = pd.Series([cell.get(k, np.nan) for k in keys], index=test.index)
    pred = pred.fillna(test["region"].map(region)).fillna(overall)
    return pred.astype(float)


def section_shot_quality_as_predictor(r: Report, s: pd.DataFrame) -> pd.Series:
    r.h(3, "3d. shotQuality as a make predictor (usable_b, leave-one-game-out)")
    u = s[s["usable_b"]].copy()
    _, numeric, categorical = FEATURE_SETS[2]
    u = _prep(u, categorical)
    preds = {
        "(a) overall make rate": pd.Series(np.nan, index=u.index),
        "(b) region x shotType cell mean, min 10, region fallback": pd.Series(np.nan, index=u.index),
        "(c) logistic regression on set (3)": pd.Series(np.nan, index=u.index),
        "(d) SkillCorner shotQuality / 100": u["shotQuality"] / 100,
    }
    for train, test in LeaveOneGroupOut().split(u, groups=u["gameId"]):
        tr, te = u.iloc[train], u.iloc[test]
        preds["(a) overall make rate"].iloc[test] = tr["outcome"].mean()
        preds["(b) region x shotType cell mean, min 10, region fallback"].iloc[test] = _cell_mean_predictor(tr, te).to_numpy()
        pipe = Pipeline(
            [
                ("design", _design(numeric, categorical)),
                ("logit", LogisticRegression(max_iter=1000, random_state=SEED)),
            ]
        )
        pipe.fit(tr[numeric + categorical], tr["outcome"].astype(int))
        preds["(c) logistic regression on set (3)"].iloc[test] = pipe.predict_proba(te[numeric + categorical])[:, 1]
    rows = []
    for name, p in preds.items():
        m = binary_metrics(u["outcome"], p)
        rows.append({"predictor": name, "n": len(u), **m})
    r.p(
        "(a) to (c) are refit on nine games and scored on the tenth, pooled over the ten folds. "
        "(d) is SkillCorner's score as delivered, clipped to [0.01, 0.99] for the log loss only. "
        "Lower Brier and log loss are better, higher AUC is better. The AUC of (a) is not 0.5 "
        "because the constant changes from fold to fold. Rare complexShotType levels unseen in a "
        "training fold are encoded as all zeros in (c)."
    )
    r.table(pd.DataFrame(rows), floatfmt=".4f")
    return preds["(c) logistic regression on set (3)"]


def _bootstrap_auc(y: np.ndarray, p: np.ndarray, n_boot: int = 1000) -> tuple[float, float]:
    """Percentile 95% interval for the AUC from n_boot resamples of the rows."""
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        vals.append(roc_auc_score(y[idx], p[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _ols_with_se(x: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """OLS with intercept. Returns r2, coefficients and standard errors (intercept first)."""
    xx = np.column_stack([np.ones(len(x)), x])
    beta, *_ = np.linalg.lstsq(xx, y, rcond=None)
    resid = y - xx @ beta
    dof = len(y) - xx.shape[1]
    sigma2 = resid @ resid / dof
    cov = sigma2 * np.linalg.pinv(xx.T @ xx)
    r2 = 1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))
    return float(r2), beta, np.sqrt(np.diag(cov))


def section_inside_shot_quality(r: Report, s: pd.DataFrame, logit_pred: pd.Series) -> None:
    r.h(3, "3e. What is inside shotQuality (usable_b sample)")
    u = s[s["usable_b"]].copy()
    u["logit_c"] = logit_pred

    r.h(4, "3e.1 Discrimination within shot families")
    families = {
        "all shots": pd.Series(True, index=u.index),
        "jumpers (shotType == jumper)": u["shotType"].eq("jumper"),
        "three-pointers": u["three"],
        "layups and dunks (complexShotType)": u["complexShotType"].isin(["layup", "dunk"]),
        "non-rim twos (not three, region != ra)": ~u["three"] & u["region"].ne("ra"),
    }
    rows = []
    for fam, mask in families.items():
        d = u[mask]
        y = d["outcome"].astype(int).to_numpy()
        for name, col in (("shotQuality / 100", d["shotQuality"] / 100), ("logistic (c), LOGO", d["logit_c"])):
            p = col.to_numpy(dtype=float)
            m = binary_metrics(d["outcome"], col)
            lo, hi = _bootstrap_auc(y, p)
            rows.append({"family": fam, "predictor": name, "n": len(d), "make_rate": y.mean(), "brier": m["brier"], "auc": m["auc"], "auc_95": f"[{lo:.3f}, {hi:.3f}]"})
    r.p("AUC interval: percentile bootstrap over rows, 1000 resamples, fixed seed. Within-family AUC asks whether the score ranks shots of the same kind, which is where a contest feature would have to work.")
    r.table(pd.DataFrame(rows), floatfmt=".3f")

    r.h(4, "3e.1b Jumpers only: make rate by contest level and by closest defender distance")
    j = u[u["shotType"].eq("jumper")].copy()
    r.p(f"n = {len(j)} jumpers. This is the baseline any closing-speed tercile table has to be read against.")
    r.table(rate_table(j, "contestLevel"))
    bins = [0, 2, 4, 6, 8, 12, np.inf]
    labels = ["[0,2)", "[2,4)", "[4,6)", "[6,8)", "[8,12)", "12+"]
    j["def_dist_bin"] = pd.cut(j["closestDefDist"], bins=bins, labels=labels, right=False)
    t = rate_table(j, "def_dist_bin")
    t["def_dist_bin"] = pd.Categorical(t["def_dist_bin"], categories=labels, ordered=True)
    r.table(t.sort_values("def_dist_bin"))
    r.h(4, "3e.1c Three-point jumpers only, same two tables")
    j3 = j[j["three"]].copy()
    r.p(f"n = {len(j3)}.")
    r.table(rate_table(j3, "contestLevel"))
    t = rate_table(j3, "def_dist_bin")
    t["def_dist_bin"] = pd.Categorical(t["def_dist_bin"], categories=labels, ordered=True)
    r.table(t.sort_values("def_dist_bin"))

    r.h(4, "3e.2 Is shotQuality shooter-aware?")
    agg = io.load_aggregates("shots")
    agg = agg[~agg["is_total_row"]].copy()
    agg["canon"] = io.canonical_player_id(agg["player_id"], io.load_player_aliases())
    season = agg.groupby("canon")[["attempts", "mades", "three_attempts", "three_mades"]].sum()
    season["season_three_pct"] = 100 * season["three_mades"] / season["three_attempts"]
    season["season_efg_pct"] = 100 * (season["mades"] + 0.5 * season["three_mades"]) / season["attempts"]
    d = u[u["three"]].merge(season, left_on="shooter_canon", right_index=True, how="left")
    n_three = len(d)
    d = d[d["three_attempts"] >= 50]
    n_shooters = d["shooter_canon"].nunique()
    corr = d[["shotQuality", "season_three_pct", "season_efg_pct"]].corr().loc["shotQuality"]
    r.p(
        f"Three-point shots in usable_b: {n_three}. By shooters with at least 50 season three-point "
        f"attempts: {len(d)} shots from {n_shooters} shooters. Season percentages are recomputed from "
        "summed per-team counts (three_mades / three_attempts; efg = (mades + 0.5 three_mades) / attempts)."
    )
    r.table(
        pd.DataFrame(
            {
                "quantity": ["corr(shotQuality, season 3P%)", "corr(shotQuality, season eFG%)"],
                "pearson_r": [corr["season_three_pct"], corr["season_efg_pct"]],
                "n": [len(d), len(d)],
            }
        ),
        floatfmt=".3f",
    )

    _, numeric, categorical = FEATURE_SETS[3]
    dd = _prep(d.dropna(subset=numeric + categorical), categorical)
    design = _design(numeric, categorical).fit(dd[numeric + categorical])
    x_base = design.transform(dd[numeric + categorical])
    y = dd["shotQuality"].to_numpy(dtype=float)
    r2_base, _, _ = _ols_with_se(x_base, y)
    x_plus = np.column_stack([x_base, dd["season_three_pct"].to_numpy(dtype=float)])
    r2_plus, beta, se = _ols_with_se(x_plus, y)
    coef, coef_se = beta[-1], se[-1]
    rows = [
        {"model": "set (4)", "n": len(dd), "r2": r2_base, "coef_season_3P%": np.nan, "se": np.nan, "t": np.nan},
        {"model": "set (4) + season 3P%", "n": len(dd), "r2": r2_plus, "coef_season_3P%": coef, "se": coef_se, "t": coef / coef_se},
    ]
    r.table(pd.DataFrame(rows), floatfmt=".3f")
    sd_3p = dd["season_three_pct"].std()
    verdict = (
        "shotQuality moves with shooter identity"
        if abs(coef / coef_se) > 2
        else "shotQuality does not move with shooter identity beyond what the shot context already carries"
    )
    r.p(
        f"Reading: conditional on the set (4) shot context, one percentage point of season 3P% shifts "
        f"shotQuality by {coef:.2f} points (SE {coef_se:.2f}); one SD of shooter 3P% ({sd_3p:.1f} points) "
        f"shifts it by {coef * sd_3p:.1f} points on a score with SD {u['shotQuality'].std():.0f}. "
        f"R squared moves from {r2_base:.3f} to {r2_plus:.3f}. On this evidence {verdict}. "
        "Qualification: the season percentages include these 10 games (about 4.6% of attempts), which "
        "biases the correlation upward slightly through the shared outcomes, not through shotQuality itself."
    )


def section_missingness(r: Report, s: pd.DataFrame, ev: dict[str, pd.DataFrame]) -> None:
    r.h(2, "4. Missingness per field")
    raw_cols = list(ev["shots"].columns)
    r.h(3, "4a. shots, all raw rows")
    r.table(missingness(s[raw_cols]), floatfmt=".1f")
    r.h(3, "4b. shots, usable_b rows")
    r.table(missingness(s.loc[s["usable_b"], raw_cols]), floatfmt=".1f")
    r.h(3, "4c. closeouts, all rows")
    r.table(missingness(ev["closeouts"]), floatfmt=".1f")
    r.h(3, "4d. Cross-field consistency on shots")
    checks = {
        "closestDefId present, closestDefDist null": int((s["closestDefId"].notna() & s["closestDefDist"].isna()).sum()),
        "closestDefDist present, closestDefId null": int((s["closestDefDist"].notna() & s["closestDefId"].isna()).sum()),
        "contestLevel null": int(s["contestLevel"].isna().sum()),
        "contestLevel null but closestDefDist present": int((s["contestLevel"].isna() & s["closestDefDist"].notna()).sum()),
        "location null": int(s["location"].isna().sum()),
        "location null but region present": int((s["location"].isna() & s["region"].notna()).sum()),
        "contested != (contestLevel in average/plus/blocked)": int((s["contested"].fillna(False).astype(bool) != s["contestLevel"].isin(["average", "plus", "blocked"])).sum()),
        "catchAndShoot != (releaseTime <= 1.5 or complexShotType == catchAndShoot)": int(
            (s["catchAndShoot"].fillna(False).astype(bool) != (s["releaseTime"].le(1.5) | s["complexShotType"].eq("catchAndShoot"))).sum()
        ),
        "blocked != (contestLevel == blocked)": int((s["blocked"] != s["contestLevel"].eq("blocked")).sum()),
        "blocked but blockerId null": int((s["blocked"] & s["blockerId"].isna()).sum()),
        "fouled but foulId null": int((s["fouled"] & s["foulId"].isna()).sum()),
        "assisted but passerId null": int((s["assisted"] & s["passerId"].isna()).sum()),
        "assisted but not assistOpp": int((s["assisted"] & ~s["assistOpp"]).sum()),
        "three but region is a two-point region": int((s["three"] & s["region"].isin(["ra", "key", "left wing two", "right wing two", "middle two", "left corner two", "right corner two"])).sum()),
        "not three but region is a three-point region": int((~s["three"] & s["region"].isin(["left wing three", "right wing three", "middle three", "left corner three", "right corner three"])).sum()),
        "startFrame > endFrame": int((s["startFrame"] > s["endFrame"]).sum()),
        "duplicate shot ids": int(s["id"].duplicated().sum()),
    }
    r.table(pd.DataFrame({"check": list(checks), "rows": list(checks.values())}), floatfmt=".0f")


def section_linkage(r: Report, s: pd.DataFrame, ev: dict[str, pd.DataFrame]) -> None:
    r.h(2, "5. Links from shots to context events")
    r.h(3, "5a. Referential integrity of chanceId")
    chance_ids = set(ev["chances"]["id"])
    rows = []
    for name in ("shots", "closeouts", "picks", "handoffs", "drives", "touches"):
        df = ev[name]
        rows.append({"table": name, "rows": len(df), "chanceId_not_in_chances": int((~df["chanceId"].isin(chance_ids)).sum())})
    touch_ids = set(ev["touches"]["id"])
    for name in ("shots", "closeouts", "picks", "handoffs", "drives"):
        df = ev[name]
        rows.append({"table": name, "rows": len(df), "touchId_null": int(df["touchId"].isna().sum()), "touchId_not_in_touches": int((df["touchId"].notna() & ~df["touchId"].isin(touch_ids)).sum())})
    r.table(pd.DataFrame(rows).fillna(""), floatfmt=".0f")

    r.h(3, "5b. Closeouts linked to shots")
    r.p(
        "Route T: closeout `touchId` equals shot `touchId`. Route C: same chance, "
        "closeout `ballhandlerId` equals `shooterId`, closeout `startFrame` at or "
        "before shot release (latest wins)."
    )
    rows = []
    for label, mask in (("all FGA", s["is_fga"]), ("usable_b", s["usable_b"])):
        d = s[mask]
        both = d["has_closeout_touch"] & d["has_closeout_chance"]
        agree = both & (d["closeout_id_touch"] == d["closeout_id_chance"])
        rows.append(
            {
                "sample": label,
                "shots": len(d),
                "route_T": int(d["has_closeout_touch"].sum()),
                "route_C": int(d["has_closeout_chance"].sum()),
                "either": int(d["has_closeout"].sum()),
                "both": int(both.sum()),
                "both_same_closeout": int(agree.sum()),
                "T_with_bhrAction_shot": int((d["closeout_bhrAction"] == "shot").sum()),
                "T_with_bhrAction_drive": int((d["closeout_bhrAction"] == "drive").sum()),
                "T_with_direct": int(d["closeout_direct"].fillna(False).astype(bool).sum()),
            }
        )
    r.table(pd.DataFrame(rows), floatfmt=".0f")
    co = ev["closeouts"]
    r.p(f"Closeouts overall: {len(co)} rows, bhrAction counts below, and {int(co['direct'].sum())} direct.")
    r.table(co["bhrAction"].value_counts(dropna=False).rename_axis("bhrAction").reset_index(name="closeouts"), floatfmt=".0f")

    r.h(3, "5c. Preceding pick, handoff or drive in the same chance")
    r.p(
        "Routes per action: `touch` = the action carries the shot's touchId; "
        "`actor` = same chance, action before release, shooter is the ball handler, "
        "screener, receiver or setter; `chance` = same chance, action before release, "
        "any actor; `direct` = the actor-route action has direct == True."
    )
    rows = []
    for label, mask in (("all FGA", s["is_fga"]), ("usable_b", s["usable_b"])):
        d = s[mask]
        for name in ("pick", "handoff", "drive"):
            rows.append(
                {
                    "sample": label,
                    "action": name,
                    "shots": len(d),
                    "touch": int(d[f"{name}_touch"].sum()),
                    "actor": int(d[f"{name}_actor"].sum()),
                    "chance": int(d[f"{name}_chance"].sum()),
                    "direct": int(d[f"{name}_direct"].sum()),
                }
            )
    r.table(pd.DataFrame(rows), floatfmt=".0f")
    u = s[s["usable_b"]]
    combo = (
        u["pick_actor"].map({True: "pick", False: ""})
        + u["handoff_actor"].map({True: "+handoff", False: ""})
        + u["drive_actor"].map({True: "+drive", False: ""})
    ).str.strip("+").replace("", "none")
    r.h(3, "5d. Combination of preceding actions (actor route, usable_b)")
    r.table(combo.value_counts().rename_axis("preceding_actions").reset_index(name="shots"), floatfmt=".0f")
    r.h(3, "5e. Drive category for shots linked to a drive (actor route, usable_b)")
    dr = ev["drives"][["id", "category", "endType", "blowby"]].rename(columns={"id": "drive_id"})
    dd = u.merge(dr, on="drive_id", how="inner")
    r.table(pd.crosstab(dd["category"], dd["endType"]).reset_index(), floatfmt=".0f")


def section_shooters(r: Report, s: pd.DataFrame) -> None:
    r.h(2, "6. Shots per shooter (player aliases applied)")
    names = io.roster_names()
    bins = [0, 5, 10, 15, 30, np.inf]
    labels = ["1-4", "5-9", "10-14", "15-29", "30+"]

    def dist(mask: pd.Series, col: str) -> pd.Series:
        return s.loc[mask, col].value_counts()

    rows = []
    for label, mask in (("raw FGA", s["is_fga"]), ("usable_a", s["usable_a"]), ("usable_b", s["usable_b"])):
        c = dist(mask, "shooter_canon")
        b = pd.cut(c, bins=bins, labels=labels, right=False).value_counts().reindex(labels)
        rows.append(
            {
                "sample": label,
                "shooters": len(c),
                **{f"n_{k}": int(v) for k, v in b.items()},
                "ge_15": int((c >= 15).sum()),
                "ge_30": int((c >= 30).sum()),
                "median": float(c.median()),
                "max": int(c.max()),
            }
        )
    r.table(pd.DataFrame(rows), floatfmt=".1f")

    r.h(3, "6a. Top shooters, usable_b")
    c = dist(s["usable_b"], "shooter_canon").rename("usable_b").to_frame()
    c["raw_fga"] = dist(s["is_fga"], "shooter_canon")
    c["makes"] = s[s["usable_b"]].groupby("shooter_canon")["outcome"].sum()
    c = c.reset_index().rename(columns={"index": "playerId", "shooter_canon": "playerId"})
    c = c.sort_values(["usable_b", "playerId"], ascending=[False, True])  # ties broken by player id, independent of the pandas version
    c = c.merge(names[["playerId", "name"]], on="playerId", how="left")
    r.table(c.head(25)[["playerId", "name", "raw_fga", "usable_b", "makes"]], floatfmt=".0f")

    r.h(3, "6b. Shots faced per closest defender, usable_b")
    rows = []
    c = dist(s["usable_b"], "closest_def_canon")
    b = pd.cut(c, bins=bins, labels=labels, right=False).value_counts().reindex(labels)
    rows.append({"defenders": len(c), **{f"n_{k}": int(v) for k, v in b.items()}, "ge_15": int((c >= 15).sum()), "ge_30": int((c >= 30).sum()), "median": float(c.median()), "max": int(c.max())})
    r.table(pd.DataFrame(rows), floatfmt=".1f")


def section_coverage(r: Report, s: pd.DataFrame, ev: dict[str, pd.DataFrame]) -> None:
    r.h(2, "7. Pick and handoff coverage")
    picks = ev["picks"]
    r.p(f"{len(picks)} pick events, {int(picks['direct'].sum())} direct ({100 * picks['direct'].mean():.1f}%). Cells with fewer than {SPARSE_CELL} shots are marked with *.")

    def flag(ct: pd.DataFrame) -> pd.DataFrame:
        return ct.map(lambda v: f"{int(v)}*" if 0 < v < SPARSE_CELL else str(int(v)))

    r.h(3, "7a. bhrDefType x scrDefType, all picks")
    r.table(flag(pd.crosstab(picks["bhrDefType"], picks["scrDefType"], margins=True)).reset_index())
    r.h(3, "7b. bhrDefType x scrDefType, direct picks")
    r.table(flag(pd.crosstab(picks.loc[picks["direct"], "bhrDefType"], picks.loc[picks["direct"], "scrDefType"], margins=True)).reset_index())
    r.h(3, "7c. locationType, all picks")
    r.table(picks["locationType"].value_counts(dropna=False).rename_axis("locationType").reset_index(name="picks"), floatfmt=".0f")

    u = s[s["usable_b"] & s["pick_actor"]]
    r.h(3, "7d. usable_b shots linked to a pick (actor route), by coverage and shooter role")
    r.p(f"{len(u)} shots. Handler shots: {int(u['pick_role'].eq('handler').sum())}, screener shots: {int(u['pick_role'].eq('screener').sum())}.")
    r.table(flag(pd.crosstab(u["bhrDefType"], u["scrDefType"], margins=True)).reset_index())
    r.h(3, "7e. Make rate by bhrDefType (handler shots) and scrDefType (screener shots)")
    r.table(rate_table(u[u["pick_role"].eq("handler")], "bhrDefType"))
    r.table(rate_table(u[u["pick_role"].eq("screener")], "scrDefType"))
    r.h(3, "7f. Contest level of pick-linked shots by bhrDefType (handler shots)")
    r.table(pd.crosstab(u.loc[u["pick_role"].eq("handler"), "bhrDefType"], u.loc[u["pick_role"].eq("handler"), "contestLevel"], margins=True).reset_index(), floatfmt=".0f")

    ho = ev["handoffs"]
    r.h(3, "7g. Handoffs: receiverDefType x setterDefType, all handoffs")
    r.p(f"{len(ho)} handoff events, {int(ho['direct'].sum())} direct.")
    r.table(flag(pd.crosstab(ho["receiverDefType"], ho["setterDefType"], margins=True)).reset_index())


def section_aggregate_consistency(r: Report, s: pd.DataFrame) -> None:
    r.h(2, "8. Subset check against the season shots aggregate")
    r.p(
        "The 10 games are inside the 293-game aggregate, so per player the 10-game "
        "FGA counts must not exceed the season counts. Aliases applied on both sides; "
        "aggregate per-team rows summed per canonical player, total rows excluded."
    )
    agg = io.load_aggregates("shots")
    aliases = io.load_player_aliases()
    agg = agg[~agg["is_total_row"]].copy()
    agg["canon"] = io.canonical_player_id(agg["player_id"], aliases)

    cl_map = {"open": "cl_open_attempts", "light": "cl_light_attempts", "average": "cl_average_attempts", "plus": "cl_plus_attempts", "blocked": "cl_blocked_attempts"}
    cst_map = {
        "catchAndShoot": "cst_catch_and_shoot_attempts",
        "dribblePullUp": "cst_dribble_pull_up_attempts",
        "dunk": "cst_dunk_attempts",
        "floater": "cst_floater_attempts",
        "heave": "cst_heave_attempts",
        "hook": "cst_hook_attempts",
        "layup": "cst_layup_attempts",
        "leaner": "cst_leaner_attempts",
        "lob": "cst_lob_attempts",
        "offMove": "cst_off_move_attempts",
        "postFadeaway": "cst_post_fadeaway_attempts",
        "shakeAndRaise": "cst_shake_and_raise_attempts",
        "stepback": "cst_stepback_attempts",
        "tip": "cst_tip_attempts",
    }
    metric_cols = ["attempts", "fouled_fg_attempts", "fouled_fg_mades", *cl_map.values(), *cst_map.values()]
    season = agg.groupby("canon")[metric_cols].sum()

    f = s[s["is_fga"]]
    ev_counts = pd.DataFrame({"attempts": f.groupby("shooter_canon").size()})
    ev_counts["fouled_fg_attempts"] = s[s["fouled"]].groupby("shooter_canon").size()
    ev_counts["fouled_fg_mades"] = s[s["fouled_make"]].groupby("shooter_canon").size()
    for lvl, col in cl_map.items():
        ev_counts[col] = f[f["contestLevel"].eq(lvl)].groupby("shooter_canon").size()
    for typ, col in cst_map.items():
        ev_counts[col] = f[f["complexShotType"].eq(typ)].groupby("shooter_canon").size()
    ev_counts = ev_counts.fillna(0).astype(int)

    missing_players = sorted(set(ev_counts.index) - set(season.index))
    r.p(f"Shooters in the 10 games with no aggregate row: {len(missing_players)} {missing_players if missing_players else ''}.")

    joined = ev_counts.join(season, how="inner", lsuffix="_10g", rsuffix="_season")
    rows = []
    for col in metric_cols:
        diff = joined[f"{col}_10g"] - joined[f"{col}_season"]
        viol = diff[diff > 0]
        rows.append(
            {
                "metric": col,
                "players_compared": len(joined),
                "sum_10g": int(joined[f"{col}_10g"].sum()),
                "sum_season": int(joined[f"{col}_season"].sum()),
                "share_10g": joined[f"{col}_10g"].sum() / max(1, joined[f"{col}_season"].sum()),
                "violations": len(viol),
                "max_excess": int(viol.max()) if len(viol) else 0,
            }
        )
    r.table(pd.DataFrame(rows), floatfmt=".3f")
    r.p(
        "The events-side `fouled_fg_attempts` counts every fouled shot, makes and misses. "
        "No violation with that count is consistent with the aggregate column including "
        "fouled misses, but a 4.6% subset cannot prove the definition either way."
    )
    viol_rows = []
    for col in metric_cols:
        diff = joined[f"{col}_10g"] - joined[f"{col}_season"]
        for pid in diff[diff > 0].index:
            viol_rows.append({"playerId": pid, "metric": col, "count_10g": int(joined.loc[pid, f"{col}_10g"]), "count_season": int(joined.loc[pid, f"{col}_season"])})
    if viol_rows:
        r.h(3, "8a. Violations")
        r.table(pd.DataFrame(viol_rows), floatfmt=".0f")


def section_sanity(r: Report, s: pd.DataFrame, ev: dict[str, pd.DataFrame]) -> None:
    r.h(2, "9. Sanity checks")
    matches = io.load_matches()
    ft = ev["free_throws"]
    pts_fg = s[s["outcome"]].assign(pts=lambda d: np.where(d["three"], 3, 2)).groupby(["gameId", "offTeamId"])["pts"].sum()
    pts_ft = ft[ft["outcome"]].groupby(["gameId", "offTeamId"]).size()
    pts = (pts_fg.add(pts_ft, fill_value=0)).astype(int).rename("computed").reset_index()
    rows = []
    for _, m in matches.iterrows():
        for side in ("home", "away"):
            tid = m[f"{side}_team.id"]
            got = pts.loc[(pts["gameId"] == m["gameId"]) & (pts["offTeamId"] == tid), "computed"]
            rows.append({"gameId": m["gameId"], "team": m[f"{side}_team.name"], "official": int(m[f"{side}_score"]), "from_events": int(got.iloc[0]) if len(got) else 0})
    t = pd.DataFrame(rows)
    t["diff"] = t["from_events"] - t["official"]
    r.h(3, "9a. Team scores from shots + free throws vs matches.json")
    r.table(t, floatfmt=".0f")
    r.h(3, "9b. Other checks")
    checks = {
        "shots with season != 2025-2026": int(s["season"].ne("2025-2026").sum()),
        "shots with gameId not in GAME_IDS": int((~s["gameId"].isin(GAME_IDS)).sum()),
        "shots per period (1,2,3,4,5+)": str(s["period"].value_counts().sort_index().to_dict()),
        "shots with shotClock null": int(s["shotClock"].isna().sum()),
        "shots with releaseTime null": int(s["releaseTime"].isna().sum()),
        "shots with releaseTime > 24": int(s["releaseTime"].gt(24).sum()),
        "shots with distance > 50 ft": int(s["distance"].gt(50).sum()),
        "shots with closestDefDist > 30 ft": int(s["closestDefDist"].gt(30).sum()),
        "shots whose chance outcome is not FGM/FGM3/FGX/FGX3/FOU": int((~s["chance_outcome"].isin(["FGM", "FGM3", "FGX", "FGX3", "FOU"])).sum()),
        "chances with more than one shot": int((s.groupby("chanceId").size() > 1).sum()),
        "shots in transition chances": int(s["chance_transition"].fillna(False).astype(bool).sum()),
    }
    r.table(pd.DataFrame({"check": list(checks), "value": [str(v) for v in checks.values()]}))
    r.h(3, "9c. Release time and defender distance summaries, usable_b")
    u = s[s["usable_b"]]
    r.table(u[["releaseTime", "closestDefDist", "distance", "dribblesBefore", "shotClock", "shotQuality"]].describe(percentiles=[0.05, 0.5, 0.95]).T.reset_index().rename(columns={"index": "field"}), floatfmt=".2f")


# ---------------------------------------------------------------------------
def main() -> None:
    ev = io.load_all_games()
    s = sh.build_shot_table(ev)
    r = Report()
    r.h(1, "Audit 01: event-level shots, closeouts and picks")
    r.p(
        f"Source: `{len(GAME_IDS)}` dynamic events files plus the season shots aggregate. "
        "Tracking files not read. Generated by `scripts/audit_01_events.py`."
    )
    counts = {k: len(v) for k, v in ev.items()}
    r.table(pd.DataFrame({"table": list(counts), "rows": list(counts.values())}), floatfmt=".0f")
    section_counts(r, s, ev["chances"])
    section_make_rates(r, s)
    section_shot_quality(r, s)
    section_shot_quality_drivers(r, s)
    logit_pred = section_shot_quality_as_predictor(r, s)
    section_inside_shot_quality(r, s, logit_pred)
    section_missingness(r, s, ev)
    section_linkage(r, s, ev)
    section_shooters(r, s)
    section_coverage(r, s, ev)
    section_aggregate_consistency(r, s)
    section_sanity(r, s, ev)
    r.write(OUT_PATH)
    print(f"wrote {OUT_PATH}")
    print(f"raw shots {len(s)}, FGA {int(s['is_fga'].sum())}, usable_a {int(s['usable_a'].sum())}, usable_b {int(s['usable_b'].sum())}")


if __name__ == "__main__":
    main()
