"""Shot mix: which shot family (rim, paint, mid, three) each chain produces.

Sample: half-court shots, coverage group not `excluded` (ice, blitz), shot
clock present. `prepare(chains_df)` builds the analysis frame.

Model. Multinomial logit of family on chain, coverage group (with a
`no pick` level), shot clock at release (0 to 7, 7 to 14, over 14 s) and chance
start type (orb, dead ball, live), additive. Reference outcome `three`;
reference levels in `REFERENCE`.

Adjusted shares. For each chain, the predicted family shares standardized to
the pooled half-court mix of shot clock and start type: every shot's clock and
start values are kept, the chain is set to the chain of interest and coverage
takes each level with the chain's own observed frequency; predictions are
averaged. The adjusted-minus-raw difference therefore measures only the
situation mix. `none_orb` and `none_set` are defined by the chance start type,
so they cannot be standardized over it: they get raw shares only
(`NOT_ADJUSTABLE`). A per-chain average of each chain's own fitted
probabilities would not do: with chain dummies it reproduces the raw shares
exactly.

Intervals. Adjusted shares: nonparametric bootstrap over shots, stratified by
chain, refitting the model each time (near-separated cells make the asymptotic
covariance unreliable). Raw shares: Jeffreys Dirichlet-multinomial intervals,
the Beta marginals of Dirichlet(counts + 1/2).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import beta

FAMILIES = ["three", "rim", "paint", "mid"]  # first is the reference outcome
REFERENCE = {"chain_coarse": "pick", "coverage": "no pick", "clock": "7-14", "start": "live"}
CLOCK_BINS = [-0.01, 7.0, 14.0, 24.5]
CLOCK_LABELS = ["0-7", "7-14", "14+"]
START_GROUP = {"FGORB": "orb", "FTORB": "orb", "DEFOB": "deadball", "FTM": "deadball"}
NOT_ADJUSTABLE = ("none_orb", "none_set")
FACTORS = ("chain_coarse", "coverage", "clock", "start")


def prepare(chains_df: pd.DataFrame) -> pd.DataFrame:
    """Half-court shots with family, chain, coverage, clock bin and start type."""
    d = chains_df[~chains_df["chance_transition"] & (chains_df["coverage_group"] != "excluded") & chains_df["shotClock"].notna()].copy()
    d["coverage"] = d["coverage_group"].fillna("no pick")
    d["clock"] = pd.cut(d["shotClock"], CLOCK_BINS, labels=CLOCK_LABELS).astype(str)
    d["start"] = d["chance_start_type"].map(START_GROUP).fillna("live")
    return d[["id", "family", *FACTORS]].reset_index(drop=True)


def design(d: pd.DataFrame, levels: dict[str, list[str]]) -> pd.DataFrame:
    """Treatment-coded design matrix with an intercept and fixed reference levels."""
    cols = {"const": np.ones(len(d))}
    for f in FACTORS:
        for lev in levels[f]:
            if lev != REFERENCE[f]:
                cols[f"{f}[{lev}]"] = (d[f] == lev).to_numpy(dtype=float)
    return pd.DataFrame(cols, index=d.index)


def factor_levels(d: pd.DataFrame) -> dict[str, list[str]]:
    return {f: sorted(d[f].unique()) for f in FACTORS}


def fit(d: pd.DataFrame, levels: dict[str, list[str]] | None = None, families: list[str] = FAMILIES):
    """Fit the multinomial logit; returns the statsmodels results object.

    `families` lists the outcomes, reference first (the default is the four shot families).
    """
    levels = levels or factor_levels(d)
    y = pd.Categorical(d["family"], categories=families).codes
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sm.MNLogit(y, design(d, levels)).fit(method="newton", maxiter=200, disp=False)
    res.family_codes = np.unique(y)  # outcome columns present in this fit
    res.families = list(families)
    return res


def predict(res, d: pd.DataFrame, levels: dict[str, list[str]]) -> np.ndarray:
    """Predicted outcome probabilities, one column per outcome in the fit's order (zero for an outcome absent from the fit)."""
    p = np.asarray(res.predict(design(d, levels)))
    out = np.zeros((len(d), len(res.families)))
    out[:, res.family_codes] = p
    return out


def adjusted_shares(res, d: pd.DataFrame, levels: dict[str, list[str]], chains: list[str]) -> pd.DataFrame:
    """Family shares per chain standardized to the pooled clock and start mix (see module docstring)."""
    rows = []
    for ch in chains:
        cov_mix = d.loc[d["chain_coarse"] == ch, "coverage"].value_counts(normalize=True)
        p = np.zeros(len(res.families))
        for cov, w in cov_mix.items():
            x = d.assign(chain_coarse=ch, coverage=cov)
            p += w * predict(res, x, levels).mean(axis=0)
        rows.append({"chain_coarse": ch, **dict(zip(res.families, p))})
    return pd.DataFrame(rows)


def jeffreys_interval(counts: np.ndarray, level: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """Per-category intervals from the Beta marginals of Dirichlet(counts + 1/2)."""
    counts = np.asarray(counts, dtype=float)
    a = counts + 0.5
    b = a.sum() - a
    q = (1 - level) / 2
    return beta.ppf(q, a, b), beta.ppf(1 - q, a, b)


def raw_shares(d: pd.DataFrame, by: str, families: list[str] = FAMILIES) -> pd.DataFrame:
    """Long table: group, family, count, share and Jeffreys 95% interval."""
    rows = []
    for key, g in d.groupby(by):
        counts = g["family"].value_counts().reindex(families, fill_value=0).to_numpy()
        lo, hi = jeffreys_interval(counts)
        for fam, n, low, high in zip(families, counts, lo, hi):
            rows.append({by: key, "family": fam, "count": int(n), "shots": int(counts.sum()), "share": n / counts.sum(), "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def bootstrap_adjusted(
    d: pd.DataFrame, chains: list[str], n_boot: int = 500, seed: int = 20261001, families: list[str] = FAMILIES
) -> tuple[pd.DataFrame, int]:
    """Stratified (by chain) nonparametric bootstrap of adjusted shares, refitting each time.

    Returns (long table of draws, number of failed refits). Resamples that lose a
    factor level keep the full level set, so the coefficient for a vanished level is
    driven to the boundary rather than dropped; its predictions are still defined.
    """
    rng = np.random.default_rng(seed)
    levels = factor_levels(d)
    groups = [g.index.to_numpy() for _, g in d.groupby("chain_coarse")]
    draws, failed = [], 0
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in groups])
        s = d.loc[idx].reset_index(drop=True)
        try:
            res = fit(s, levels, families)
            a = adjusted_shares(res, s, levels, chains)
        except (np.linalg.LinAlgError, ValueError):
            failed += 1
            continue
        if not np.isfinite(a[families].to_numpy()).all():
            failed += 1
            continue
        a["draw"] = b
        draws.append(a)
    return pd.concat(draws, ignore_index=True), failed


def coefficient_table(res, levels: dict[str, list[str]], d: pd.DataFrame) -> pd.DataFrame:
    """Coefficients (log relative risk against the reference outcome) with standard errors, long format."""
    names = design(d.head(1), levels).columns
    rows = []
    for j, fam in enumerate(res.families[1:]):
        for i, name in enumerate(names):
            rows.append({f"family vs {res.families[0]}": fam, "term": name, "coef": res.params.iloc[i, j], "se": res.bse.iloc[i, j], "z": res.tvalues.iloc[i, j]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Openness to mix: the shot family of catch shooters against the gap at the catch
# ---------------------------------------------------------------------------
CATCH_GAP_REFS = {"chain": "pick_kick", "coverage": "no pick", "clock": "7-14"}


def catch_shooter_sample(c: pd.DataFrame) -> pd.DataFrame:
    """Design 05 catch shooters: half court, usable attempt, catch gap present, no stoppage, known coverage and clock.

    `c` is a chain-labeled shot table carrying `gap_catch` and `stoppage_in_span`
    from `contest.build_contest`. Adds `chain` (none_orb pooled with none_set),
    `coverage` and `clock`.
    """
    from analytics_cup import openness as op

    d = c[
        (~c["chance_transition"])
        & c["usable_b"]
        & (c["coverage_group"] != "excluded")
        & c["shotClock"].notna()
        & c["last_pass_catch_frame"].notna()
        & c["gap_catch"].notna()
        & ~c["stoppage_in_span"].fillna(True).astype(bool)
    ].copy()
    d = d[op.population_of(d["shooter_role"]) == "catch shooters"].copy()
    d["chain"] = op.pool_levels(d["chain_coarse"], mapping={"none_orb": "none", "none_set": "none"})
    d["coverage"] = d["coverage_group"].fillna("no pick")
    d["clock"] = op.clock_bin(d["shotClock"])
    return d.reset_index(drop=True)


def catch_gap_design(d: pd.DataFrame) -> pd.DataFrame:
    """Intercept, catch gap (ft) and treatment dummies for chain, coverage and clock (`CATCH_GAP_REFS`)."""
    parts = [pd.Series(1.0, index=d.index, name="const"), d["gap_catch"].rename("gap_catch")]
    for col, ref in CATCH_GAP_REFS.items():
        parts.append(pd.get_dummies(d[col].astype(str), prefix=col, prefix_sep="=").astype(float).drop(columns=[f"{col}={ref}"]))
    return pd.concat(parts, axis=1)


SPLINE_KNOT_QUANTILES = (0.05, 0.35, 0.65, 0.95)


def catch_gap_knots(d: pd.DataFrame) -> np.ndarray:
    """Four natural-spline knots for the catch gap, at the 5th, 35th, 65th and 95th percentiles of `d`."""
    return np.quantile(d["gap_catch"].to_numpy(dtype=float), SPLINE_KNOT_QUANTILES)


def catch_gap_spline_design(d: pd.DataFrame, knots: np.ndarray) -> pd.DataFrame:
    """`catch_gap_design` with the catch gap replaced by its natural cubic spline basis (columns `gap_catch~s0`, ...).

    The first basis column is the gap itself, so the linear model is nested in this one.
    The primary model for predicted three shares since 5 October 2026 (design 06, sections G and H).
    """
    from analytics_cup.stats import natural_spline_basis

    x = catch_gap_design(d)
    b = natural_spline_basis(d["gap_catch"], knots)
    out = x.drop(columns=["gap_catch"])
    pos = list(x.columns).index("gap_catch")
    for j in range(b.shape[1]):
        out.insert(pos + j, f"gap_catch~s{j}", b[:, j])
    return out


def spline_row_at(row: pd.Series, gap: float, knots: np.ndarray) -> pd.Series:
    """A covariate row of `catch_gap_spline_design` with the spline columns set to the basis at `gap`."""
    from analytics_cup.stats import natural_spline_basis

    out = row.copy()
    cols = [c for c in out.index if str(c).startswith("gap_catch~s")]
    out[cols] = natural_spline_basis([gap], knots)[0]
    return out


def fit_logit(y: np.ndarray, x: pd.DataFrame):
    """Unpenalised logistic regression (statsmodels)."""
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        return sm.Logit(y, x).fit(disp=False, method="newton", maxiter=100)


def predict_with_interval(res, x_row: pd.Series, z: float = 1.959964) -> tuple[float, float, float]:
    """Predicted probability at one covariate row with a delta-method interval on the logit scale."""
    xv = x_row.reindex(res.params.index).to_numpy(dtype=float)
    eta = float(xv @ res.params.to_numpy())
    se = float(np.sqrt(xv @ res.cov_params().to_numpy() @ xv))
    return _expit(eta), _expit(eta - z * se), _expit(eta + z * se)


def _expit(v: float) -> float:
    return float(1 / (1 + np.exp(-v)))
