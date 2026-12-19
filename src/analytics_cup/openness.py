"""Openness after the catch: time until a defender arrives, as competing risks.

Sample: half-court shots with a catch and no stoppage between catch and
release, split into three populations analyzed separately (`POPULATIONS`):
catch shooters (third player, cutter, receiver, screener, setter), handlers,
and self-creators (driver, isolation, post). Catch shooters use the first
arrival after the catch (`contest.arrival_r{r}`); handlers and self-creators
use `arrival_last_r{r}`, the start of the contest that exists at release,
because their man is often on them at the catch.

Events, time origin the catch, unit seconds:
- 1 `arrival`: a defender is within r ft before or at release. A defender
  reaching r on the release frame itself is an arrival (the contest exists
  at the shot); this follows `contest.first_crossing`, which includes the
  release frame.
- 2 `release`: the shot leaves with no defender within r.
Times get half a frame added (`HALF_FRAME`) so that shooters already covered
at the catch have a positive event time; the cumulative incidence just after
zero is then the share covered at the catch.

Cumulative incidence is a discrete-time Aalen-Johansen estimator written
here rather than taken from lifelines: event times fall on 0.04 s frames and
lifelines breaks ties with random jitter. Pointwise intervals are a seeded
bootstrap over shots. Cause-specific Cox models (lifelines, Efron ties) treat
the other event as censoring. Factor levels with fewer than `MIN_LEVEL` shots
are pooled at model-fitting time only (`pool_levels`).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test

from analytics_cup import tracking as tr

HALF_FRAME = 0.5 / tr.FPS
MIN_LEVEL = 25
POPULATIONS = {
    "catch shooters": ("third", "cutter", "receiver", "screener", "setter"),
    "handlers": ("handler",),
    "self-creators": ("driver", "iso", "post"),
}
ARRIVAL = 1
RELEASE = 2
CLOCK_BINS = [-0.01, 7.0, 14.0, 24.5]
CLOCK_LABELS = ["0-7", "7-14", "14+"]


def population_of(role: pd.Series) -> pd.Series:
    """Population name per shooter role; null for roles in none."""
    lookup = {r: p for p, roles in POPULATIONS.items() for r in roles}
    return role.map(lookup)


def event_table(d: pd.DataFrame, r: int = 5) -> pd.DataFrame:
    """Event time and type per shot. `d` carries contest columns and `shooter_role`.

    Catch shooters use `arrival_r{r}` / `censored_r{r}`; the other populations
    use the `_last` versions.
    """
    pop = population_of(d["shooter_role"])
    first = pop == "catch shooters"
    arr = np.where(first, d[f"arrival_r{r}"], d[f"arrival_last_r{r}"]).astype(float)
    cen = np.where(first, d[f"censored_r{r}"].astype(bool), d[f"censored_last_r{r}"].astype(bool))
    return pd.DataFrame(
        {
            "id": d["id"].to_numpy(),
            "population": pop.to_numpy(),
            "time": arr + HALF_FRAME,
            "event": np.where(cen, RELEASE, ARRIVAL),
        },
        index=d.index,
    )


def aalen_johansen(time: np.ndarray, event: np.ndarray, cause: int = ARRIVAL) -> pd.DataFrame:
    """Cumulative incidence of `cause` at each distinct event time (exact with ties).

    CIF(t) = sum over s <= t of S(s-) * d_cause(s) / n(s), with S the all-cause
    Kaplan-Meier survival. Event codes other than the causes present count as
    competing events; code 0 is right censoring.
    """
    time = np.asarray(time, dtype=float)
    event = np.asarray(event)
    order = np.argsort(time, kind="stable")
    t, e = time[order], event[order]
    uniq = np.unique(t)
    n_at = len(t) - np.searchsorted(t, uniq, side="left")
    d_all = np.array([((t == u) & (e != 0)).sum() for u in uniq])
    d_c = np.array([((t == u) & (e == cause)).sum() for u in uniq])
    surv_before = np.concatenate([[1.0], np.cumprod(1 - d_all / n_at)[:-1]])
    cif = np.cumsum(surv_before * d_c / n_at)
    return pd.DataFrame({"time": uniq, "cif": cif, "at_risk": n_at})


def cif_at(curve: pd.DataFrame, times) -> np.ndarray:
    """Step-function value of a CIF curve at the given times (0 before the first event)."""
    idx = np.searchsorted(curve["time"].to_numpy(), np.asarray(times, dtype=float), side="right") - 1
    vals = curve["cif"].to_numpy()
    return np.where(idx >= 0, vals[np.clip(idx, 0, None)], 0.0)


def cif_with_bootstrap(time, event, grid, n_boot: int = 1000, seed: int = 20261001, cause: int = ARRIVAL) -> pd.DataFrame:
    """CIF on a time grid with pointwise 95% percentile intervals from a bootstrap over shots."""
    time, event = np.asarray(time, dtype=float), np.asarray(event)
    point = cif_at(aalen_johansen(time, event, cause), grid)
    rng = np.random.default_rng(seed)
    boots = np.empty((n_boot, len(grid)))
    for b in range(n_boot):
        i = rng.integers(0, len(time), len(time))
        boots[b] = cif_at(aalen_johansen(time[i], event[i], cause), grid)
    return pd.DataFrame({"time": grid, "cif": point, "ci_low": np.percentile(boots, 2.5, axis=0), "ci_high": np.percentile(boots, 97.5, axis=0)})


def pool_levels(s: pd.Series, min_n: int = MIN_LEVEL, label: str = "other", mapping: dict[str, str] | None = None) -> pd.Series:
    """Apply an explicit mapping, then pool remaining levels with fewer than `min_n` rows into `label`."""
    s = s.replace(mapping) if mapping else s.copy()
    counts = s.value_counts()
    small = counts[counts < min_n].index
    return s.where(~s.isin(small), label)


def clock_bin(shot_clock: pd.Series) -> pd.Series:
    return pd.cut(shot_clock, CLOCK_BINS, labels=CLOCK_LABELS).astype(str)


def cox_frame(d: pd.DataFrame, covariates: dict[str, str]) -> tuple[pd.DataFrame, list[str]]:
    """Dummy-coded covariates with the given reference levels, plus `time` and `event`.

    `covariates` maps a column of `d` to its reference level.
    """
    parts = [d[["time", "event"]].reset_index(drop=True)]
    names = []
    for col, ref in covariates.items():
        dm = pd.get_dummies(d[col].astype(str), prefix=col, prefix_sep="=").reset_index(drop=True).astype(float)
        dm = dm.drop(columns=[f"{col}={ref}"])
        parts.append(dm)
        names.extend(dm.columns)
    return pd.concat(parts, axis=1), names


def fit_cause_specific(frame: pd.DataFrame, cause: int) -> dict[str, object]:
    """Cause-specific Cox model: hazard ratios, concordance and the Schoenfeld test."""
    f = frame.assign(event=(frame["event"] == cause).astype(int))
    cph = CoxPHFitter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cph.fit(f, duration_col="time", event_col="event")
        ph = proportional_hazard_test(cph, f, time_transform="rank")
    s = cph.summary
    hr = pd.DataFrame(
        {
            "term": s.index,
            "hazard_ratio": s["exp(coef)"].to_numpy(),
            "ci_low": s["exp(coef) lower 95%"].to_numpy(),
            "ci_high": s["exp(coef) upper 95%"].to_numpy(),
            "p": s["p"].to_numpy(),
        }
    )
    phs = ph.summary.reset_index().rename(columns={"index": "term"})[["term", "test_statistic", "p"]]
    return {"hr": hr, "concordance": cph.concordance_index_, "ph": phs, "events": int(f["event"].sum()), "n": len(f), "params": len(s)}


def gap_catch_ols(d: pd.DataFrame, covariates: dict[str, str]):
    """OLS of gap_catch on the covariates (treatment coding with given references), HC3 errors."""
    terms = " + ".join(f"C({c}, Treatment(reference='{ref}'))" for c, ref in covariates.items())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return smf.ols(f"gap_catch ~ {terms}", data=d).fit(cov_type="HC3")
