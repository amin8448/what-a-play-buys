"""Points per shot: outcomes, rates, and the make models.

Sample (`extended_sample`). Usable field goal attempts (audit 01 `usable_b`)
plus fouled misses under the same chance-quality and region rules. A fouled
miss is a free-throw trip, not an attempt; it becomes a fifth outcome, `foul
drawn`, beside the four shot families.

Points. A make is worth 2 or 3, plus the pooled and-one probability for its
family times the free-throw rate. A fouled miss is worth 2 or 3 free throws
times the rate. The rate is the league rate of the ten games' free throws:
per-shooter rates were gated on the aggregate `ft_attempts` equalling the sum
of its catch-and-shoot and off-dribble parts, and the gate fails (`ft_attempts`
also counts free throws not drawn on shots), so no per-shooter rate is used.

Shooter skill. The shooter's make rate in the zone matching the shot family
(rim: restricted area, paint: paint outside it, mid: mid-range, three:
three-point), from the season aggregate net of the ten games' own attempts,
with the league rate (also net) below `MIN_ZONE_ATTEMPTS`. It enters the make
model as logit(rate) minus logit(league rate for the family).

Make models (logistic, attempts only). Common terms: family, shot distance
centered within family (a slope per family, or one shared slope in
`structural_pooled`), the zone-rate term and shot clock bin. Openness terms by
specification (`SPECS`):
- `structural_pooled` (primary, `PRIMARY_SPEC`): stage 1 is OLS of the release
  gap on the catch gap, the hold time and the shot family (HC3 errors); stage 2
  is the logistic with one release-gap slope and one distance slope shared by
  the families (family intercepts kept), fitted on observed release gaps. For
  prediction, shots with a catch use the stage-1 release gap, so openness comes
  from the catch gap, the hold time and the shot family; shots without a catch
  use their observed release gap.
- `structural`: the family-slope sensitivity: the same two stages, with a
  release-gap slope and a distance slope per family.
- `release`: release gap by family, observed.
- `catch`: catch gap by family, hold time and a no-catch flag; shots without
  a catch take their release gap as catch gap and hold time 0.
- `contested`: an indicator of a defender within 5 ft at release, by family
  (robustness only).
The linear predictor splits into an openness part and the rest
(`linear_parts`), which `value` uses to standardize.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm

from analytics_cup import io

SHOT_FAMILIES = ["three", "rim", "paint", "mid"]
OUTCOMES = [*SHOT_FAMILIES, "foul drawn"]
ZONE_COLUMN = {"rim": "zone_restricted_area", "paint": "zone_paint_non_ra", "mid": "zone_mid_range", "three": "three"}
MIN_ZONE_ATTEMPTS = 20
CLOCK_BINS = [-0.01, 7.0, 14.0, 24.5]
CLOCK_LABELS = ["0-7", "7-14", "14+"]
SPECS = ("structural", "release", "catch", "contested", "structural_pooled")
PRIMARY_SPEC = "structural_pooled"
CONTEST_RADIUS = 5.0


# ---------------------------------------------------------------------------
# Sample and outcomes
# ---------------------------------------------------------------------------
def extended_sample(shots: pd.DataFrame) -> pd.DataFrame:
    """Usable attempts plus fouled misses under the same chance-quality and region rules."""
    base = shots["chance_usable"].fillna(False).astype(bool) & shots["shotType"].ne("heave") & ~shots["region"].isin(["backcourt", "far"])
    return shots[base & (shots["usable_b"] | shots["fouled_miss"])].reset_index(drop=True)


def outcome_of(d: pd.DataFrame) -> pd.Series:
    """Five outcomes: the shot family for attempts, `foul drawn` for fouled misses."""
    return d["family"].where(~d["fouled_miss"].astype(bool), "foul drawn")


def free_throw_rate(free_throws: pd.DataFrame) -> tuple[float, int, int]:
    """(rate, makes, attempts) over every free throw in the ten games."""
    made, n = int(free_throws["outcome"].sum()), len(free_throws)
    return made / n, made, n


def per_shooter_ft_gate(aggregate: pd.DataFrame) -> tuple[bool, int, int]:
    """(gate passes, rows where it holds, rows): ft_attempts equals its catch-and-shoot plus off-dribble parts."""
    a = aggregate[~aggregate["is_total_row"]]
    ok = a["ft_attempts"] == a["cns_ft_attempts"] + a["od_ft_attempts"]
    return bool(ok.all()), int(ok.sum()), len(a)


def realised_points(outcome: pd.Series, three: pd.Series, fouled: pd.Series, ft_made: pd.Series) -> pd.Series:
    """Points actually scored on the shot: field goal points plus the free throws made from it."""
    fg = np.where(outcome.astype(bool), np.where(three.astype(bool), 3, 2), 0)
    return pd.Series(fg + ft_made.fillna(0).to_numpy(), index=outcome.index, dtype=float)


def expected_points_made(value: np.ndarray, p_make: np.ndarray, p_andone: np.ndarray, ft_rate: float) -> np.ndarray:
    """Expected points of an attempt: P(make) times (2 or 3 plus P(and-one | make) times the free-throw rate)."""
    return p_make * (value + p_andone * ft_rate)


def expected_points_foul(three: np.ndarray, ft_rate: float) -> np.ndarray:
    """Expected points of a fouled miss: 2 or 3 free throws times the rate."""
    return np.where(np.asarray(three, dtype=bool), 3.0, 2.0) * ft_rate


# ---------------------------------------------------------------------------
# Zone rates
# ---------------------------------------------------------------------------
@dataclass
class ZoneRates:
    """Per-shooter zone make rates net of the ten games, with league fallback."""

    rates: dict[str, pd.Series]  # family -> rate per canonical player (only those with enough attempts)
    league: dict[str, float]
    net_attempts: dict[str, pd.Series]
    negative: dict[str, int]
    aliases: pd.DataFrame | None = None  # player id map the rates are keyed by, when known

    @classmethod
    def league_only(cls, league: dict[str, float]) -> ZoneRates:
        """Every shooter at the league rate of the shot family."""
        empty = pd.Series(dtype=float)
        return cls({f: empty for f in SHOT_FAMILIES}, dict(league), {}, {})

    def lookup(self, family: pd.Series, shooter: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        """(rate, fell_back) per shot."""
        rate = np.full(len(family), np.nan)
        fell = np.ones(len(family), dtype=bool)
        for f in SHOT_FAMILIES:
            m = (family == f).to_numpy()
            r = shooter[m].map(self.rates[f]).to_numpy(dtype=float)
            fell[m] = np.isnan(r)
            rate[m] = np.where(np.isnan(r), self.league[f], r)
        return rate, fell


def zone_rates(
    aggregate: pd.DataFrame, all_shots: pd.DataFrame, min_attempts: int = MIN_ZONE_ATTEMPTS, aliases: pd.DataFrame | None = None
) -> ZoneRates:
    """Season zone rates per canonical player minus the ten games' own attempts in that zone.

    `all_shots` is the full shot table of the ten games (every attempt, usable or
    not, since the aggregate counts them all). Players whose net attempts fall
    below `min_attempts` get the league rate, which is also computed net.
    """
    a = aggregate[~aggregate["is_total_row"]].copy()
    aliases = io.load_player_aliases() if aliases is None else aliases
    a["canon"] = io.canonical_player_id(a["player_id"], aliases)
    s = all_shots[all_shots["is_fga"] & all_shots["region"].notna() & ~all_shots["region"].isin(["backcourt", "far"])].copy()
    s["family"] = _family(s["region"])
    rates, league, net_att, negative = {}, {}, {}, {}
    for f, z in ZONE_COLUMN.items():
        season = a.groupby("canon")[[f"{z}_attempts", f"{z}_mades"]].sum()
        ten = s[s["family"] == f].groupby("shooter_canon").agg(att=("id", "size"), made=("outcome", "sum"))
        j = season.join(ten, how="left").fillna(0)
        att = j[f"{z}_attempts"] - j["att"]
        made = j[f"{z}_mades"] - j["made"]
        negative[f] = int(((att < 0) | (made < 0)).sum())
        att, made = att.clip(lower=0), made.clip(lower=0)
        league[f] = float(made.sum() / att.sum())
        keep = att >= min_attempts
        rates[f] = (made[keep] / att[keep]).rename(f)
        net_att[f] = att
    return ZoneRates(rates, league, net_att, negative)


def _family(region: pd.Series) -> pd.Series:
    from analytics_cup.chains import shot_family

    return shot_family(region)


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def add_features(d: pd.DataFrame, zr: ZoneRates, family_mean_distance: dict[str, float] | None = None) -> tuple[pd.DataFrame, dict[str, float]]:
    """Covariates for the make models. Returns the frame and the family distance means used for centering."""
    out = d.copy()
    rate, fell = zr.lookup(out["family"], out["shooter_canon"])
    out["zone_rate"] = rate
    out["zone_fallback"] = fell
    out["zone_logit"] = logit(rate) - logit(out["family"].map(zr.league).to_numpy(dtype=float))
    means = family_mean_distance or out.groupby("family")["distance"].mean().to_dict()
    out["dist_c"] = out["distance"] - out["family"].map(means)
    out["clock"] = pd.cut(out["shotClock"], CLOCK_BINS, labels=CLOCK_LABELS).astype(str)
    out["gap_rel"] = out["closestDefDist"]
    has_catch = out["gap_catch"].notna() & out["hold_time"].notna()
    out["no_catch"] = (~has_catch).astype(float)
    out["gap_catch_x"] = np.where(has_catch, out["gap_catch"], out["gap_rel"])
    out["hold_x"] = np.where(has_catch, out["hold_time"], 0.0)
    out["contested"] = (out["gap_rel"] <= CONTEST_RADIUS).astype(float)
    out["value"] = np.where(out["family"] == "three", 3.0, 2.0)
    return out, means


def value_sample(c: pd.DataFrame, zr: ZoneRates, family_mean_distance: dict[str, float] | None = None) -> pd.DataFrame:
    """Design 06 value sample with make-model features: half court, coverage not excluded, shot clock present.

    `c` is a chain-labeled extended sample (`extended_sample`, `chains.build_chains`)
    carrying `gap_catch` from `contest.build_contest`. `family_mean_distance`
    fixes the distance centering (a stored model); computed from the sample otherwise.
    """
    d = c[(~c["chance_transition"]) & (c["coverage_group"] != "excluded") & c["shotClock"].notna()].copy().reset_index(drop=True)
    d["outcome5"] = outcome_of(d)
    d, _ = add_features(d, zr, family_mean_distance)
    return d


def base_design(d: pd.DataFrame, pooled: bool = False) -> pd.DataFrame:
    """Terms shared by every specification (everything except openness); `pooled` uses one distance slope."""
    cols = {"const": np.ones(len(d))}
    for f in SHOT_FAMILIES[1:]:
        cols[f"fam[{f}]"] = (d["family"] == f).to_numpy(dtype=float)
    if pooled:
        cols["dist_c"] = d["dist_c"].to_numpy(dtype=float)
    else:
        for f in SHOT_FAMILIES:
            cols[f"dist_c:{f}"] = np.where(d["family"] == f, d["dist_c"], 0.0)
    cols["zone_logit"] = d["zone_logit"].to_numpy(dtype=float)
    for c in ("0-7", "14+"):
        cols[f"clock[{c}]"] = (d["clock"] == c).to_numpy(dtype=float)
    return pd.DataFrame(cols, index=d.index)


def openness_design(d: pd.DataFrame, spec: str, gap_rel: np.ndarray | None = None) -> pd.DataFrame:
    """Openness terms for a specification. `gap_rel` overrides the observed release gap (structural prediction)."""
    g = d["gap_rel"].to_numpy(dtype=float) if gap_rel is None else np.asarray(gap_rel, dtype=float)
    cols = {}
    if spec == "structural_pooled":
        cols["gap_rel"] = g
    elif spec in ("structural", "release"):
        for f in SHOT_FAMILIES:
            cols[f"gap_rel:{f}"] = np.where(d["family"] == f, g, 0.0)
    elif spec == "catch":
        for f in SHOT_FAMILIES:
            cols[f"gap_catch:{f}"] = np.where(d["family"] == f, d["gap_catch_x"], 0.0)
        cols["hold"] = d["hold_x"].to_numpy(dtype=float)
        cols["no_catch"] = d["no_catch"].to_numpy(dtype=float)
    elif spec == "contested":
        for f in SHOT_FAMILIES:
            cols[f"contested:{f}"] = np.where(d["family"] == f, d["contested"], 0.0)
    else:
        raise ValueError(spec)
    return pd.DataFrame(cols, index=d.index)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
@dataclass
class LinearStage1:
    """Stage-1 OLS reduced to its coefficients (a stored model); `predict` matches the statsmodels result."""

    params: np.ndarray
    names: list[str]

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        if list(x.columns) != self.names:
            raise ValueError(f"stage-1 design columns {list(x.columns)} differ from {self.names}")
        return np.dot(np.asarray(x, dtype=float), self.params)


@dataclass
class MakeModel:
    spec: str
    base_params: np.ndarray
    open_params: np.ndarray
    base_names: list[str]
    open_names: list[str]
    stage1: object | None = None  # statsmodels OLS results for the structural spec
    fit_result: object | None = field(default=None, repr=False)

    def gap_rel_for_prediction(self, d: pd.DataFrame) -> np.ndarray | None:
        """Structural spec: stage-1 release gap for shots with a catch, observed otherwise."""
        if not self.spec.startswith("structural"):
            return None
        pred = np.asarray(self.stage1.predict(stage1_design(d)))
        has = d["no_catch"].to_numpy() == 0
        return np.where(has, pred, d["gap_rel"].to_numpy(dtype=float))

    def linear_parts(self, d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """(rest, openness) parts of the linear predictor for each shot."""
        a = base_design(d, pooled=self.spec == "structural_pooled").to_numpy() @ self.base_params
        b = openness_design(d, self.spec, self.gap_rel_for_prediction(d)).to_numpy() @ self.open_params
        return a, b

    def predict(self, d: pd.DataFrame) -> np.ndarray:
        a, b = self.linear_parts(d)
        return 1 / (1 + np.exp(-(a + b)))

    def to_dict(self) -> dict:
        """Coefficients only (JSON-ready); the statsmodels results are not kept."""
        out = {
            "spec": self.spec,
            "base": dict(zip(self.base_names, map(float, self.base_params))),
            "openness": dict(zip(self.open_names, map(float, self.open_params))),
        }
        if self.stage1 is not None:
            s1 = self.stage1 if isinstance(self.stage1, LinearStage1) else LinearStage1(np.asarray(self.stage1.params, dtype=float), list(self.stage1.params.index))
            out["stage1"] = dict(zip(s1.names, map(float, s1.params)))
        return out

    @classmethod
    def from_dict(cls, d: dict) -> MakeModel:
        s1 = d.get("stage1")
        stage1 = LinearStage1(np.array(list(s1.values()), dtype=float), list(s1)) if s1 is not None else None
        return cls(
            d["spec"],
            np.array(list(d["base"].values()), dtype=float),
            np.array(list(d["openness"].values()), dtype=float),
            list(d["base"]),
            list(d["openness"]),
            stage1,
        )


def stage1_design(d: pd.DataFrame) -> pd.DataFrame:
    cols = {"const": np.ones(len(d)), "gap_catch": d["gap_catch_x"].to_numpy(dtype=float), "hold": d["hold_x"].to_numpy(dtype=float)}
    for f in SHOT_FAMILIES[1:]:
        cols[f"fam[{f}]"] = (d["family"] == f).to_numpy(dtype=float)
    return pd.DataFrame(cols, index=d.index)


def fit_stage1(d: pd.DataFrame):
    """OLS of the release gap on the catch gap, hold time and family, shots with a catch only (HC3 errors)."""
    c = d[d["no_catch"] == 0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sm.OLS(c["gap_rel"].to_numpy(dtype=float), stage1_design(c)).fit(cov_type="HC3")


def fit_make(d: pd.DataFrame, spec: str) -> MakeModel:
    """Fit one specification on attempts (`outcome` is the make flag)."""
    xb, xo = base_design(d, pooled=spec == "structural_pooled"), openness_design(d, spec)
    x = pd.concat([xb, xo], axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sm.Logit(d["outcome"].astype(float).to_numpy(), x).fit(method="newton", maxiter=100, disp=False)
    params = np.asarray(res.params)
    stage1 = fit_stage1(d) if spec.startswith("structural") else None
    return MakeModel(spec, params[: xb.shape[1]], params[xb.shape[1] :], list(xb.columns), list(xo.columns), stage1, res)


def logo_predictions(d: pd.DataFrame, spec: str) -> np.ndarray:
    """Leave-one-game-out make probabilities (both stages refitted without the game)."""
    p = np.full(len(d), np.nan)
    for g in d["gameId"].unique():
        test = (d["gameId"] == g).to_numpy()
        m = fit_make(d[~test], spec)
        p[test] = m.predict(d[test])
    return p


def and_one_rates(d: pd.DataFrame) -> dict[str, float]:
    """P(and-one | make) per shot family, pooled over chains."""
    made = d[d["outcome"].astype(bool)]
    return made.groupby("family")["fouled"].mean().reindex(SHOT_FAMILIES).fillna(0.0).to_dict()
