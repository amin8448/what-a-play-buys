"""Design phase 3, step 1: points component, make models, created-shot value and validation.

Writes reports/design_06_value.md and reports/design_06_value.csv (V per chain
and its decomposition, the input of the value figure).

Run: uv run python scripts/design_06_value.py
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import itertools
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2, kendalltau, pearsonr, spearmanr
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from analytics_cup import chains, contest, geometry, io, mix, shape
from analytics_cup import openness as op
from analytics_cup import plotting as pl
from analytics_cup import points as pt
from analytics_cup import shots as sh
from analytics_cup import tracking as tr
from analytics_cup import value as vl
from analytics_cup.paths import REPORTS_DIR
from analytics_cup.stats import natural_spline_basis, wilson_interval

OUT_PATH = REPORTS_DIR / "design_06_value.md"
SEED = 20261001
N_BOOT = 500
CHAIN_ORDER = vl.CHAIN_ORDER
THIN = {"pass_other"}
PRIMARY = "structural_pooled"  # switched from "structural" on the leave-one-game-out calibration criterion (see D1)
SENSITIVITY = "structural"
SPEC_LABEL = {
    "structural": "(i) structural, family slopes (sensitivity)",
    "release": "(ii) release",
    "catch": "(iii) catch",
    "contested": "(iv) contested within 5 ft",
    "structural_pooled": "(i-p) structural, pooled slopes (primary)",
}


class Report:
    def __init__(self) -> None:
        self.parts: list[str] = []

    def h(self, level: int, text: str) -> None:
        self.parts.append(f"\n{'#' * level} {text}\n")

    def p(self, text: str) -> None:
        self.parts.append(text + "\n")

    def table(self, df: pd.DataFrame, floatfmt: str = ".3f", index: bool = False) -> None:
        self.parts.append(df.astype(object).to_markdown(index=index, floatfmt=floatfmt) + "\n" if not df.empty else "_(none)_\n")

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.parts), encoding="utf-8")


def ci(draws: pd.Series) -> tuple[float, float]:
    return float(draws.quantile(0.025)), float(draws.quantile(0.975))


def load() -> tuple[pd.DataFrame, pd.DataFrame, dict, pt.ZoneRates, float, tuple, pd.DataFrame]:
    ev = io.load_all_games()
    s = sh.build_shot_table(ev)
    ext = pt.extended_sample(s)
    c, _ = chains.build_chains(ext, ev)
    windows = tr.load_windows()
    k = contest.build_contest(c[c["usable_b"]], windows)
    c = c.merge(k[["shot_id", "gap_catch", "stoppage_in_span"]].rename(columns={"shot_id": "id"}), on="id", how="left")
    ft = ev["free_throws"]
    ft_made = ft[ft["shotId"].notna()].groupby("shotId")["outcome"].sum()
    c["ft_made"] = c["id"].map(ft_made).fillna(0).astype(float)
    zr = pt.zone_rates(io.load_aggregates("shots"), s)
    ft_rate, ft_m, ft_n = pt.free_throw_rate(ft)
    return s, c, ev, zr, ft_rate, (ft_m, ft_n), windows


KICK_OUT = ("pick_kick", "drive_kick", "pass_other")


def section_f(r: Report, c: pd.DataFrame, ev: dict, windows: pd.DataFrame) -> None:
    """Openness works through the mix: does a wider gap at the catch go with a different shot family?"""
    r.h(2, "F. Openness works through the mix")
    d = mix.catch_shooter_sample(c)
    geo = geometry.build_geometry(d, windows, ev["matchups"], ev["chances"]).set_index("shot_id")
    d["catch_dist"] = tr.hoop_distance(d["id"].map(geo["catch_shooter_x"]), d["id"].map(geo["catch_shooter_y"]))
    d = d.dropna(subset=["catch_dist"]).reset_index(drop=True)
    x = mix.catch_gap_design(d)
    x_loc = x.assign(catch_dist=d["catch_dist"])
    outcomes = {"three": (d["family"] == "three").astype(float), "rim or paint": d["family"].isin(["rim", "paint"]).astype(float)}
    r.p(
        f"Catch shooters from design 05 (half court, catch present, no stoppage): {len(d)} shots with a catch gap and a tracked catch position. "
        "Logistic models of the shot family on the gap at the catch (ft), chain (none_orb pooled with none_set), coverage group and shot clock bin; references pick_kick, no pick, 7 to 14 s. "
        "The robustness row adds the shooter's distance to the hoop at the catch: a catch far from the basket is both far from help and more likely to be a three, "
        "so part of the gap-to-family association may be location, and the association is not a causal effect in either direction."
    )
    rows, fits = [], {}
    for name, y in outcomes.items():
        for label, xx in (("gap, chain, coverage, clock", x), ("plus distance to the hoop at the catch", x_loc)):
            res = mix.fit_logit(y.to_numpy(), xx)
            b, se = res.params["gap_catch"], res.bse["gap_catch"]
            rows.append({"outcome": name, "model": label, "n": len(d), "events": int(y.sum()), "odds ratio per ft of catch gap": np.exp(b), "95% interval": f"[{np.exp(b - 1.96 * se):.3f}, {np.exp(b + 1.96 * se):.3f}]", "p": res.pvalues["gap_catch"]})
            if label.startswith("gap"):
                fits[name] = res
    r.table(pd.DataFrame(rows))
    r.h(3, "F1. Predicted share of threes by catch gap")
    r.p("Other covariates at the chain's means (mean of the chain's own coverage and clock indicators); 95% delta-method intervals.")
    rows = []
    for ch in ("pick_kick", "drive_kick"):
        xm = x[d["chain"] == ch].mean()
        rec = {"chain": ch, "shots": int((d["chain"] == ch).sum()), "observed three share": float(outcomes["three"][d["chain"] == ch].mean())}
        for g in (6, 10, 14):
            xg = xm.copy()
            xg["gap_catch"] = g
            p, lo, hi = mix.predict_with_interval(fits["three"], xg)
            rec[f"{g} ft"] = f"{100 * p:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"
        rows.append(rec)
    r.table(pd.DataFrame(rows), floatfmt=".3f")
    r.h(3, "F2. Family by catch-gap tercile, kick-out chains (third-player shots)")
    k = d[d["chain_coarse"].isin(KICK_OUT) & (d["shooter_role"] == "third")].copy()
    k["gap tercile"] = pd.qcut(k["gap_catch"].rank(method="first"), 3, labels=["T1 tightest", "T2", "T3 widest"])
    edges = k.groupby("gap tercile", observed=True)["gap_catch"].agg(["min", "max"])
    ct = pd.crosstab(k["gap tercile"], k["family"]).reindex(columns=pt.SHOT_FAMILIES, fill_value=0)
    share = ct.div(ct.sum(axis=1), axis=0)
    out = pd.DataFrame(
        {
            "gap tercile": ct.index.astype(str),
            "catch gap (ft)": [f"{edges.loc[i, 'min']:.1f} to {edges.loc[i, 'max']:.1f}" for i in ct.index],
            "shots": ct.sum(axis=1).to_numpy(),
            **{f"{f} n (%)": [f"{ct.loc[i, f]} ({100 * share.loc[i, f]:.0f}%)" for i in ct.index] for f in pt.SHOT_FAMILIES},
        }
    )
    r.p(f"{len(k)} catch shooters in pick_kick, drive_kick and pass_other; terciles over these shots.")
    r.table(out)


def section_g(r: Report, dec: pd.DataFrame, vt: pd.DataFrame) -> None:
    """Every number cited by a figure title or the README, recomputed with the figure scripts' own functions."""
    r.h(2, "G. Figure numbers")
    r.p(
        "Numbers cited in figure titles and in the README, recomputed here with the same package functions the figure scripts use, "
        "so each can be traced to this report. Figure sample (`analytics_cup.plotting.figure_sample`): half-court threes with a catch and "
        "no stoppage between catch and release; the kick-out chains (pick_kick, drive_kick, pass_other) keep third-player shooters only; "
        "chains with at least 25 shots. The figures' nearest defender at the catch is the median curve read at the chain's median catch time, "
        "which differs from the median over shots at the catch frame in designs 02 and 03 (for example pick_kick 12.7 against 12.1 ft). "
        "README section 3 cites the catch gap of the kick-out catch shooters of every shot family (the section F sample), "
        "not the threes of the figure sample, because the share of catches that become threes is the quantity predicted."
    )
    _, c, windows = pl.load_figure_inputs()
    k = contest.build_contest(c, windows)
    s = pl.figure_sample(c, windows, contest_df=k)
    rows = []

    # contest_incidence.png: released uncontested, catch shooters in the figure sample
    cs = s[s["shooter_role"].isin(op.POPULATIONS["catch shooters"])]
    d = cs.merge(k.drop(columns=[x for x in k.columns if x in cs.columns]), left_on="id", right_on="shot_id")
    ev = op.event_table(d, 5)
    d = d.assign(event=ev["event"].to_numpy())
    for ch in ("pick_kick", "drive_kick", "handoff", "offball"):
        g = d[d["chain_coarse"] == ch]
        m = int((g["event"] == op.RELEASE).sum())
        lo, hi = wilson_interval(m, len(g))
        roles = ", ".join(f"{role} {n}" for role, n in g["shooter_role"].value_counts().items())
        rows.append({"figure": "contest_incidence, README section 3", "quantity": f"{ch}: released with no defender within 5 ft", "value": f"{100 * m / len(g):.0f}% [{100 * lo:.0f}, {100 * hi:.0f}]", "n": len(g), "population": f"figure sample, catch shooters ({roles})"})

    # closing_defender.png and readme_1.png left panel: nearest defender at each chain's median catch
    tab = pl.binned(contest.gap_series(s, windows), s, "gap_any", ("median_gap_ft", "q25_ft", "q75_ft"))
    at = pl.values_at_catch(tab, "median_gap_ft")
    n_chain = s["chain_coarse"].value_counts()
    for ch, v in at.items():
        rows.append({"figure": "closing_defender, readme_1 (left)", "quantity": f"{ch}: nearest defender at the median catch (ft)", "value": f"{v:.1f}", "n": int(n_chain[ch]), "population": "figure sample"})
    kick = [at[ch] for ch in pl.KICK_OUT if ch in at]
    gap = float(np.mean(kick))
    names = " and ".join(ch for ch in pl.KICK_OUT if ch in at)
    rows.append({"figure": "closing_defender title", "quantity": f"kick-out chains: mean of the {names} values (ft)", "value": f"{gap:.1f}", "n": int(sum(n_chain[ch] for ch in pl.KICK_OUT if ch in at)), "population": "figure sample, kick-out chains"})

    # README section 3: median catch gap of the kick-out catch shooters of every shot family (section F sample),
    # and the section F model's predicted three share at that gap. Not the threes-only values above, which would
    # condition on the outcome being predicted.
    cc = c.merge(k[["shot_id", "gap_catch", "stoppage_in_span"]].rename(columns={"shot_id": "id"}), on="id", how="left")
    ds = mix.catch_shooter_sample(cc)
    x = mix.catch_gap_design(ds)
    res = mix.fit_logit((ds["family"] == "three").astype(float).to_numpy(), x)
    for ch in pl.README_CURVE_CHAINS:
        m = ds["chain"] == ch
        med = float(ds.loc[m, "gap_catch"].median())
        xm = x[m].mean()
        xm["gap_catch"] = med
        p, lo, hi = mix.predict_with_interval(res, xm)
        rows.append({"figure": "README section 3 (per chain)", "quantity": f"{ch}: median catch gap of catch shooters, all families (ft)", "value": f"{med:.1f}", "n": int(m.sum()), "population": "design 05 catch shooters (section F sample)"})
        rows.append({"figure": "linear (sensitivity), per chain", "quantity": f"{ch}: predicted three share at its median catch gap", "value": f"{100 * p:.0f}% [{100 * lo:.0f}, {100 * hi:.0f}]", "n": int(m.sum()), "population": "design 05 catch shooters (section F model)"})
    gap, (p, lo, hi) = pl.kickout_catch_three_share(ds, x, res)
    m = ds["chain"].isin(pl.README_CURVE_CHAINS)
    rows.append({"figure": "README section 3", "quantity": "kick-out chains: median catch gap of catch shooters, all families (ft)", "value": f"{gap:.1f}", "n": int(m.sum()), "population": "design 05 catch shooters (section F sample)"})
    rows.append({"figure": "linear (sensitivity)", "quantity": f"pick_kick: predicted three share at a catch gap of {gap:.1f} ft", "value": f"{100 * p:.0f}% [{100 * lo:.0f}, {100 * hi:.0f}]", "n": int((ds["chain"] == "pick_kick").sum()), "population": "design 05 catch shooters (section F model)"})
    # README sections 1 and 3 (primary since 5 October 2026): the natural-spline shot-choice model (section H)
    knots = mix.catch_gap_knots(ds)
    xs = mix.catch_gap_spline_design(ds, knots)
    res_s = mix.fit_logit((ds["family"] == "three").astype(float).to_numpy(), xs)
    xsm = xs[ds["chain"] == "pick_kick"].mean()
    for gv in (6.0, gap):
        p, lo, hi = mix.predict_with_interval(res_s, mix.spline_row_at(xsm, gv, knots))
        rows.append({"figure": "README sections 1 and 3", "quantity": f"pick_kick: predicted three share at a catch gap of {gv:.1f} ft, natural spline (primary)", "value": f"{100 * p:.0f}% [{100 * lo:.0f}, {100 * hi:.0f}]", "n": int((ds["chain"] == "pick_kick").sum()), "population": "design 05 catch shooters (section H spline model)"})

    # README sections 1 and 4: range of V over created shots (putbacks excluded), rounded once from the unrounded values
    created = vt.drop(index=["pooled", "none_orb"], errors="ignore")["V_own"]
    for label, ch in (("lowest", created.idxmin()), ("highest", created.idxmax())):
        rows.append({"figure": "README sections 1 and 4", "quantity": f"{label} V per created shot ({ch}), points per shot to two decimals", "value": f"{created[ch]:.2f}", "n": int(vt.loc[ch, "shots"]), "population": "value sample, primary model"})

    # value_decomposition.png title: created shots, the offensive-rebound putbacks excluded
    pooled = dec[(dec["reference"] == "pooled") & (dec["chain"] != "none_orb")]
    for part in ("mix", "openness"):
        i = pooled[part].abs().idxmax()
        rows.append(
            {
                "figure": "value_decomposition title",
                "quantity": f"largest {part} part against the half-court average, created shots (points per shot; {pooled.loc[i, 'chain']})",
                "value": f"{pooled.loc[i, part]:+.3f}",
                "n": np.nan,
                "population": "value sample without none_orb, primary model",
            }
        )

    # defensive_shape.png title
    sser = shape.shape_series(s, windows)
    hull = pl.binned(sser, s, "def_hull", ("median_def_hull_sqft", "q25_sqft", "q75_sqft"))
    trough = hull.groupby("chain_coarse")["median_def_hull_sqft"].min()
    rows.append({"figure": "defensive_shape title", "quantity": "drive_kick: lowest median defensive hull (sq ft)", "value": f"{trough['drive_kick']:.0f}", "n": int(n_chain["drive_kick"]), "population": "figure sample"})
    rows.append({"figure": "defensive_shape title", "quantity": "other chains: lowest median defensive hull, floored to 10 sq ft", "value": f"{int(trough.drop('drive_kick').min() // 10 * 10)}", "n": np.nan, "population": "figure sample"})
    out = pd.DataFrame(rows)
    out["n"] = [str(int(v)) if pd.notna(v) else "" for v in out["n"]]
    r.table(out, floatfmt=".0f")


SPLINE_Q = (0.05, 0.35, 0.65, 0.95)  # knot quantiles, four knots


def _knots(x) -> np.ndarray:
    return np.quantile(np.asarray(x, dtype=float), SPLINE_Q)


def _with_spline(x: pd.DataFrame, col: str, values, knots: np.ndarray) -> pd.DataFrame:
    """`x` with column `col` replaced by the natural spline basis of `values` (first basis column is the variable itself)."""
    b = natural_spline_basis(values, knots)
    out = x.drop(columns=[col]).copy()
    pos = list(x.columns).index(col)
    for j in range(b.shape[1]):
        out.insert(pos + j, f"{col}~s{j}", b[:, j])
    return out


def _logo_logit(x: pd.DataFrame, y: np.ndarray, games: np.ndarray) -> tuple[np.ndarray, int]:
    """Leave-one-game-out probabilities; a dummy column constant in the training games is dropped for that fold."""
    p, dropped = np.full(len(y), np.nan), 0
    for g in np.unique(games):
        test = games == g
        xt = x[~test]
        keep = [c for c in x.columns if c == "const" or xt[c].nunique() > 1]
        dropped += len(x.columns) - len(keep)
        res = mix.fit_logit(y[~test], xt[keep])
        p[test] = res.predict(x.loc[test, keep])
    return p, dropped


def _glmm_and_gee(y: np.ndarray, x: pd.DataFrame, games: np.ndarray, term: str) -> dict[str, float]:
    """Random-intercept logit (variational Bayes) and exchangeable GEE by game: the coefficient of `term`."""
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

    vc = pd.get_dummies(pd.Series(games).astype(str)).astype(float).to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mm = BinomialBayesMixedGLM(y, x.to_numpy(), vc, np.zeros(vc.shape[1], dtype=int)).fit_vb()
        gee = sm.GEE(y, x, groups=games, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
    j = list(x.columns).index(term)
    return {
        "glmm": float(mm.fe_mean[j]),
        "glmm_sd": float(mm.fe_sd[j]),
        "game_sd": float(np.exp(mm.vcp_mean[0])),
        "gee": float(gee.params[term]),
        "gee_se": float(gee.bse[term]),
        "gee_rho": float(gee.cov_struct.dep_params),
    }


SECTION_I_OPENING = (
    "This section checks how far the section C split between the shot mix and the other parts depends on the make model (the README's \"in our model\" refers to it), "
    "and adds equivalence tests and a multiple-comparison adjustment for the same comparisons."
)
PARTS = ("total", "mix", "openness", "other")
NOT_CREATED = ("none_orb",)  # offensive-rebound putbacks: no action created the shot
MARGINS = (0.05, 0.10)
FDR = 0.05


def _fmt(v: float, lo: float, hi: float) -> str:
    return f"{v:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def section_i(r: Report, d: pd.DataFrame, chain_list: list[str], ft_rate: float, andone: dict[str, float], vt: pd.DataFrame, dec: pd.DataFrame, dec_draws: pd.DataFrame, g_draws: pd.DataFrame) -> None:
    """Robustness of the value split: shotQuality as the make probability, equivalence, multiple comparisons."""
    r.h(2, "I. Robustness of the value split")
    r.p(SECTION_I_OPENING)
    created = [ch for ch in chain_list if ch not in NOT_CREATED]
    dd = d.copy()
    att = (dd["outcome5"] != "foul drawn").to_numpy()
    if dd.loc[att, "shotQuality"].isna().any():
        raise ValueError("attempts without shotQuality in the value sample")
    dd["sq"] = dd["shotQuality"] / 100
    dd["sq_cal"] = vl.recalibrate_within_family(dd, dd["sq"])
    dd.loc[att, "own_p"] = pt.fit_make(dd[att], PRIMARY).predict(dd[att])
    est, pooled_p = {}, {}
    for k in ("sq", "sq_cal", "own_p"):
        P, S = vl.own_tables(dd, vl.price_with_probability(dd, dd[k], andone, ft_rate), chain_list)
        est[k], pooled_p[k] = vl.two_part_split(P, S, chain_list).set_index("chain"), P.loc["pooled"]
    raw_draws, cal_draws = [], []
    for b, ix in enumerate(vl.bootstrap_indices(d, N_BOOT, SEED)):
        s = dd.loc[ix].reset_index(drop=True)
        raw_draws.append(vl.two_part_split(*vl.own_tables(s, vl.price_with_probability(s, s["sq"], andone, ft_rate), chain_list), chain_list).assign(draw=b))
        s["sq_cal"] = vl.recalibrate_within_family(s, s["sq"])
        cal_draws.append(vl.two_part_split(*vl.own_tables(s, vl.price_with_probability(s, s["sq_cal"], andone, ft_rate), chain_list), chain_list).assign(draw=b))
    raw_draws, cal_draws = pd.concat(raw_draws, ignore_index=True), pd.concat(cal_draws, ignore_index=True)
    dec06 = dec[dec["reference"] == "pooled"].set_index("chain")
    shot = dec_draws[dec_draws["reference"] == "pooled"]
    raw, cal = est["sq"], est["sq_cal"]

    r.h(3, "I1. shotQuality as the make probability")
    r.p(
        f"Every attempt of the value sample ({int(att.sum())} attempts, {int((~att).sum())} fouled misses) is priced with SkillCorner's `shotQuality` divided by 100 instead of the primary make model, "
        f"with the same and-one rates and free-throw rate ({ft_rate:.3f}); fouled misses keep their value; chain-by-outcome cells under {vl.MIN_CELL_SHOTS} shots take the pooled value. "
        "Each chain's difference from the pooled half court is split into mix, sum over outcomes of (s_c - s_r)(P_c + P_r)/2, and within family, sum of (P_c - P_r)(s_c + s_r)/2, "
        "with P the chain's own expected points per outcome; the two add up to the total exactly. "
        f"Intervals: the same {N_BOOT} resamples of shots within chain as section C (seed {SEED}; `value.bootstrap_indices`)."
    )
    real = pd.Series(np.nan, index=dd.index)
    real[att] = pt.realised_points(dd.loc[att, "outcome"], dd.loc[att, "three"], dd.loc[att, "fouled"], dd.loc[att, "ft_made"])
    real[~att] = vl.price_with_probability(dd[~att], dd.loc[~att, "sq"], andone, ft_rate)
    pv = pd.DataFrame(
        {
            "outcome": pt.OUTCOMES,
            "shots": dd["outcome5"].value_counts().reindex(pt.OUTCOMES).to_numpy(),
            "our model": pooled_p["own_p"].to_numpy(),
            "shotQuality": pooled_p["sq"].to_numpy(),
            "shotQuality recalibrated": pooled_p["sq_cal"].to_numpy(),
            "realised": dd.assign(_r=real).groupby("outcome5")["_r"].mean().reindex(pt.OUTCOMES).to_numpy(),
        }
    )
    r.p(
        "Pooled value per outcome (points per shot). Raw `shotQuality` is off by family in these ten games: it prices threes above and rim and paint shots below their realised value, "
        "so a comparison of shot mixes priced with it mostly measures that gap. The primary comparison therefore recalibrates it within family: a shift on the logit scale per family "
        "(probabilities clipped to [0.005, 0.995]) so that its mean equals the family's make rate, refitted in each resample, which keeps SkillCorner's ranking of shots within a family. "
        "Fouled misses are valued with their expected free throws in every column."
    )
    r.table(pv)
    rows = []
    for ch in chain_list:
        cd, o6 = cal_draws[cal_draws["chain"] == ch], shot[shot["chain"] == ch]
        rows.append(
            {
                "chain": ch,
                "shots": int((dd["chain_coarse"] == ch).sum()),
                "V d06": vt.loc[ch, "V_own"],
                "V recalibrated": f"{cal.loc[ch, 'V']:.3f} [{ci(cd['V'])[0]:.3f}, {ci(cd['V'])[1]:.3f}]",
                "mix d06": _fmt(dec06.loc[ch, "mix"], *ci(o6["mix"])),
                "mix recalibrated": _fmt(cal.loc[ch, "mix"], *ci(cd["mix"])),
                "openness + other d06": _fmt(dec06.loc[ch, "openness"] + dec06.loc[ch, "other"], *ci(o6["openness"] + o6["other"])),
                "within recalibrated": _fmt(cal.loc[ch, "within"], *ci(cd["within"])),
            }
        )
    r.p(f"Primary comparison: section C (our make model; its within-family part is openness plus other) against `shotQuality` recalibrated within family. Pooled half court: {vt.loc['pooled', 'V_own']:.3f} and {cal.loc['pooled', 'V']:.3f}.")
    r.table(pd.DataFrame(rows))
    rows = []
    for ch in chain_list:
        rd, o6 = raw_draws[raw_draws["chain"] == ch], shot[shot["chain"] == ch]
        rows.append(
            {
                "chain": ch,
                "shots": int((dd["chain_coarse"] == ch).sum()),
                "V d06": vt.loc[ch, "V_own"],
                "V shotQuality": f"{raw.loc[ch, 'V']:.3f} [{ci(rd['V'])[0]:.3f}, {ci(rd['V'])[1]:.3f}]",
                "mix d06": _fmt(dec06.loc[ch, "mix"], *ci(o6["mix"])),
                "mix shotQuality": _fmt(raw.loc[ch, "mix"], *ci(rd["mix"])),
                "openness + other d06": _fmt(dec06.loc[ch, "openness"] + dec06.loc[ch, "other"], *ci(o6["openness"] + o6["other"])),
                "within shotQuality": _fmt(raw.loc[ch, "within"], *ci(rd["within"])),
            }
        )
    r.p(f"Sensitivity: raw `shotQuality` (pooled half court {raw.loc['pooled', 'V']:.3f}).")
    r.table(pd.DataFrame(rows))
    larger06 = [ch for ch in created if abs(dec06.loc[ch, "mix"]) > abs(dec06.loc[ch, "openness"] + dec06.loc[ch, "other"])]
    larger_cal = [ch for ch in created if abs(cal.loc[ch, "mix"]) > abs(cal.loc[ch, "within"])]
    larger_raw = [ch for ch in created if abs(raw.loc[ch, "mix"]) > abs(raw.loc[ch, "within"])]

    def excl(draws: pd.DataFrame, part: str) -> str:
        out = [ch for ch in chain_list if not (ci(draws.loc[draws["chain"] == ch, part])[0] <= 0 <= ci(draws.loc[draws["chain"] == ch, part])[1])]
        return ", ".join(out) or "none"

    v06, vcal, vraw = vt.loc[created, "V_own"], cal.loc[created, "V"], raw.loc[created, "V"]
    r.p(
        f"Chains where the mix part is larger in size than the rest, of the {len(created)} created-shot chains: section C {len(larger06)} ({', '.join(larger06)}); "
        f"recalibrated {len(larger_cal)} ({', '.join(larger_cal)}); raw {len(larger_raw)} ({', '.join(larger_raw) or 'none'}). "
        f"Chains that change between section C and the recalibrated comparison: {', '.join(sorted(set(larger06) ^ set(larger_cal))) or 'none'}."
    )
    r.p(
        f"V over created-shot chains: section C {v06.min():.3f} ({v06.idxmin()}) to {v06.max():.3f} ({v06.idxmax()}); recalibrated {vcal.min():.3f} ({vcal.idxmin()}) to {vcal.max():.3f} ({vcal.idxmax()}); "
        f"raw {vraw.min():.3f} ({vraw.idxmin()}) to {vraw.max():.3f} ({vraw.idxmax()})."
    )
    r.p(
        f"Intervals excluding zero, recalibrated: total {excl(cal_draws, 'total')}; mix {excl(cal_draws, 'mix')}; within {excl(cal_draws, 'within')}. "
        f"Raw: total {excl(raw_draws, 'total')}; mix {excl(raw_draws, 'mix')}; within {excl(raw_draws, 'within')}."
    )

    r.h(3, "I2. Equivalence of value per created shot with the pooled half court")
    r.p(
        f"Two one-sided tests of V_chain - V_pooled for each created-shot chain against margins of {MARGINS[0]:.2f} and {MARGINS[1]:.2f} points per shot, from the section C draws "
        "(shot-level) and the section C2 draws (game-level; a chain with fewer than 10 shots in a draw is left out of that draw). A chain is shown equivalent when the 90% "
        "percentile interval lies inside (-margin, +margin); the TOST p-value is the larger tail share beyond the margins, with the +1 correction."
    )
    rows, flags = [], []
    for ch in created:
        s_ = shot.loc[shot["chain"] == ch, "total"].to_numpy()
        g_ = g_draws.loc[g_draws["chain"] == ch, "total"].to_numpy()
        rec = {"chain": f"{ch} (thin)" if ch in THIN else ch, "shots": int((d["chain_coarse"] == ch).sum()), "difference": dec06.loc[ch, "total"]}
        rec["90% shot-level"] = "[{:+.3f}, {:+.3f}]".format(*np.quantile(s_, [0.05, 0.95]))
        for m in MARGINS:
            p_, eq = vl.tost(s_, m)
            rec[f"TOST p, {m:.2f}"] = p_
            rec[f"equivalent at {m:.2f}"] = "yes" if eq else "no"
            flags.append(("shot", m, ch, eq))
        rec["90% game-level"] = "[{:+.3f}, {:+.3f}]".format(*np.quantile(g_, [0.05, 0.95]))
        for m in MARGINS:
            _, eq = vl.tost(g_, m)
            rec[f"game: equivalent at {m:.2f}"] = "yes" if eq else "no"
            flags.append(("game", m, ch, eq))
        rec["game draws"] = len(g_)
        rows.append(rec)
    r.table(pd.DataFrame(rows))
    for m in MARGINS:
        s_eq = [ch for kind, mm, ch, eq in flags if kind == "shot" and mm == m and eq]
        g_eq = [ch for kind, mm, ch, eq in flags if kind == "game" and mm == m and eq]
        r.p(f"Margin {m:.2f}: shown equivalent, shot-level {len(s_eq)} of {len(created)} ({', '.join(s_eq) or 'none'}); game-level {len(g_eq)} of {len(created)} ({', '.join(g_eq) or 'none'}).")
    r.p("\"Close\" in the README describes the point estimates; most chains are not distinguishable from the pooled half court, which is weaker than equivalence.")

    r.h(3, "I3. Multiple comparisons over the 44 parts")
    rows = []
    for ch in chain_list:
        for part in PARTS:
            s_ = shot.loc[shot["chain"] == ch, part].to_numpy()
            g_ = g_draws.loc[g_draws["chain"] == ch, part].to_numpy()
            lo, hi = ci(pd.Series(s_))
            rows.append({"chain": ch, "part": part, "estimate": dec06.loc[ch, part], "95% shot-level": f"[{lo:+.3f}, {hi:+.3f}]", "excludes zero": not (lo <= 0 <= hi),
                         "p shot": vl.bootstrap_p(s_), "p game": vl.bootstrap_p(g_)})
    t = pd.DataFrame(rows)
    t["BH shot"], t["q shot"] = vl.benjamini_hochberg(t["p shot"].to_numpy(), FDR)
    t["BH game"], t["q game"] = vl.benjamini_hochberg(t["p game"].to_numpy(), FDR)

    def lab(df: pd.DataFrame, q: str = "q shot") -> str:
        return "; ".join(f"{a} {b} ({e:+.3f}, q = {v:.3f})" for a, b, e, v in zip(df["chain"], df["part"], df["estimate"], df[q])) or "none"

    unadj, kept, kept_g = t[t["excludes zero"]], t[t["BH shot"]], t[t["BH game"]]
    r.p(
        f"The parts of section C against the pooled half court: {len(chain_list)} chains x total, mix, openness and other. Bootstrap p-value: twice the smaller share of the "
        f"{N_BOOT} shot-level draws on either side of zero, with the +1 correction, so the smallest attainable value is {2 / (N_BOOT + 1):.4f}. Benjamini-Hochberg step-up at a "
        f"false-discovery rate of {FDR:.0%}; `q` is the adjusted p-value. The game-level draws of section C2 are a sensitivity."
    )
    r.p(f"Unadjusted (95% shot-level interval excludes zero): {len(unadj)} of {len(t)}: {lab(unadj)}.")
    r.p(f"Significant after Benjamini-Hochberg, shot-level: {len(kept)} of {len(t)}: {lab(kept)}.")
    r.p(f"Excluding zero before the adjustment but not after: {len(t[t['excludes zero'] & ~t['BH shot']])}: {lab(t[t['excludes zero'] & ~t['BH shot']])}.")
    r.p(f"Significant after Benjamini-Hochberg, game-level (sensitivity): {len(kept_g)} of {len(t)}: {lab(kept_g, 'q game')}.")
    r.p(
        f"With {N_BOOT} draws no bootstrap p-value is below {2 / (N_BOOT + 1):.4f}, while the step-up rule needs p at most {FDR / len(t):.5f} for the smallest p-value on its own; "
        f"parts pass only when several share the floor ({int((t['p shot'] <= 2 / (N_BOOT + 1) + 1e-12).sum())} do here), so the adjustment is coarse."
    )
    show = t.assign(**{c_: t[c_].map({True: "yes", False: ""}) for c_ in ("excludes zero", "BH shot", "BH game")})
    r.table(show, floatfmt=".4f")


def _shot_choice_sample() -> pd.DataFrame:
    """The design 05 catch shooters the shot-choice model is fitted on, built as for the figures (sections G, H and J)."""
    _, c_fig, windows = pl.load_figure_inputs()
    k = contest.build_contest(c_fig, windows)
    cc = c_fig.merge(k[["shot_id", "gap_catch", "stoppage_in_span"]].rename(columns={"shot_id": "id"}), on="id", how="left")
    return mix.catch_shooter_sample(cc)


CHANCE_OUTCOME = {
    "FGM": "made field goal",
    "FGM3": "made three",
    "FGX": "missed field goal",
    "FGX3": "missed three",
    "FOU": "foul",
    "TO": "turnover",
    "VIO": "violation",
    "JMP": "jump ball",
    "Out of Bounds": "out of bounds",
    "EPD": "end of period",
}


def section_j(r: Report, ev: dict, d: pd.DataFrame) -> None:
    """Chances that end without a value-sample shot, and the discrimination of the shot-choice models."""
    r.h(2, "J. Chances without a value-sample shot, and shot-choice discrimination")

    r.h(3, "J1. Outcomes of the usable half-court chances")
    ch = ev["chances"]
    hc = ch[ch["usable"].fillna(False).astype(bool) & ~ch["transition"].fillna(False).astype(bool)]
    in_sample = hc["id"].isin(set(d["chanceId"]))
    outside = int((~d["chanceId"].isin(set(hc["id"]))).sum())
    t = (
        pd.DataFrame({"outcome": hc["outcome"], "with": in_sample})
        .groupby("outcome")["with"]
        .agg(chances="size", with_shot="sum")
        .sort_values("chances", ascending=False)
        .reset_index()
    )
    t["without"] = t["chances"] - t["with_shot"]
    t.insert(1, "meaning", t["outcome"].map(CHANCE_OUTCOME))
    t = pd.concat([t, pd.DataFrame([{"outcome": "all", "meaning": "", "chances": len(hc), "with_shot": int(in_sample.sum()), "without": int((~in_sample).sum())}])], ignore_index=True)
    t = t.rename(columns={"outcome": "chance outcome (SkillCorner)", "with_shot": "with a value-sample shot", "without": "without a value-sample shot"})
    r.p(
        f"Chances in the ten games with SkillCorner `usable` true and `transition` false (missing read as false): {len(hc)}. "
        f"The value sample's {len(d)} shots lie in {d['chanceId'].nunique()} distinct chances, {d['chanceId'].nunique() - outside} of them among these "
        f"({outside} value-sample shots outside). {int((~in_sample).sum())} of the {len(hc)} chances end without a value-sample shot; "
        "they are charged to no chain, because chains are labeled only for shots, so V is per created shot, not per use of an action."
    )
    r.table(t)

    r.h(3, "J2. Discrimination of the shot-choice models")
    ds = _shot_choice_sample()
    y = (ds["family"] == "three").astype(float).to_numpy()
    games = ds["gameId"].to_numpy()
    x_lin = mix.catch_gap_design(ds)
    x_spl = _with_spline(x_lin, "gap_catch", ds["gap_catch"], _knots(ds["gap_catch"]))
    rows = []
    for label, x in (("linear (section F)", x_lin), ("natural spline (primary, section H)", x_spl)):
        res = mix.fit_logit(y, x)
        p_logo, dropped = _logo_logit(x, y, games)
        rows.append({"model": label, "parameters": x.shape[1], "AUC in sample": roc_auc_score(y, res.predict(x)), "AUC leave one game out": roc_auc_score(y, p_logo), "columns dropped in folds": dropped})
    gap_auc = roc_auc_score(y, ds["gap_catch"].to_numpy(dtype=float))
    rows.append({"model": "catch gap alone (the gap as the score, no fit)", "parameters": 0, "AUC in sample": gap_auc, "AUC leave one game out": gap_auc, "columns dropped in folds": 0})
    r.p(
        f"Outcome three against any other family, {len(ds)} catch shooters ({int(y.sum())} threes), the models of sections F and H1 (spline knots fixed on all {len(ds)} shots, as in H1). "
        "Leave one game out: fitted on nine games, scored on the tenth, AUC over the pooled held-out predictions; a dummy column constant in the training games is dropped "
        "for that fold. The catch gap alone has nothing to fit, so its two columns are equal. The AUCs in section B1 are for makes, a different outcome."
    )
    r.table(pd.DataFrame(rows), floatfmt=".3f")


def section_h(r: Report, d: pd.DataFrame) -> None:
    """Sensitivity of the shot-choice and make models to functional form and to game clustering."""
    r.h(2, "H. Functional form and game clustering")
    r.p(
        "Two checks on the two models whose coefficients carry the headline associations: the section F shot-choice logistic "
        "(three against the gap at the catch) and the primary stage-2 make model. (1) Functional form: the catch gap, the release gap "
        "and the centered distance are replaced by natural cubic splines with four knots at the 5th, 35th, 65th and 95th percentiles "
        "(`analytics_cup.stats.natural_spline_basis`); the linear model is nested, so the likelihood-ratio test has 2 degrees of freedom "
        "per spline. Leave-one-game-out log loss compares out-of-sample fit. (2) Game clustering: both models refitted with a random "
        "intercept for the game (statsmodels BinomialBayesMixedGLM, variational Bayes with its default priors: fixed-effect prior sd 2, "
        "log random-effect sd prior sd 1) and, as a cross-check, a GEE with exchangeable correlation within game and robust standard errors. "
        "No primary number changes; this section is a sensitivity."
    )

    # shot choice (section F model), sample as in section G
    ds = _shot_choice_sample()
    y_f = (ds["family"] == "three").astype(float).to_numpy()
    g_f = ds["gameId"].to_numpy()
    x_f = mix.catch_gap_design(ds)
    kg = _knots(ds["gap_catch"])
    xs_f = _with_spline(x_f, "gap_catch", ds["gap_catch"], kg)
    lin_f, spl_f = mix.fit_logit(y_f, x_f), mix.fit_logit(y_f, xs_f)
    p_lf, drop_lf = _logo_logit(x_f, y_f, g_f)
    p_sf, drop_sf = _logo_logit(xs_f, y_f, g_f)
    pk = ds["chain"] == "pick_kick"
    xm_lin, xm_spl = x_f[pk].mean(), xs_f[pk].mean()
    scols = [c for c in xs_f.columns if c.startswith("gap_catch~s")]
    pred_rows = []
    for gv in (6.0, 10.0, 11.7, 14.0):
        rl = xm_lin.copy()
        rl["gap_catch"] = gv
        rs = xm_spl.copy()
        rs[scols] = natural_spline_basis([gv], kg)[0]
        pl_, ll_, hl_ = mix.predict_with_interval(lin_f, rl)
        ps_, ls_, hs_ = mix.predict_with_interval(spl_f, rs)
        pred_rows.append({"catch gap (ft)": gv, "linear": f"{100 * pl_:.1f}% [{100 * ll_:.1f}, {100 * hl_:.1f}]", "natural spline": f"{100 * ps_:.1f}% [{100 * ls_:.1f}, {100 * hs_:.1f}]"})
    edges = list(range(0, 22, 2)) + [np.inf]
    bin_lab = [f"{lo} to {hi}" if np.isfinite(hi) else f"{lo}+" for lo, hi in itertools.pairwise(edges)]
    ds_bins = pd.cut(ds["gap_catch"], edges, right=False, labels=bin_lab)
    kick2 = ds["chain"].isin(["pick_kick", "drive_kick"])
    bin_rows, dots = [], []
    for lab, lo in zip(bin_lab, edges[:-1]):
        m = (ds_bins == lab).to_numpy()
        mk = m & kick2.to_numpy()
        rec = {"catch gap (ft)": lab, "all: shots": int(m.sum())}
        for key, mm in (("all", m), ("kick-out", mk)):
            n, k3 = int(mm.sum()), int(y_f[mm].sum())
            if key == "kick-out":
                rec["kick-out: shots"] = n
            if n:
                lo_w, hi_w = wilson_interval(k3, n)
                rec[f"{key}: three share"] = f"{100 * k3 / n:.0f}% [{100 * lo_w:.0f}, {100 * hi_w:.0f}]"
            else:
                rec[f"{key}: three share"] = ""
        bin_rows.append(rec)
        nk = int(mk.sum())
        if nk:
            dots.append((lo + 1.0, float(y_f[mk].mean()), nk))

    # make model (primary stage 2), fitted on observed release gaps as in points.fit_make
    att = d[d["outcome5"] != "foul drawn"].reset_index(drop=True)
    y_m = att["outcome"].astype(float).to_numpy()
    g_m = att["gameId"].to_numpy()
    x_m = pd.concat([pt.base_design(att, pooled=True), pt.openness_design(att, PRIMARY)], axis=1)
    kd, kr = _knots(att["dist_c"]), _knots(att["gap_rel"])

    def spline_design(frame: pd.DataFrame, gap: np.ndarray) -> pd.DataFrame:
        xb = pd.concat([pt.base_design(frame, pooled=True), pd.DataFrame({"gap_rel": gap}, index=frame.index)], axis=1)
        return _with_spline(_with_spline(xb, "dist_c", frame["dist_c"], kd), "gap_rel", gap, kr)

    xs_m = spline_design(att, att["gap_rel"].to_numpy(dtype=float))
    lin_m, spl_m = mix.fit_logit(y_m, x_m), mix.fit_logit(y_m, xs_m)
    # leave one game out with the structural prediction (stage-1 release gap for shots with a catch), both forms
    p_lm, p_sm = np.full(len(att), np.nan), np.full(len(att), np.nan)
    for g in np.unique(g_m):
        test = g_m == g
        tr, te = att[~test], att[test]
        st1 = pt.fit_stage1(tr)
        g_te = np.where(te["no_catch"].to_numpy() == 0, np.asarray(st1.predict(pt.stage1_design(te))), te["gap_rel"].to_numpy(dtype=float))
        res_l = mix.fit_logit(y_m[~test], x_m[~test])
        xl_te = pd.concat([pt.base_design(te, pooled=True), pd.DataFrame({"gap_rel": g_te}, index=te.index)], axis=1)
        p_lm[test] = res_l.predict(xl_te[x_m.columns])
        res_s = mix.fit_logit(y_m[~test], xs_m[~test])
        p_sm[test] = res_s.predict(spline_design(te, g_te)[xs_m.columns])
    check = float(log_loss(y_m, pt.logo_predictions(att, PRIMARY)))

    r.h(3, "H1. Functional form")
    rows = []
    for name, lin, spl, y, pl_, ps_, extra in (
        ("shot choice (section F), spline in the catch gap", lin_f, spl_f, y_f, p_lf, p_sf, 2),
        ("make model (primary stage 2), splines in the release gap and the distance", lin_m, spl_m, y_m, p_lm, p_sm, 4),
    ):
        lr = 2 * (spl.llf - lin.llf)
        rows.append(
            {
                "model": name,
                "n": len(y),
                "log-lik linear": lin.llf,
                "log-lik spline": spl.llf,
                "LR statistic": lr,
                "df": extra,
                "p": float(chi2.sf(lr, extra)),
                "LOGO log loss, linear": float(log_loss(y, pl_)),
                "LOGO log loss, spline": float(log_loss(y, ps_)),
            }
        )
    r.table(pd.DataFrame(rows), floatfmt=".4f")
    r.p(
        f"Knots: catch gap {', '.join(f'{v:.2f}' for v in kg)} ft; release gap {', '.join(f'{v:.2f}' for v in kr)} ft; "
        f"centered distance {', '.join(f'{v:.2f}' for v in kd)} ft. The linear make model's leave-one-game-out log loss here "
        f"matches section B1 computed with `points.logo_predictions` ({check:.4f}). Dummy columns dropped in a fold because they were constant "
        f"in the training games: {drop_lf} (linear) and {drop_sf} (spline) over the ten shot-choice folds."
    )

    # figure: fitted spline against the linear fit
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=200)
    fig.patch.set_facecolor(pl.SURFACE)
    grid = np.linspace(1, 21, 201)
    xm = x_f[ds["chain"] == "pick_kick"].mean()
    eta_l = np.array([xm.reindex(lin_f.params.index).fillna(0).to_numpy() @ lin_f.params.to_numpy() + lin_f.params["gap_catch"] * (gv - xm["gap_catch"]) for gv in grid])
    xsm = xs_f[ds["chain"] == "pick_kick"].mean()
    bs = natural_spline_basis(grid, kg)
    scols = [f"gap_catch~s{j}" for j in range(bs.shape[1])]
    base_s = float(xsm.drop(scols).to_numpy() @ spl_f.params.drop(scols).to_numpy())
    eta_s = base_s + bs @ spl_f.params[scols].to_numpy()
    ax = axes[0]
    ax.plot(grid, 1 / (1 + np.exp(-eta_l)), color=pl.INK_2, lw=2, ls="--", label="linear")
    ax.plot(grid, 1 / (1 + np.exp(-eta_s)), color=pl.CHAIN_STYLE["pick_kick"][0], lw=2, label="natural spline")
    ax.scatter([d_[0] for d_ in dots], [d_[1] for d_ in dots], s=[12 + 4 * d_[2] for d_ in dots], color=pl.INK, edgecolor=pl.SURFACE, zorder=4, label="observed, 2 ft bins")
    ax.set_title("Shot choice: pick and kick-out", loc="left", fontsize=10)
    ax.set_xlabel("Gap at the catch (ft)")
    ax.set_ylabel("Predicted share of threes")
    ax.set_ylim(-0.04, 1.04)
    for ax, term, knots, lo, hi, label in (
        (axes[1], "gap_rel", kr, 0.0, 15.0, "Release gap (ft)"),
        (axes[2], "dist_c", kd, float(np.quantile(att["dist_c"], 0.02)), float(np.quantile(att["dist_c"], 0.98)), "Distance, centered within family (ft)"),
    ):
        gv = np.linspace(lo, hi, 121)
        ref = float(np.median(att[term]))
        b = natural_spline_basis(gv, knots) - natural_spline_basis([ref], knots)
        cols = [f"{term}~s{j}" for j in range(b.shape[1])]
        ax.plot(gv, lin_m.params[term] * (gv - ref), color=pl.INK_2, lw=2, ls="--", label="linear")
        ax.plot(gv, b @ spl_m.params[cols].to_numpy(), color=pl.CHAIN_STYLE["pick_kick"][0], lw=2, label="natural spline")
        ax.axhline(0, color=pl.GRID, lw=1)
        ax.set_title(f"Make model: {label.split(' (')[0].split(',')[0].lower()}", loc="left", fontsize=10)
        ax.set_ylabel("Log-odds relative to the median")
        ax.set_xlabel(label)
    for i, ax in enumerate(axes):
        ax.set_facecolor(pl.SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="upper left" if i == 0 else "best")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "figures" / "functional_form.png", facecolor=pl.SURFACE)
    plt.close(fig)
    r.p("Predicted share of threes for a pick and kick-out at the chain's mean covariates, 95% delta-method intervals on the logit scale (the linear column reproduces section F1 and section G):")
    r.table(pd.DataFrame(pred_rows), floatfmt=".1f")
    r.p("Observed share of threes by 2 ft bin of the catch gap, Wilson 95% intervals: all 494 catch shooters, and the kick-out chains the curves are drawn for (pick_kick and drive_kick, 130 shots). The kick-out shares are the dots on the left panel of the figure.")
    r.table(pd.DataFrame(bin_rows))
    r.p("Figure: reports/figures/functional_form.png (left: predicted three share for pick and kick-out at the chain's mean covariates, with the observed kick-out bins as dots; middle and right: the make model's log-odds relative to the median value of the variable).")

    r.h(3, "H2. Game clustering")
    rows = []
    for name, y, x, g, term, orig in (
        ("shot choice: gap at the catch (log odds per ft)", y_f, x_f, g_f, "gap_catch", lin_f),
        ("make model: release gap (log odds per ft)", y_m, x_m, g_m, "gap_rel", lin_m),
    ):
        cl = _glmm_and_gee(y, x, g, term)
        rows.append(
            {
                "coefficient": name,
                "original (se)": f"{orig.params[term]:.4f} ({orig.bse[term]:.4f})",
                "random intercept (posterior sd)": f"{cl['glmm']:.4f} ({cl['glmm_sd']:.4f})",
                "game sd (logit)": cl["game_sd"],
                "GEE exchangeable (robust se)": f"{cl['gee']:.4f} ({cl['gee_se']:.4f})",
                "within-game correlation": cl["gee_rho"],
            }
        )
    r.table(pd.DataFrame(rows), floatfmt=".4f")
    r.p("Original: the unpenalized logistic fits used above (shot choice as in section F; make model as the primary stage 2 on observed release gaps).")


def main() -> None:
    s, c, ev, zr, ft_rate, (ft_m, ft_n), windows = load()
    d = pt.value_sample(c, zr)
    att = d[d["outcome5"] != "foul drawn"].copy()
    fouls = d[d["outcome5"] == "foul drawn"]
    andone = pt.and_one_rates(att)
    chain_list = [ch for ch in CHAIN_ORDER if ch in set(d["chain_coarse"])]

    r = Report()
    r.h(1, "Design 06: points, make models and created-shot value")
    r.p(
        "Points component, the four make-model specifications, the value of each chain V and its decomposition into mix, openness and other, and validation. "
        "Definitions are in the `analytics_cup.points` and `analytics_cup.value` docstrings. Half-court shots; coverage `excluded` removed; shot clock present. "
        f"Seeds fixed ({SEED}). Generated by `scripts/design_06_value.py`."
    )
    r.p(
        "**Primary make model.** The primary is the structural model with pooled slopes, (i-p): one release-gap slope and one distance slope shared by the families, "
        "family intercepts kept, 9 parameters. It replaced the family-slope structural model (i) because it wins on the pre-stated criterion, leave-one-game-out "
        "decile calibration of expected points (section D1), with fewer parameters. The family-slope model is kept as a sensitivity row in B1, C and D1."
    )

    # ------------------------------------------------------------ A. sample and points
    r.h(2, "A. Sample, outcomes and points")
    ext_all = pt.extended_sample(s)
    r.p(
        f"Fouled misses in the ten games: {int(s['fouled_miss'].sum())}; under the chance-quality and region rules: {int(ext_all['fouled_miss'].sum())}. "
        f"Extended sample: {len(ext_all)} shots ({int(ext_all['usable_b'].sum())} usable attempts plus {int(ext_all['fouled_miss'].sum())} fouled misses). "
        f"Value sample (half court, coverage not excluded, shot clock present): {len(d)} shots, {len(att)} attempts and {len(fouls)} fouled misses "
        f"({int(fouls['three'].sum())} of them threes)."
    )
    _, held, rows = pt.per_shooter_ft_gate(io.load_aggregates("shots"))
    r.p(
        f"Free throws: league rate {ft_rate:.3f} ({ft_m} of {ft_n} in the ten games). Per-shooter rates were gated on the aggregate `ft_attempts` equalling "
        f"`cns_ft_attempts + od_ft_attempts`; the gate holds on {held} of {rows} player-team rows and fails (`ft_attempts` is at least the sum on every row and "
        "1.7 times it in total, so it also counts free throws not drawn on shots). Per-shooter free-throw rates are therefore not used: a limitation."
    )
    r.p("And-one probability given a make, pooled by family: " + ", ".join(f"{f} {andone[f]:.3f}" for f in pt.SHOT_FAMILIES) + ".")
    zt = pd.DataFrame(
        [
            {
                "family": f,
                "zone": pt.ZONE_COLUMN[f],
                "league rate (net of ten games)": zr.league[f],
                "players with negative net counts": zr.negative[f],
                "attempts in value sample": int((att["family"] == f).sum()),
                "fall back to league rate": int((att["zone_fallback"] & (att["family"] == f)).sum()),
            }
            for f in pt.SHOT_FAMILIES
        ]
    )
    r.p(f"Shooter zone rates, season aggregate net of the ten games, league rate below {pt.MIN_ZONE_ATTEMPTS} net attempts. No player has a negative net count in any zone, which also supports the region-to-zone mapping.")
    r.table(zt)
    r.p(f"Attempts falling back to the league rate: {int(att['zone_fallback'].sum())} of {len(att)}.")

    # five-outcome mix
    r.h(3, "A1. Mix with five outcomes")
    d5 = mix.prepare(c.assign(family=pt.outcome_of(c)))
    lv = mix.factor_levels(d5)
    res5 = mix.fit(d5, lv, families=pt.OUTCOMES)
    foul_n = int((d5["family"] == "foul drawn").sum())
    r.p(
        f"Multinomial logit on {len(d5)} shots, reference `three`, {res5.params.size} parameters ({len(pt.OUTCOMES) - 1} equations of {res5.params.shape[0]}); converged {bool(res5.mle_retvals['converged'])}. "
        f"The foul-drawn equation has {foul_n} events, {foul_n / res5.params.shape[0]:.1f} per parameter: underpowered, and several chains have 1 to 4 fouled misses (near separation). "
        "Downstream value uses the raw shares (design 05 selection rule)."
    )
    raw5 = mix.raw_shares(d5, "chain_coarse", pt.OUTCOMES)
    raw5["cell"] = [f"{100 * v:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]" for v, lo, hi in zip(raw5["share"], raw5["ci_low"], raw5["ci_high"])]
    w = raw5.pivot(index="chain_coarse", columns="family", values="cell").reindex(columns=pt.OUTCOMES)
    w.insert(0, "shots", raw5.groupby("chain_coarse")["shots"].first())
    r.table(w.reindex([x for x in CHAIN_ORDER if x in w.index]).reset_index())
    adj_chains = [x for x in chain_list if x not in mix.NOT_ADJUSTABLE]
    adj5 = mix.adjusted_shares(res5, d5, lv, adj_chains).set_index("chain_coarse")
    draws5, failed5 = mix.bootstrap_adjusted(d5, adj_chains, n_boot=N_BOOT, seed=SEED, families=pt.OUTCOMES)
    width = (draws5.groupby("chain_coarse")[pt.OUTCOMES].quantile(0.975) - draws5.groupby("chain_coarse")[pt.OUTCOMES].quantile(0.025))
    rawp = raw5.pivot(index="chain_coarse", columns="family", values="share")
    diff = (adj5[pt.OUTCOMES] - rawp.loc[adj5.index, pt.OUTCOMES]).abs()
    n_differs = int((diff > width.loc[adj5.index]).sum().sum())
    r.p(
        f"Adjusted against raw (pooled clock and start mix, stratified refitting bootstrap, {N_BOOT} resamples, {failed5} failed): "
        f"{n_differs} of {diff.size} cells differ by more than the interval width; largest difference {100 * diff.max().max():.1f} points."
    )

    # ------------------------------------------------------------ B. make models
    r.h(2, "B. Make models")
    fits = {spec: pt.fit_make(att, spec) for spec in pt.SPECS}
    y = att["outcome"].astype(int).to_numpy()
    makes = int(y.sum())
    rows = []
    logo = {}
    for spec in pt.SPECS:
        m = fits[spec]
        k = len(m.base_params) + len(m.open_params)
        p = pt.logo_predictions(att, spec)
        logo[spec] = p
        rows.append({"model": SPEC_LABEL[spec], "parameters": k, "makes per parameter": makes / k, "Brier": brier_score_loss(y, p), "log loss": log_loss(y, p), "AUC": roc_auc_score(y, p)})
    sq = (att["shotQuality"] / 100).clip(0.01, 0.99).to_numpy()
    rows.append({"model": "SkillCorner shotQuality / 100", "parameters": np.nan, "makes per parameter": np.nan, "Brier": brier_score_loss(y, sq), "log loss": log_loss(y, sq), "AUC": roc_auc_score(y, sq)})
    r.h(3, "B1. Leave-one-game-out comparison")
    r.p(
        f"{len(att)} half-court attempts, {makes} makes. Models (i) to (iv) share family, a distance slope per family, the zone-rate term and shot clock bin (11 parameters); they differ in the openness terms. "
        "(i-p), the primary, is (i) with one distance slope and one release-gap slope shared by the families. "
        "(i) and (ii) have the same stage-2 fit; the structural models predict with the stage-1 release gap, so they discard the part of the release gap the catch does not explain and are expected to predict slightly worse than (ii). "
        "They are the models for attribution, not for prediction. Shots without a catch use their observed release gap in the structural models and take the release gap as catch gap with hold time 0 and a no-catch flag in (iii)."
    )
    r.table(pd.DataFrame(rows), floatfmt=".4f")

    r.h(3, "B2. Structural model")
    st1 = fits[PRIMARY].stage1
    r.p(f"Stage 1: OLS of the release gap on the catch gap, hold time and family, shots with a catch (n = {int(st1.nobs)}), HC3 errors, R squared {st1.rsquared:.3f}.")
    r.table(pd.DataFrame({"term": st1.params.index, "coef": st1.params.to_numpy(), "robust se": st1.bse.to_numpy(), "p": st1.pvalues.to_numpy()}))
    catch_att = att[att["no_catch"] == 0].copy()
    catch_att["resid"] = catch_att["gap_rel"] - np.asarray(st1.predict(pt.stage1_design(catch_att)))
    catch_att["hold tercile"] = pd.qcut(catch_att["hold_x"].rank(method="first"), 3, labels=["short", "middle", "long"])
    rt = catch_att.groupby("hold tercile", observed=True).agg(shots=("id", "size"), hold_range=("hold_x", lambda h: f"{h.min():.2f} to {h.max():.2f} s"), mean_residual=("resid", "mean")).reset_index()
    r.p("Residual check by hold-time tercile (a curved relationship would show as residuals of opposite sign at the ends):")
    r.table(rt)
    m = fits[PRIMARY].fit_result
    r.p("Stage 2 of the primary (pooled slopes): logistic coefficients.")
    r.table(pd.DataFrame({"term": m.params.index, "coef": m.params.to_numpy(), "se": m.bse.to_numpy(), "p": m.pvalues.to_numpy()}))
    m = fits[SENSITIVITY].fit_result
    r.p("Stage 2 of the family-slope sensitivity model (also specification ii): logistic coefficients.")
    r.table(pd.DataFrame({"term": m.params.index, "coef": m.params.to_numpy(), "se": m.bse.to_numpy(), "p": m.pvalues.to_numpy()}))

    # ------------------------------------------------------------ C. value
    r.h(2, "C. Value per chain")
    vt, dec, tables = vl.run(d, PRIMARY, chain_list, ft_rate, andone)
    v_draws, dec_draws, failed = vl.bootstrap(d, PRIMARY, chain_list, ft_rate, andone, n_boot=N_BOOT, seed=SEED)
    small = tables["count"].loc[chain_list, pt.OUTCOMES]
    small_cells = [(ch, o, int(small.loc[ch, o])) for ch in chain_list for o in pt.OUTCOMES if small.loc[ch, o] < vl.MIN_CELL_SHOTS]
    r.p(
        f"V = sum over the five outcomes of the raw share times the expected points, primary make model (structural, pooled slopes), free-throw rate {ft_rate:.3f}. Intervals: {N_BOOT} bootstrap resamples of shots within chain, "
        f"make model refitted each time ({failed} failed). Cells under {vl.MIN_CELL_SHOTS} shots take the pooled family value (mix only): "
        + "; ".join(f"{ch} {o} {n}" for ch, o, n in small_cells)
        + "."
    )
    others = {}
    for spec in (SENSITIVITY, "release", "catch"):
        others[spec], _, _ = vl.run(d, spec, chain_list, ft_rate, andone)
    rows = []
    for ch in [*chain_list, "pooled"]:
        lo, hi = ci(v_draws.loc[v_draws["chain"] == ch, "V_own"])
        rows.append(
            {
                "chain": f"{ch} (thin)" if ch in THIN else ch,
                "shots": int(vt.loc[ch, "shots"]),
                "V (points per shot)": vt.loc[ch, "V_own"],
                "95% interval": f"[{lo:.3f}, {hi:.3f}]",
                "V standardized": vt.loc[ch, "V_std"],
                "V under (i) family slopes": others[SENSITIVITY].loc[ch, "V_own"],
                "V under (ii)": others["release"].loc[ch, "V_own"],
                "V under (iii)": others["catch"].loc[ch, "V_own"],
            }
        )
    vtab = pd.DataFrame(rows)
    r.table(vtab)
    rank_i = vt.loc[chain_list, "V_own"]
    taus = {}
    for spec in (SENSITIVITY, "release", "catch"):
        taus[spec] = (kendalltau(rank_i, others[spec].loc[chain_list, "V_own"])[0], kendalltau(rank_i.drop(list(THIN)), others[spec].loc[[x for x in chain_list if x not in THIN], "V_own"])[0])
    r.p(
        f"Kendall's tau of the chain ranking by V against the primary: (i) family slopes {taus[SENSITIVITY][0]:.2f} ({taus[SENSITIVITY][1]:.2f} without pass_other); "
        f"(ii) {taus['release'][0]:.2f} ({taus['release'][1]:.2f} without pass_other); "
        f"(iii) {taus['catch'][0]:.2f} ({taus['catch'][1]:.2f} without pass_other)."
    )

    r.h(3, "C1. Decomposition")
    r.p(
        "Identity: V(chain) - V(reference) = mix + openness + other, exactly. mix and openness are the Kitagawa terms on the standardized expected points "
        "(each chain's openness applied to the pooled mix of shooters, distances and shot clocks); other is what the chain's own shooters, distances and clocks add "
        "beyond that, relative to the reference. 95% intervals from the same bootstrap."
    )
    out_rows = []
    for ref in ("pooled", "pick_kick"):
        rows = []
        for ch in chain_list:
            if ch == ref:
                continue
            row = dec[(dec["reference"] == ref) & (dec["chain"] == ch)].iloc[0]
            dd = dec_draws[(dec_draws["reference"] == ref) & (dec_draws["chain"] == ch)]
            rec = {"chain": f"{ch} (thin)" if ch in THIN else ch}
            for part in ("total", "mix", "openness", "other"):
                lo, hi = ci(dd[part])
                rec[part] = f"{row[part]:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                out_rows.append({"reference": ref, "chain": ch, "part": part, "value": row[part], "ci_low": lo, "ci_high": hi})
            rec["check: parts - total"] = row["mix"] + row["openness"] + row["other"] - row["total"]
            rows.append(rec)
        r.p(f"Against {'the pooled half court' if ref == 'pooled' else 'pick_kick'} (points per shot):")
        r.table(pd.DataFrame(rows), floatfmt=".1e")
    pd.DataFrame(out_rows).to_csv(REPORTS_DIR / "design_06_value.csv", index=False, float_format="%.5f")

    r.h(3, "C2. Game-level (cluster) bootstrap, sensitivity")
    g_draws, g_thin, g_failed = vl.cluster_bootstrap(d, PRIMARY, chain_list, ft_rate, andone, n_boot=N_BOOT, seed=SEED)
    r.p(
        f"Shots in the same game share teams, opponents and shooters, so the shot-level intervals above may be too narrow. Here the ten games are resampled "
        f"with replacement ({N_BOOT} draws, seed {SEED}), the primary make model is refitted in each draw ({g_failed} failed), and V and the decomposition against "
        f"the pooled half court are recomputed. A chain with fewer than {vl.MIN_CELL_SHOTS} shots in a draw is left out of that draw. With ten clusters the "
        "bootstrap is coarse and tends to understate variance. The primary intervals are unchanged; this is a sensitivity. Against the pooled half court, "
        "an interval that includes zero is one that includes the pooled value."
    )
    thin_rows = []
    for ch in chain_list:
        used = int((g_draws["chain"] == ch).sum())
        thin_rows.append({"chain": ch, "shots": int((d["chain_coarse"] == ch).sum()), f"draws with fewer than {vl.MIN_CELL_SHOTS} shots or missing (%)": 100 * g_thin[ch].mean(), "draws used": used})
    r.table(pd.DataFrame(thin_rows), floatfmt=".1f")
    rows, changed = [], []
    for ch in chain_list:
        est = dec[(dec["reference"] == "pooled") & (dec["chain"] == ch)].iloc[0]
        sd = dec_draws[(dec_draws["reference"] == "pooled") & (dec_draws["chain"] == ch)]
        gd = g_draws[g_draws["chain"] == ch]
        for part in ("total", "mix", "openness", "other"):
            slo, shi = ci(sd[part])
            glo, ghi = ci(gd[part]) if len(gd) else (np.nan, np.nan)
            s_ex, g_ex = not (slo <= 0 <= shi), not (glo <= 0 <= ghi)
            flip = s_ex != g_ex
            if flip:
                changed.append(f"{ch} {part}")
            rows.append(
                {
                    "chain": ch,
                    "part": part,
                    "estimate": f"{est[part]:+.3f}",
                    "shot-level 95%": f"[{slo:+.3f}, {shi:+.3f}]",
                    "game-level 95%": f"[{glo:+.3f}, {ghi:+.3f}]",
                    "excludes zero (shot / game)": f"{'yes' if s_ex else 'no'} / {'yes' if g_ex else 'no'}",
                    "conclusion changes": "yes" if flip else "",
                }
            )
    r.table(pd.DataFrame(rows))
    r.p("Conclusions that change under the game-level bootstrap: " + ("; ".join(changed) if changed else "none") + ".")
    op_rank = {spec: vl.run(d, spec, chain_list, ft_rate, andone)[1] for spec in (SENSITIVITY, "release", "catch")}
    base_open = dec[dec["reference"] == "pooled"].set_index("chain")["openness"]
    r.p(
        "Kendall's tau of the ranking by the openness part (against pooled) under the other specifications against the primary: "
        + ", ".join(f"{SPEC_LABEL[sp]} {kendalltau(base_open, op_rank[sp][op_rank[sp]['reference'] == 'pooled'].set_index('chain')['openness'].reindex(base_open.index))[0]:.2f}" for sp in (SENSITIVITY, "release", "catch"))
        + "."
    )

    # ------------------------------------------------------------ D. validation
    r.h(2, "D. Validation")
    r.h(3, "D1. Shot-level calibration (the real test)")
    val = att["value"].to_numpy()
    ado = att["family"].map(andone).to_numpy()
    real = pt.realised_points(att["outcome"], att["three"], att["fouled"], att["ft_made"]).to_numpy()
    cal_rows, summary, cal_pooled = [], [], None
    for name, p in ((SPEC_LABEL[PRIMARY], logo[PRIMARY]), (SPEC_LABEL[SENSITIVITY], logo[SENSITIVITY]), (SPEC_LABEL["release"], logo["release"]), ("shotQuality / 100", sq)):
        ep = pt.expected_points_made(val, p, ado, ft_rate)
        dec_ = pd.qcut(pd.Series(ep).rank(method="first"), 10, labels=False) + 1
        t = pd.DataFrame({"decile": dec_, "ep": ep, "real": real}).groupby("decile").agg(shots=("ep", "size"), predicted=("ep", "mean"), realised=("real", "mean"), sd=("real", "std")).reset_index()
        t["95% interval of realised"] = [f"[{m - 1.96 * s / np.sqrt(n):.2f}, {m + 1.96 * s / np.sqrt(n):.2f}]" for m, s, n in zip(t["realised"], t["sd"], t["shots"])]
        t["inside"] = [(lo <= p_ <= hi) for p_, lo, hi in zip(t["predicted"], t["realised"] - 1.96 * t["sd"] / np.sqrt(t["shots"]), t["realised"] + 1.96 * t["sd"] / np.sqrt(t["shots"]))]
        summary.append({"predictor": name, "mean |predicted - realised| over deciles": float((t["predicted"] - t["realised"]).abs().mean()), "deciles inside the interval": int(t["inside"].sum()), "Spearman(predicted, realised) over shots": spearmanr(ep, real)[0]})
        if name == SPEC_LABEL[PRIMARY]:
            cal_rows = t.drop(columns=["sd"])
        if name == SPEC_LABEL[SENSITIVITY]:
            cal_pooled = t.drop(columns=["sd"])
    r.p(f"Expected points per attempt from the leave-one-game-out predictions against the points actually scored (field goal plus free throws made on and-ones), {len(att)} half-court attempts, deciles of predicted expected points. Primary, structural with pooled slopes (i-p):")
    r.table(cal_rows)
    r.p("Sensitivity, structural with family slopes (i):")
    r.table(cal_pooled)
    summ = pd.DataFrame(summary)
    r.table(summ)
    b_, a_ = summ.iloc[0], summ.iloc[1]
    better = (b_["mean |predicted - realised| over deciles"] < a_["mean |predicted - realised| over deciles"]) and (b_["deciles inside the interval"] >= a_["deciles inside the interval"])
    r.p(
        f"Pooled slopes against family slopes: mean decile error {b_['mean |predicted - realised| over deciles']:.3f} against {a_['mean |predicted - realised| over deciles']:.3f}, "
        f"{int(b_['deciles inside the interval'])} against {int(a_['deciles inside the interval'])} deciles inside the interval. "
        + ("Calibration improves with pooled slopes. " if better else "Calibration does not clearly improve with pooled slopes. ")
        + "This was the pre-stated criterion, and the pooled-slope model also has fewer parameters (9 against 15), so it is the primary from this version on."
    )

    r.h(3, "D2. Game level (weak tests)")
    games = io.load_matches()
    rows = []
    for g in games["gameId"]:
        test = (d["gameId"] == g).to_numpy()
        vt_g, _, _ = vl.run(d[~test].reset_index(drop=True), PRIMARY, chain_list, ft_rate, andone)
        dg = d[test]
        for side in ("home", "away"):
            tid = games.loc[games["gameId"] == g, f"{side}_team.id"].item()
            mine = dg[dg["offTeamId"] == tid]
            rows.append(
                {
                    "gameId": g,
                    "team": tid,
                    "home": side == "home",
                    "points": int(games.loc[games["gameId"] == g, f"{side}_score"].item()),
                    "V_sum": float(mine["chain_coarse"].map(vt_g["V_own"]).sum()),
                    "shots": len(mine),
                }
            )
    tg = pd.DataFrame(rows)
    tg["V_mean"] = tg["V_sum"] / tg["shots"]
    mg = tg.pivot(index="gameId", columns="home", values=["points", "V_sum", "V_mean"])
    margin = pd.DataFrame(
        {
            "points_margin": mg[("points", True)] - mg[("points", False)],
            "V_margin": mg[("V_sum", True)] - mg[("V_sum", False)],
            "V_mean_margin": mg[("V_mean", True)] - mg[("V_mean", False)],
        }
    )
    ols_c = sm.OLS(margin["points_margin"], sm.add_constant(margin["V_mean_margin"])).fit()
    ols_b = sm.OLS(margin["points_margin"], sm.add_constant(margin["V_margin"])).fit()
    ols_a = sm.OLS(tg["points"], sm.add_constant(tg[["V_sum"]].assign(home=tg["home"].astype(float)))).fit()
    r.p(
        "V summed over each team's created half-court shots in the value sample, with V refitted without that game (leave-one-game-out). "
        "Summed V covers only usable half-court shots and fouled misses, not transition, other free throws or unusable chances, so it is a partial measure of a team's offense."
    )
    r.table(
        pd.DataFrame(
            [
                {"test": "(b) home margin on V margin, 10 games (headline)", "n": 10, "slope": ols_b.params["V_margin"], "slope se": ols_b.bse["V_margin"], "p": ols_b.pvalues["V_margin"], "Pearson r": pearsonr(margin["V_margin"], margin["points_margin"])[0], "Spearman": spearmanr(margin["V_margin"], margin["points_margin"])[0]},
                {"test": "(a) team points on summed V with a home effect, 20 team-games", "n": 20, "slope": ols_a.params["V_sum"], "slope se": ols_a.bse["V_sum"], "p": ols_a.pvalues["V_sum"], "Pearson r": pearsonr(tg["V_sum"], tg["points"])[0], "Spearman": spearmanr(tg["V_sum"], tg["points"])[0]},
            ]
        )
    )
    r.table(
        pd.DataFrame(
            [
                {"test": "(c) supplementary: home margin on the margin of mean V per shot, 10 games", "n": 10, "slope": ols_c.params["V_mean_margin"], "slope se": ols_c.bse["V_mean_margin"], "p": ols_c.pvalues["V_mean_margin"], "Pearson r": pearsonr(margin["V_mean_margin"], margin["points_margin"])[0], "Spearman": spearmanr(margin["V_mean_margin"], margin["points_margin"])[0]},
            ]
        )
    )
    r.p(
        f"Summed V is close to 1 point times the number of created shots (correlation of V_sum with the shot count over the 20 team-games: {pearsonr(tg['V_sum'], tg['shots'])[0]:.3f}), "
        "so tests (a) and (b) mostly measure shot volume in the value sample, not shot quality. Test (c) removes volume by using the mean V per shot. "
        "With 10 games none of these can support or reject the value measure; they are reported because the design names them."
    )
    r.p("The Sandholtz form (team, opponent and home effects) is not identified here: 20 team-games cover 17 teams.")

    r.h(3, "D3. Expected points against shotQuality")
    ep_i = pt.expected_points_made(val, fits[PRIMARY].predict(att), ado, ft_rate)
    rows = [{"family": "all", "n": len(att), "Spearman(expected points, shotQuality)": spearmanr(ep_i, att["shotQuality"])[0]}]
    pm = fits[PRIMARY].predict(att)
    for f in pt.SHOT_FAMILIES:
        mm = (att["family"] == f).to_numpy()
        rows.append({"family": f, "n": int(mm.sum()), "Spearman(expected points, shotQuality)": spearmanr(pm[mm], att.loc[mm, "shotQuality"])[0]})
    r.p("In-sample predictions of the primary model; within a family the comparison is on make probability.")
    r.table(pd.DataFrame(rows))

    # ------------------------------------------------------------ F. openness through the mix
    # ------------------------------------------------------------ E. summary
    r.h(2, "E. V per chain in one sentence each")
    pooled_v = vt.loc["pooled", "V_own"]
    for ch in chain_list:
        row = dec[(dec["reference"] == "pooled") & (dec["chain"] == ch)].iloc[0]
        lo, hi = ci(v_draws.loc[v_draws["chain"] == ch, "V_own"])
        # the statement uses the paired interval of the difference (same draws), not the chain's own V interval against the pooled point
        tlo, thi = ci(dec_draws.loc[(dec_draws["reference"] == "pooled") & (dec_draws["chain"] == ch), "total"])
        parts = sorted((("mix", row["mix"]), ("openness", row["openness"]), ("other", row["other"])), key=lambda x: -abs(x[1]))
        thin = " (thin cell)" if ch in THIN else ""
        excl = "includes" if tlo <= 0 <= thi else "excludes"
        r.p(
            f"- **{ch}**{thin}: {vt.loc[ch, 'V_own']:.2f} points per shot [{lo:.2f}, {hi:.2f}], {row['total']:+.3f} against the pooled {pooled_v:.2f} "
            f"(paired interval of the difference [{tlo:+.3f}, {thi:+.3f}], {excl} zero); the largest part is {parts[0][0]} ({parts[0][1]:+.3f}), then {parts[1][0]} ({parts[1][1]:+.3f}) and {parts[2][0]} ({parts[2][1]:+.3f})."
        )

    section_f(r, c, ev, windows)
    section_g(r, dec, vt)
    section_h(r, d)
    section_i(r, d, chain_list, ft_rate, andone, vt, dec, dec_draws, g_draws)
    section_j(r, ev, d)

    r.write(OUT_PATH)
    print(f"wrote {OUT_PATH}; value bootstrap failures {failed}; five-outcome mix bootstrap failures {failed5}")


if __name__ == "__main__":
    main()
