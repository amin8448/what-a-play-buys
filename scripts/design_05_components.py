"""Design phase 2, step 3: the mix and openness components.

Writes reports/design_05_components.md. Needs the tracking cache (built if missing).

Run: uv run python scripts/design_05_components.py
"""

from __future__ import annotations

import os

# The bootstrap refits many small models; multithreaded BLAS only adds contention here.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from analytics_cup import chains, contest, mix
from analytics_cup import openness as op
from analytics_cup import plotting as pl
from analytics_cup import shots as sh
from analytics_cup.paths import REPORTS_DIR
from analytics_cup.stats import wilson_interval

OUT_PATH = REPORTS_DIR / "design_05_components.md"
SEED = 20261001
N_BOOT_MIX = 500
N_BOOT_CIF = 1000
MIN_CELL = 25
THIN_CELL = 5
CIF_TIMES = (0.5, 0.8, 1.0)
CHAIN_ORDER = ["pick", "drive", "drive_kick", "drive_pop", "pick_kick", "handoff", "offball", "iso_post", "pass_other", "none_orb", "none_set"]

# Covariates per population: column -> reference level, and the explicit pooling applied first.
COX_SPECS = {
    "catch shooters": {
        "prep": {"chain": ("chain_coarse", {"none_orb": "none", "none_set": "none"}), "cov": ("coverage", None), "fam": ("family", None)},
        "refs": {"chain": "pick_kick", "cov": "no pick", "fam": "three", "clock": "7-14"},
    },
    "handlers": {
        "prep": {"cov": ("coverage", {"under": "under or switch", "switch": "under or switch"}), "fam": ("family", {"paint": "paint or mid", "mid": "paint or mid"})},
        "refs": {"cov": "over-soft", "fam": "three", "clock": "7-14"},
    },
    "self-creators": {
        "prep": {"cov": ("coverage", {"over-show": "pick", "over-soft": "pick", "under": "pick", "switch": "pick"}), "fam": ("family", None)},
        "refs": {"chain": "drive", "cov": "no pick", "fam": "paint", "clock": "7-14"},
    },
}


class Report:
    def __init__(self) -> None:
        self.parts: list[str] = []

    def h(self, level: int, text: str) -> None:
        self.parts.append(f"\n{'#' * level} {text}\n")

    def p(self, text: str) -> None:
        self.parts.append(text + "\n")

    def table(self, df: pd.DataFrame, floatfmt: str = ".3f", index: bool = False) -> None:
        if df.empty:
            self.parts.append("_(none)_\n")
            return
        self.parts.append(df.astype(object).to_markdown(index=index, floatfmt=floatfmt) + "\n")

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.parts), encoding="utf-8")


def nstr(n: int) -> str:
    return f"{n}*" if n < MIN_CELL else str(n)


def fmt_ci(v: float, lo: float, hi: float, pct: bool = True) -> str:
    return f"{100 * v:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]" if pct else f"{v:.2f} [{lo:.2f}, {hi:.2f}]"


def openness_frame(c: pd.DataFrame, k: pd.DataFrame) -> pd.DataFrame:
    """Half-court shots with a catch, no stoppage, known population, with event time and covariates."""
    d = c.merge(k.drop(columns=[x for x in k.columns if x in c.columns]), left_on="id", right_on="shot_id")
    d = d[(~d["chance_transition"]) & d["has_catch"].astype(bool) & (d["coverage_group"] != "excluded") & d["shotClock"].notna()]
    d = d[~d["stoppage_in_span"].fillna(True).astype(bool)].copy()
    d["coverage"] = d["coverage_group"].fillna("no pick")
    d["clock"] = op.clock_bin(d["shotClock"])
    d = d.join(op.event_table(d, 5)[["population", "time", "event"]])
    d = d[d["population"].notna()].copy()
    d["chain_creator"] = np.where(d["shooter_role"] == "driver", "drive", "iso_post")
    return d


def cox_input(g: pd.DataFrame, pop: str) -> tuple[pd.DataFrame, dict[str, str]]:
    spec = COX_SPECS[pop]
    x = g.copy()
    for new, (col, mapping) in spec["prep"].items():
        x[new] = op.pool_levels(x[col], mapping=mapping)
    if pop == "self-creators":
        x["chain"] = x["chain_creator"]
    return x, spec["refs"]


def cox_block(r: Report, g: pd.DataFrame, pop: str) -> dict[str, dict]:
    x, refs = cox_input(g, pop)
    frame, _ = op.cox_frame(x, refs)
    out = {}
    r.p(f"Covariates and reference levels: {', '.join(f'{k} = {v}' for k, v in refs.items())}. Levels after pooling: " + "; ".join(f"{k}: {x[k].value_counts().to_dict()}" for k in refs))
    for cause, label in ((op.ARRIVAL, "arrival"), (op.RELEASE, "release with no defender within 5 ft")):
        res = op.fit_cause_specific(frame, cause)
        out[label] = res
        per = res["events"] / res["params"]
        weak = " Weak: under 10 events per parameter." if per < 10 else ""
        r.p(f"**Cause: {label}.** n = {res['n']}, events = {res['events']}, parameters = {res['params']} ({per:.1f} events per parameter), concordance {res['concordance']:.3f}.{weak}")
        t = res["hr"].merge(res["ph"].rename(columns={"test_statistic": "schoenfeld_stat", "p": "schoenfeld_p"}), on="term", how="left")
        t["hazard ratio [95% CI]"] = [f"{h:.2f} [{lo:.2f}, {hi:.2f}]" for h, lo, hi in zip(t["hazard_ratio"], t["ci_low"], t["ci_high"])]
        r.table(t[["term", "hazard ratio [95% CI]", "p", "schoenfeld_p"]])
        bad = t[t["schoenfeld_p"] < 0.05]["term"].tolist()
        if bad:
            r.p(f"Proportional hazards rejected at 5% for: {', '.join(bad)}. Their hazard ratios are averages over time and should be read as such.")
    return out


def used_share(sel: pd.DataFrame, family: str) -> tuple[float, str]:
    """Share (percent) selected by the rule: adjusted where it differs from raw by more than its interval width."""
    s = sel.loc[family]
    if s["differs"] == "yes":
        return float(s["adjusted % [95% CI]"].split(" ")[0]), "adjusted"
    return float(s["raw %"]), "raw"


EXCHANGE_FRAMES = (1, 3)  # a pass this short from the setter is the handoff exchange itself


def exchange_catch(shots: pd.DataFrame, actions: pd.DataFrame) -> pd.Series:
    """True where the shooter's catch is recorded as a pass of 1 to 3 frames from the setter of the shooter's last handoff.

    The handoff is the last one in which the shooter was an actor (`actions`
    from `chains.build_chains`, rows with a shooter slot); its setter is the
    second actor. The pass is the last completed pass to the shooter
    (`last_pass_*`); its length is catch frame minus release frame.
    """
    h = actions[(actions["kind"] == "handoff") & actions["shooter_slot"].notna()].drop_duplicates("shot_id", keep="last").set_index("shot_id")
    setter = shots["id"].map(h["actor_2"])
    frames = shots["last_pass_catch_frame"] - shots["last_pass_frame"]
    return (shots["last_pass_passer"] == setter) & frames.between(*EXCHANGE_FRAMES)


def handoff_exchange(r: Report, ev: dict[str, pd.DataFrame], k: pd.DataFrame) -> None:
    """Section D: catch gap of handoff receivers whose catch is the exchange, against the other receivers and pick_kick."""
    base = sh.build_shot_table(ev)
    c, actions = chains.build_chains(base[base["usable_b"]].reset_index(drop=True), ev)
    c = c.merge(k[["shot_id", "gap_catch"]].rename(columns={"shot_id": "id"}), on="id", how="left")
    hc = c[~c["chance_transition"]]
    rec = hc[hc["chain"] == "handoff_receiver"]
    ex = exchange_catch(rec, actions)
    pk = hc[hc["chain"] == "pick_kick"]
    ref = float(pk["gap_catch"].median())
    groups = {
        "receiver, catch recorded as a 1 to 3 frame pass from the setter": rec[ex],
        "receiver, other catches": rec[~ex],
        "pick_kick (reference)": pk,
    }
    rows = []
    for label, g in groups.items():
        gap = g["gap_catch"].dropna()
        rows.append(
            {
                "group": label,
                "shots": len(g),
                "with a catch gap": len(gap),
                "median catch gap (ft)": gap.median(),
                "IQR (ft)": f"{gap.quantile(0.25):.1f} to {gap.quantile(0.75):.1f}",
                "median minus pick_kick median (ft)": gap.median() - ref,
            }
        )
    r.h(2, "D. Handoff receivers whose catch is the exchange")
    r.p(
        f"Half-court usable attempts labeled handoff_receiver: {len(rec)}. For {int(ex.sum())} of them the last pass to the shooter comes from the setter of the "
        f"shooter's last handoff and lasts {EXCHANGE_FRAMES[0]} to {EXCHANGE_FRAMES[1]} frames, so the recorded catch is the handoff exchange itself "
        "(`exchange_catch` in the script). Catch gap: the nearest defender at the catch frame (`contest.gap_catch`). Reference: half-court usable "
        "pick_kick attempts. All shot families, no stoppage or coverage filter. Descriptive only; no test."
    )
    r.table(pd.DataFrame(rows), floatfmt=".2f")


def main() -> None:
    ev, c, windows = pl.load_figure_inputs()
    k = contest.build_contest(c, windows)

    r = Report()
    r.h(1, "Design 05: mix and openness components")
    r.p(
        "Two components of the created-shot value. **Mix**: which shot family (rim, paint, mid, three) each chain produces. "
        "**Openness**: how soon after the catch a defender gets within 5 ft, as competing risks against the release. "
        "Definitions are in the `analytics_cup.mix` and `analytics_cup.openness` docstrings. Half-court shots only; coverage `excluded` (ice, blitz) removed. "
        f"Cells under {MIN_CELL} shots marked with *. Seeds fixed ({SEED}). Generated by `scripts/design_05_components.py`. "
        "New dependencies for this step: statsmodels (multinomial logit, OLS) and lifelines (Cox models); see docs/dependencies.md."
    )

    # ------------------------------------------------------------------ mix
    d = mix.prepare(c)
    levels = mix.factor_levels(d)
    res = mix.fit(d, levels)
    r.h(2, "A. Mix")
    r.p(
        f"Sample: {len(d)} half-court shots with a shot clock. Multinomial logit, reference family `three`; references: "
        + ", ".join(f"{k} = {v}" for k, v in mix.REFERENCE.items())
        + f". Parameters: {res.params.size} ({len(mix.FAMILIES) - 1} equations of {res.params.shape[0]}). Converged: {bool(res.mle_retvals['converged'])}."
    )
    ct = pd.crosstab(d["chain_coarse"], d["family"]).reindex(columns=mix.FAMILIES)
    thin = [(ch, f, int(ct.loc[ch, f])) for ch in ct.index for f in mix.FAMILIES if ct.loc[ch, f] < THIN_CELL]
    r.p(
        f"Thin cells (chain by family under {THIN_CELL} shots): "
        + "; ".join(f"{ch} {f} {n}" for ch, f, n in thin)
        + ". Their coefficients sit near separation and their asymptotic standard errors are unreliable, which is why the adjusted shares use a refitting bootstrap. "
        f"Events per parameter in the weakest equation (mid, {int((d['family'] == 'mid').sum())} shots over {res.params.shape[0]} parameters): "
        f"{(d['family'] == 'mid').sum() / res.params.shape[0]:.1f}, below the usual 10."
    )
    r.h(3, "A1. Coefficients (log relative risk against three), standard errors in brackets")
    coef = mix.coefficient_table(res, levels, d)
    coef["cell"] = [f"{b:.2f} ({s:.2f})" for b, s in zip(coef["coef"], coef["se"])]
    r.table(coef.pivot(index="term", columns="family vs three", values="cell").reindex(columns=mix.FAMILIES[1:]).reset_index())

    r.h(3, "A2. Raw shares with Jeffreys 95% intervals (percent)")
    for by in ("chain_coarse", "coverage"):
        raw = mix.raw_shares(d, by)
        raw["cell"] = [fmt_ci(v, lo, hi) for v, lo, hi in zip(raw["share"], raw["ci_low"], raw["ci_high"])]
        w = raw.pivot(index=by, columns="family", values="cell").reindex(columns=mix.FAMILIES)
        w.insert(0, "shots", raw.groupby(by)["shots"].first().map(nstr))
        order = CHAIN_ORDER if by == "chain_coarse" else ["no pick", "over-show", "over-soft", "under", "switch"]
        r.table(w.reindex([o for o in order if o in w.index]).reset_index())

    chains = [ch for ch in CHAIN_ORDER if ch in set(d["chain_coarse"]) and ch not in mix.NOT_ADJUSTABLE]
    adj = mix.adjusted_shares(res, d, levels, chains)
    draws, failed = mix.bootstrap_adjusted(d, chains, n_boot=N_BOOT_MIX, seed=SEED)
    lo = draws.groupby("chain_coarse")[mix.FAMILIES].quantile(0.025)
    hi = draws.groupby("chain_coarse")[mix.FAMILIES].quantile(0.975)
    raw = mix.raw_shares(d, "chain_coarse")
    rows = []
    for ch in CHAIN_ORDER:
        if ch not in set(d["chain_coarse"]):
            continue
        for fam in mix.FAMILIES:
            rr = raw[(raw["chain_coarse"] == ch) & (raw["family"] == fam)].iloc[0]
            row = {"chain": ch, "family": fam, "raw %": 100 * rr["share"]}
            if ch in mix.NOT_ADJUSTABLE:
                row.update({"adjusted % [95% CI]": "not adjustable", "difference (pts)": np.nan, "CI width (pts)": np.nan, "differs": ""})
            else:
                a = adj.loc[adj["chain_coarse"] == ch, fam].item()
                l, h = lo.loc[ch, fam], hi.loc[ch, fam]
                diff, width = 100 * (a - rr["share"]), 100 * (h - l)
                row.update({"adjusted % [95% CI]": fmt_ci(a, l, h), "difference (pts)": diff, "CI width (pts)": width, "differs": "yes" if abs(diff) > width else ""})
            rows.append(row)
    comp = pd.DataFrame(rows)
    r.h(3, "A3. Adjusted versus raw shares")
    r.p(
        "Adjusted: standardized to the pooled half-court mix of shot clock and start type, coverage from each chain's own distribution. "
        f"Intervals: stratified bootstrap over shots, {N_BOOT_MIX} resamples, model refitted each time ({failed} refits failed and were skipped). "
        "Selection rule: raw and adjusted should agree; where they differ by more than the adjusted interval width (`differs`), the adjusted share is the one used downstream. "
        "`none_orb` and `none_set` are defined by the chance start type and are not adjustable; their raw shares are used."
    )
    r.table(comp, floatfmt=".1f")
    n_diff = int((comp["differs"] == "yes").sum())
    r.p(f"Cells where raw and adjusted differ by more than the interval width: {n_diff} of {int(comp['difference (pts)'].notna().sum())}.")

    # ------------------------------------------------------------ openness
    o = openness_frame(c, k)
    r.h(2, "B. Openness")
    pops = o.groupby("population").agg(shots=("id", "size"), arrivals=("event", lambda e: int((e == op.ARRIVAL).sum())), releases=("event", lambda e: int((e == op.RELEASE).sum())), median_hold=("hold_time", "median"))
    r.p(
        "Sample: half-court shots with a catch and no stoppage between catch and release. Catch shooters use the first arrival after the catch; handlers and self-creators "
        "use the start of the contest that exists at release (`arrival_last`). r = 5 ft. A defender reaching 5 ft on the release frame counts as an arrival. "
        f"Times carry half a frame ({op.HALF_FRAME:.2f} s) so that shooters covered at the catch have a positive event time."
    )
    r.table(pops.reset_index(), floatfmt=".2f")
    r.p(
        "Openness at release does not mean the same thing for every family: a layup contested within 5 ft is the normal case, a contested catch-and-shoot three is not. "
        "This component describes timing only; the points component conditions on family."
    )

    cs = o[o["population"] == "catch shooters"]
    grid = np.round(np.arange(0.0, 3.001, 0.02), 2)
    r.h(3, "B1. Cumulative incidence of a contest, catch shooters (percent, 95% bootstrap interval)")
    rows = []
    curves = {}
    for ch in CHAIN_ORDER + ["all"]:
        g = cs if ch == "all" else cs[cs["chain_coarse"] == ch]
        if g.empty:
            continue
        cv = op.cif_with_bootstrap(g["time"], g["event"], grid, n_boot=N_BOOT_CIF, seed=SEED)
        curves[ch] = cv
        row = {"chain": ch, "shots": nstr(len(g)), "covered at catch %": 100 * op.cif_at(op.aalen_johansen(g["time"], g["event"]), [op.HALF_FRAME])[0]}
        for t in CIF_TIMES:
            p = cv.loc[np.isclose(cv["time"], t)].iloc[0]
            row[f"by {t} s"] = fmt_ci(p["cif"], p["ci_low"], p["ci_high"])
        row["median hold (s)"] = g["hold_time"].median()
        row["contested by release %"] = 100 * (g["event"] == op.ARRIVAL).mean()
        rows.append(row)
    r.table(pd.DataFrame(rows), floatfmt=".1f")
    r.p("`contested by release` is the cumulative incidence at the end of follow-up (no censoring other than the release). Chains marked * are shown but not drawn in the figure.")

    r.h(3, "B2. Cause-specific Cox models")
    cox = {}
    for pop in ("catch shooters", "handlers", "self-creators"):
        r.h(4, pop)
        cox[pop] = cox_block(r, o[o["population"] == pop], pop)

    r.h(3, "B3. Sensitivity to the radius, catch shooters")
    rows = []
    for rad in (3, 4, 5):
        e = op.event_table(cs, rad)
        for ch in CHAIN_ORDER:
            m = cs["chain_coarse"] == ch
            if m.sum() < MIN_CELL:
                continue
            cv = op.aalen_johansen(e.loc[m, "time"], e.loc[m, "event"])
            rows.append({"r_ft": rad, "chain": ch, "cif_0.8": float(op.cif_at(cv, [0.8])[0])})
    sens = pd.DataFrame(rows).pivot(index="chain", columns="r_ft", values="cif_0.8")
    rank = sens.rank(ascending=False)
    out = pd.DataFrame({"chain": sens.index})
    for rad in (3, 4, 5):
        out[f"r = {rad}: % by 0.8 s"] = (100 * sens[rad]).round(1).to_numpy()
        out[f"r = {rad}: rank"] = rank[rad].astype(int).to_numpy()
    r.p(f"Chains with at least {MIN_CELL} catch shooters; rank 1 = most often contested by 0.8 s.")
    r.table(out, floatfmt=".1f")
    taus = {rad: kendalltau(rank[rad], rank[5])[0] for rad in (3, 4)}
    r.p(f"Kendall's tau between chain rankings: r = 3 against r = 5, {taus[3]:.2f}; r = 4 against r = 5, {taus[4]:.2f}.")

    r.h(3, "B4. Gap at the catch (supporting outcome), catch shooters")
    x, refs = cox_input(cs, "catch shooters")
    ols = op.gap_catch_ols(x.dropna(subset=["gap_catch"]), refs)
    t = pd.DataFrame({"term": ols.params.index, "coef (ft)": ols.params.to_numpy(), "robust se": ols.bse.to_numpy(), "p": ols.pvalues.to_numpy()})
    t["term"] = t["term"].str.replace(r"C\((\w+), Treatment\(reference='[^']*'\)\)\[T\.", r"\1=", regex=True).str.rstrip("]")
    r.p(f"OLS with HC3 standard errors, n = {int(ols.nobs)}, R squared {ols.rsquared:.3f}. Same covariates and references as the catch-shooter Cox model.")
    r.table(t)

    r.h(3, "B5. Sensitivity to tracking detection, catch shooters")
    full = cs["arrival_det_r5"] == 1
    r.p(
        "`arrival_det_r5` is the share of frames from the catch to the arrival (or to the release when no defender arrives) on which the shooter and the "
        "nearest defender are both detected. Extrapolated positions carry a 90% error bound averaging 4.4 to 5.2 ft, close to the 5 ft radius, so the contest "
        f"measures are recomputed on shots detected on every frame of that span ({int(full.sum())} of {len(cs)} catch shooters, {100 * full.mean():.1f}%)."
    )
    rows = []
    for ch in CHAIN_ORDER:
        g = cs[cs["chain_coarse"] == ch]
        if len(g) < MIN_CELL:
            continue
        h = g[g["arrival_det_r5"] == 1]
        rows.append(
            {
                "chain": ch,
                "shots": len(g),
                "contested by release %": 100 * (g["event"] == op.ARRIVAL).mean(),
                "fully detected shots": len(h),
                "fully detected: contested by release %": 100 * (h["event"] == op.ARRIVAL).mean(),
            }
        )
    r.table(pd.DataFrame(rows), floatfmt=".1f")
    s = pl.figure_sample(c, windows, contest_df=k)
    fs = s[s["shooter_role"].isin(op.POPULATIONS["catch shooters"])]
    fs = fs.merge(k.drop(columns=[x for x in k.columns if x in fs.columns]), left_on="id", right_on="shot_id")
    fs = fs.assign(event=op.event_table(fs, 5)["event"].to_numpy())
    rows = []
    for ch in ("pick_kick", "drive_kick", "offball", "handoff"):
        g = fs[fs["chain_coarse"] == ch]
        rec, share = {"chain": ch}, {}
        for label, h in (("all", g), ("fully detected", g[g["arrival_det_r5"] == 1])):
            m = int((h["event"] == op.RELEASE).sum())
            lo, hi = wilson_interval(m, len(h))
            share[label] = 100 * m / len(h)
            rec[f"{label}: shots"] = len(h)
            rec[f"{label}: released uncontested"] = f"{share[label]:.0f}% [{100 * lo:.0f}, {100 * hi:.0f}]"
        rec["change (points, unrounded shares)"] = f"{share['fully detected'] - share['all']:+.1f}"
        rows.append(rec)
    r.p("The README's uncontested shares (figure sample: half-court threes by catch shooters, third-player shooters for the kick-out chains; design 06 section G), all shots against fully detected shots, Wilson 95% intervals:")
    r.table(pd.DataFrame(rows), floatfmt=".1f")

    # ------------------------------------------------------------ summary
    r.h(2, "C. What the two components say about each chain")
    r.p("Generated from the tables above: raw three share (adjusted where the rule selects it), rim share, and for catch shooters the share contested by 0.8 s and the arrival hazard ratio against pick_kick.")
    hr = cox["catch shooters"]["arrival"]["hr"].set_index("term")
    rows = []
    for ch in CHAIN_ORDER:
        if ch not in set(d["chain_coarse"]):
            continue
        sel = comp[(comp["chain"] == ch)].set_index("family")
        three, src3 = used_share(sel, "three")
        rim, _ = used_share(sel, "rim")
        row = {"chain": ch, "three %": three, "three source": src3, "rim %": rim}
        if ch in curves and ch in set(cs["chain_coarse"]) and (cs["chain_coarse"] == ch).sum() >= MIN_CELL:
            row["catch shooters contested by 0.8 s %"] = 100 * float(curves[ch].loc[np.isclose(curves[ch]["time"], 0.8), "cif"].iloc[0])
        key = f"chain={'none' if ch in ('none_orb', 'none_set') else ch}"
        row["arrival HR vs pick_kick"] = hr.loc[key, "hazard_ratio"] if key in hr.index else (1.0 if ch == "pick_kick" else np.nan)
        rows.append(row)
    r.table(pd.DataFrame(rows), floatfmt=".2f")

    handoff_exchange(r, ev, k)

    r.write(OUT_PATH)
    pd.DataFrame(rows).to_csv(REPORTS_DIR / "design_05_chain_summary.csv", index=False, float_format="%.4f")
    print(f"wrote {OUT_PATH}; mix bootstrap failures: {failed}")


if __name__ == "__main__":
    main()
