"""Design phase 2, step 1: contest dynamics after the catch.

Writes reports/design_03_contest.md from the tracking cache (built if missing),
and for section 7 (radius sensitivity) reports/figures/design_03_min_gap_ecdf.png
with the curves behind it as design_03_min_gap_ecdf.csv.

Run: uv run python scripts/design_03_contest.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from analytics_cup import chains, contest, geometry, io
from analytics_cup import openness as op
from analytics_cup import plotting as pl
from analytics_cup import shots as sh
from analytics_cup import tracking as tr
from analytics_cup.paths import GAME_IDS, REPORTS_DIR
from analytics_cup.stats import make_rate_table, wilson_interval

OUT_PATH = REPORTS_DIR / "design_03_contest.md"
MIN_CELL = 25
KEY_NOTE = (
    "Key definition: from 24 September 2026 the key is the FIBA rectangle (13.86 ft beyond the hoop center, |y| under 8 ft; "
    "`geometry.KEY_X_MAX`). Earlier versions of this report used the exploration notebook's wider paint region "
    "(19 ft beyond the hoop center), so key shares here are lower than in those versions."
)
COARSE_ORDER = ["pick", "drive", "drive_kick", "drive_pop", "pick_kick", "handoff", "offball", "iso_post", "pass_other", "none_orb", "none_set"]
COVERAGE_ORDER = ["over-show", "over-soft", "under", "switch", "excluded"]
ROLE_GROUP = {"third": "third", "handler": "handler"}  # every other slot is "other actor"
# section 7: radius sensitivity (5 ft stays the primary radius)
SENS_GRID = tuple(float(x) for x in np.round(np.arange(2.0, 8.0001, 0.5), 1))
SHARE_GRID = tuple(float(x) for x in np.round(np.arange(3.0, 7.0001, 0.5), 1))
SENS_CHAINS = ("pick_kick", "drive_kick", "offball", "handoff")
README_SHARES = {"pick_kick": (66, 55, 76), "drive_kick": (70, 52, 83), "offball": (56, 43, 67), "handoff": (38, 23, 55)}
SEED = 20261001
N_BOOT = 2000
FIG_PATH = REPORTS_DIR / "figures" / "design_03_min_gap_ecdf.png"


class Report:
    def __init__(self) -> None:
        self.parts: list[str] = []

    def h(self, level: int, text: str) -> None:
        self.parts.append(f"\n{'#' * level} {text}\n")

    def p(self, text: str) -> None:
        self.parts.append(text + "\n")

    def table(self, df: pd.DataFrame, floatfmt: str = ".2f", index: bool = False) -> None:
        if df.empty:
            self.parts.append("_(no shots)_\n")
            return
        self.parts.append(df.astype(object).to_markdown(index=index, floatfmt=floatfmt) + "\n")

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.parts), encoding="utf-8")


def nstr(n: int) -> str:
    return f"{n}*" if n < MIN_CELL else str(n)


def timing_table(d: pd.DataFrame, by: str, order: list[str], r: int) -> pd.DataFrame:
    """Arrival, margin, head start and closing summaries per group."""
    rows = []
    for key in [k for k in order if k in set(d[by])]:
        g = d[d[by] == key]
        arrived = g[~g[f"censored_r{r}"].astype(bool)]
        arrived_last = g[~g[f"censored_last_r{r}"].astype(bool)]
        rows.append(
            {
                by: key,
                "shots": nstr(len(g)),
                "censored": g[f"censored_r{r}"].astype(bool).mean(),
                "arrival (uncens.)": arrived[f"arrival_r{r}"].median(),
                "margin": g[f"margin_r{r}"].median(),
                "margin (arrived)": arrived[f"margin_r{r}"].median(),
                "censored_last": g[f"censored_last_r{r}"].astype(bool).mean(),
                "arrival_last (uncens.)": arrived_last[f"arrival_last_r{r}"].median(),
                "margin_last": g[f"margin_last_r{r}"].median(),
                "hold_time": g["hold_time"].median(),
                "gap_catch": g["gap_catch"].median(),
                "peak_pre_catch": g["peak_pre_catch"].median(),
                "closing_speed": g["closing_speed"].median(),
                "arrival frames detected": g[f"arrival_det_r{r}"].mean(),
            }
        )
    return pd.DataFrame(rows)


def radius_sensitivity(rep: Report, c: pd.DataFrame, windows: pd.DataFrame, k: pd.DataFrame, r: int) -> None:
    """Section 7: the calibration on a half-foot grid with leave one game out, shares by radius, and the minimum gap."""
    rep.h(2, "7. Radius sensitivity")
    rep.p("5 ft was chosen in section 2 and remains the primary radius; this section is a sensitivity analysis, not a re-selection.")

    cal = c[["id", "gameId", "contestLevel"]].merge(k[["shot_id", "gap_rel"]], left_on="id", right_on="shot_id")
    cal = cal[cal["gap_rel"].notna() & cal["contestLevel"].notna()].reset_index(drop=True)
    grid = contest.calibrate_r(cal["gap_rel"], cal["contestLevel"], rs=SENS_GRID)
    grid["youden_j"] = grid["sensitivity"] + grid["specificity"] - 1
    logo = contest.choose_r_logo(cal["gap_rel"], cal["contestLevel"], cal["gameId"], SENS_GRID, primary=float(r))
    rep.h(3, "7a. The calibration of section 2 on a half-foot grid, and leave one game out")
    rep.p(
        "Same rule, labels and shots as section 2, for r = 2 to 8 ft in half feet. Youden's J equals twice the balanced accuracy minus one, so it selects the same radius; "
        "`chosen` marks the highest balanced accuracy over all ten games (the smaller r wins a tie)."
    )
    rep.table(grid, floatfmt=".3f")
    counts = logo["r_chosen_ft"].value_counts().sort_index()
    rep.p("Leave one game out: the radius with the highest balanced accuracy on the other nine games, and the held-out game's balanced accuracy at that radius and at 5 ft.")
    rep.table(logo, floatfmt=".3f")
    rep.p(
        "Radius chosen on nine games: " + ", ".join(f"{v:g} ft for {n} held-out game{'s' if n > 1 else ''}" for v, n in counts.items())
        + f". Mean held-out balanced accuracy: {logo['balanced_accuracy_at_chosen'].mean():.3f} at the chosen radius, {logo[f'balanced_accuracy_at_{float(r):g}_ft'].mean():.3f} at 5 ft."
    )

    s = pl.figure_sample(c, windows, contest_df=k)
    fs = s[s["shooter_role"].isin(op.POPULATIONS["catch shooters"])]
    n_ch = fs["chain_coarse"].value_counts()
    fs = fs[fs["chain_coarse"].isin(n_ch[n_ch >= pl.MIN_SHOTS].index)].reset_index(drop=True)
    mg = contest.min_gap_after_catch(fs, windows).reindex(fs["id"]).reset_index(drop=True)
    if not ((mg <= r).to_numpy() == ~k.set_index("shot_id").loc[fs["id"], f"censored_r{r}"].astype(bool).to_numpy()).all():
        raise ValueError("the minimum-gap rule does not reproduce censored_r5")
    mins = {ch: mg[fs["chain_coarse"] == ch].to_numpy() for ch in [x for x in pl.CHAIN_STYLE if x in set(fs["chain_coarse"])]}
    for ch, (v, lo, hi) in README_SHARES.items():
        m = int((mins[ch] > r).sum())
        wl, wh = wilson_interval(m, len(mins[ch]))
        if (round(100 * m / len(mins[ch])), round(100 * wl), round(100 * wh)) != (v, lo, hi):
            raise ValueError(f"README uncontested share for {ch} not reproduced")

    shares = contest.uncontested_by_radius(mg, fs["chain_coarse"], SHARE_GRID)
    shares["cell"] = [f"{100 * v:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]" for v, lo, hi in zip(shares["share"], shares["ci_low"], shares["ci_high"])]
    wide = shares.pivot(index="r_ft", columns="group", values="cell").reindex(columns=list(mins)).reset_index()
    diff = contest.bootstrap_difference(mins["pick_kick"], mins["handoff"], SHARE_GRID, n_boot=N_BOOT, seed=SEED)
    excl = diff.loc[diff["ci_low"] > 0, "r_ft"].tolist()
    rep.h(3, "7b. Released uncontested by radius, catch shooters on half-court threes")
    rep.p(
        "The README section 3 population: the figure sample (half-court threes with a catch and no stoppage; kick-out chains third-player shooters only) restricted to catch shooters, "
        f"chains with at least {pl.MIN_SHOTS} shots: " + ", ".join(f"{ch} {len(v)}" for ch, v in mins.items()) + ". "
        "A shooter is released uncontested at radius r when no live frame from the catch to the release has the nearest defender within r ft; "
        "at 5 ft this reproduces the README's 66% [55, 76], 70% [52, 83], 56% [43, 67] and 38% [23, 55] (checked). Wilson 95% intervals."
    )
    rep.table(wide)
    out = diff.assign(**{c_: 100 * diff[c_] for c_ in ("difference", "ci_low", "ci_high")}).rename(
        columns={"difference": "pick_kick minus handoff (points)", "ci_low": "95% low", "ci_high": "95% high"}
    )
    rep.p(f"Pick and kick-out minus handoff in the share released uncontested, with a percentile interval from {N_BOOT} bootstrap resamples of shots within each chain (seed {SEED}).")
    rep.table(out, floatfmt=".1f")
    rep.p(
        f"The difference is positive at every radius from {SHARE_GRID[0]:g} to {SHARE_GRID[-1]:g} ft ({diff['difference'].min() * 100:.1f} to {diff['difference'].max() * 100:.1f} points); "
        f"its interval excludes zero at {', '.join(f'{v:g}' for v in excl)} ft"
        + (f" and includes it at {', '.join(f'{v:g}' for v in diff.loc[diff['ci_low'] <= 0, 'r_ft'])} ft." if len(excl) < len(diff) else ".")
    )

    rep.h(3, "7c. The minimum gap from the catch to the release")
    pk, ho = mins["pick_kick"], mins["handoff"]
    ks = ks_2samp(pk, ho, alternative="less")
    q = pd.DataFrame(
        {
            "chain": list(mins),
            "shots": [len(v) for v in mins.values()],
            "median (ft)": [np.median(v) for v in mins.values()],
            "25th percentile (ft)": [np.percentile(v, 25) for v in mins.values()],
            "75th percentile (ft)": [np.percentile(v, 75) for v in mins.values()],
        }
    )
    rep.p(
        "For each shooter, the minimum gap to the nearest defender over the live frames from the catch to the release (inclusive). A shooter is contested at radius r exactly "
        "when this minimum is at or below r, so its empirical distribution at r is the share contested at r for every radius at once. "
        f"Figure: `reports/figures/{FIG_PATH.name}` (curves in `{FIG_PATH.with_suffix('.csv').name}`)."
    )
    rep.table(q, floatfmt=".2f")
    rep.p(
        "One-sided two-sample Kolmogorov-Smirnov test, pick_kick against handoff (alternative: the pick_kick distribution function lies below the handoff one somewhere, "
        f"that is, larger minimum gaps): D = {ks.statistic:.3f}, p = {ks.pvalue:.2g}, n = {len(pk)} and {len(ho)}."
    )

    rows = []
    for ch, v in mins.items():
        v = np.sort(v)
        rows.append(pd.DataFrame({"chain_coarse": ch, "min_gap_ft": v, "share_contested": np.arange(1, len(v) + 1) / len(v)}))
    pd.concat(rows, ignore_index=True).to_csv(FIG_PATH.with_suffix(".csv"), index=False, float_format="%.4f")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=300)
    fig.patch.set_facecolor(pl.SURFACE)
    ax.set_facecolor(pl.SURFACE)
    xmax = float(np.ceil(max(v.max() for v in mins.values()))) + 0.5
    for ch, v in mins.items():
        v = np.sort(v)
        color, label = pl.CHAIN_STYLE[ch]
        ax.step(np.concatenate([[0.0], v, [xmax]]), np.concatenate([[0.0], np.arange(1, len(v) + 1) / len(v), [1.0]]), where="post", color=color, lw=2, label=f"{label}  (n = {len(v)})", zorder=3)
    ax.axvline(r, color=pl.INK_2, lw=1.2, ls=(0, (1, 2.5)), zorder=2)
    ax.text(r, 1.0, f" {r} ft, the primary radius", ha="left", va="top", fontsize=8, color=pl.INK_2)
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, 1.0)
    ax.yaxis.set_major_formatter(lambda v_, _: f"{v_:.0%}")
    ax.set_xlabel("Minimum gap to the nearest defender, catch to release (ft)", color=pl.INK_2)
    ax.set_ylabel("Shooters contested at radius r", color=pl.INK_2)
    ax.grid(axis="y", color=pl.GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(pl.GRID)
    ax.tick_params(colors=pl.INK_2, length=0, pad=4)
    pl.title_block(
        fig,
        "After kick-outs the closest defender stays farther away than after handoffs",
        "Catch shooters on half-court threes. Read up from any radius r for the share contested at r.",
    )
    pl.bottom_legend(fig, ax)
    fig.subplots_adjust(left=0.09, right=0.96, top=0.88, bottom=0.30)
    fig.savefig(FIG_PATH, dpi=300, facecolor=pl.SURFACE)
    plt.close(fig)


def main() -> None:
    ev = io.load_all_games()
    base = sh.build_shot_table(ev)
    u = base[base["usable_b"]].reset_index(drop=True)
    c, _ = chains.build_chains(u, ev)
    rosters = {g: (io.load_game_data(g)["homeTeam"]["teamId"], io.load_game_data(g)["awayTeam"]["teamId"]) for g in GAME_IDS}
    cache = tr.build_cache(c, ev["closeouts"], rosters)
    windows = tr.load_windows()
    geo = geometry.build_geometry(c, windows, ev["matchups"], ev["chances"])
    rec = geo.set_index("shot_id")["rec_def"]

    # choose r on the release gap first, then build features with it as the primary radius
    pre = contest.build_contest(c, windows, rec)
    calib = contest.calibrate_r(pre["gap_rel"], c.set_index("id").loc[pre["shot_id"], "contestLevel"].reset_index(drop=True))
    r = int(calib.loc[calib["chosen"], "r_ft"].item())
    k = pre if r == 5 else contest.build_contest(c, windows, rec, primary_r=float(r))
    if r not in contest.RADII:
        raise ValueError(f"chosen r = {r} ft is outside the radii {contest.RADII} computed for arrival")

    both = c.set_index("id")["hold_time"].reindex(k["shot_id"]).to_numpy()
    if not np.allclose(both, k["hold_time"].to_numpy(), equal_nan=True):
        raise ValueError("hold_time from chains and contest disagree")
    d = c.merge(k.drop(columns=[x for x in k.columns if x in c.columns]), left_on="id", right_on="shot_id")
    d["role_group"] = d["shooter_role"].map(ROLE_GROUP).fillna("other actor")
    catch = d[d["has_catch"].astype(bool)]
    clean = catch[~catch["stoppage_in_span"].astype(bool)]
    hc3 = clean[(~clean["chance_transition"]) & (clean["family"] == "three")]

    rep = Report()
    rep.h(1, "Design 03: contest dynamics after the catch")
    rep.p(
        f"Sample: {len(d)} usable_b shots, {len(catch)} with a catch. Definitions (arrival, arrival_last, margin, head start, closing) "
        "are in the `analytics_cup.contest` docstring. Timing tables use shots with a catch and no stoppage between catch and release; "
        f"cells under {MIN_CELL} shots marked with *. Generated by `scripts/design_03_contest.py`."
    )

    rep.p(KEY_NOTE)

    rep.h(2, "1. Tracking cache and dead frames")
    new = tr.shot_windows(c, ev["closeouts"])
    ln = new["win_end"] - new["win_start"] + 1
    rep.p(
        f"Windows now also start 2 s before the catch. Cache: {int(cache['rows'].sum()):,} rows, {cache['bytes'].sum() / 1e6:.1f} MB; "
        f"window length median {int(ln.median())}, 90th percentile {int(ln.quantile(0.9))}, max {int(ln.max())} frames."
    )
    rep.p(
        f"Shots with a dead frame between catch and release (`stoppage_in_span`): {int(catch['stoppage_in_span'].astype(bool).sum())}, "
        f"excluded from the timing tables. Dead frames anywhere in those spans: {int(catch['dead_frames_in_span'].sum())}. "
        "The planning count of 15 used a wider span that included frames before the catch."
    )

    rep.h(2, "2. Contest radius r")
    rep.p(
        "Rule `gap_any at release <= r` against SkillCorner `contestLevel` in {average, plus, blocked} versus {open, light}, all usable shots. "
        f"Chosen by balanced accuracy: **r = {r} ft**. Arrival columns exist for 3, 4 and 5 ft; the tables below use r = {r}."
    )
    rep.table(calib, floatfmt=".3f")

    rep.h(2, f"3. Timing by chain, half-court threes (r = {r} ft)")
    rep.p(
        "Arrival and margin in seconds; `arrival (uncens.)` is the median over shots where a defender arrived. `margin` is zero for censored shots, so its median is zero whenever more than half are censored; `margin (arrived)` is the median over shots where a defender arrived. "
        "Gaps in feet, closing speed in ft/s (positive = closing). `arrival frames detected` is the mean share of catch-to-arrival frames with both players detected."
    )
    for group in ("third", "handler", "other actor"):
        rep.h(3, f"3{'abc'[['third', 'handler', 'other', 'actor'].index(group.split()[0])]}. Shooter role: {group}")
        rep.table(timing_table(hc3[hc3["role_group"] == group], "chain_coarse", COARSE_ORDER, r))

    rep.h(2, "4. Timing by coverage group, half-court threes in pick_kick and drive_kick (all roles)")
    for ch in ("pick_kick", "drive_kick"):
        rep.h(3, ch)
        rep.table(timing_table(hc3[hc3["chain_coarse"] == ch], "coverage_group", COVERAGE_ORDER, r))

    rep.h(2, "5. Who arrives first: the recovery defender or someone else, half-court threes")
    rep.p(f"Among shots where a defender arrived within {r} ft (first crossing), the share where the first to arrive is the recovery defender (`rec_def` from design 02).")
    rows = []
    for ch in COARSE_ORDER:
        g = hc3[(hc3["chain_coarse"] == ch) & ~hc3[f"censored_r{r}"].astype(bool) & hc3[f"arrival_is_rec_r{r}"].notna()]
        if g.empty:
            continue
        t3 = g[g["role_group"] == "third"]
        rows.append(
            {
                "chain_coarse": ch,
                "arrived": nstr(len(g)),
                "arriver is rec_def": g[f"arrival_is_rec_r{r}"].astype(bool).mean(),
                "third-player shots": len(t3),
                "third: arriver is rec_def": t3[f"arrival_is_rec_r{r}"].astype(bool).mean() if len(t3) else np.nan,
                "closer in key at catch": g["closer_in_key_catch"].astype("float").mean(),
            }
        )
    rep.table(pd.DataFrame(rows), floatfmt=".3f")

    rep.h(2, "6. Validation against SkillCorner")
    rep.h(3, f"6a. contestLevel by margin status, all shots with a catch (r = {r} ft)")
    status = np.where(catch[f"censored_r{r}"].astype(bool), "censored (no arrival)", np.where(catch[f"margin_r{r}"] > 0, "arrived before release", "arrived at release"))
    ct = pd.crosstab(pd.Series(status, name="margin status", index=catch.index), catch["contestLevel"].fillna("null"), normalize="index")
    ct = ct.reindex(columns=[c for c in ["open", "light", "average", "plus", "blocked"] if c in ct.columns])
    ct.insert(0, "shots", pd.Series(status).value_counts().reindex(ct.index).to_numpy())
    rep.table(ct.reset_index(), floatfmt=".3f")
    rep.h(3, "6b. Make rate by margin, jumpers with a catch")
    j = clean[clean["shotType"] == "jumper"].copy()
    arrived = ~j[f"censored_r{r}"].astype(bool)
    j["margin_group"] = "censored (no arrival)"
    j.loc[arrived, "margin_group"] = pd.qcut(j.loc[arrived, f"margin_r{r}"].rank(method="first"), 3, labels=["arrived: shortest margin", "arrived: middle", "arrived: longest margin"]).astype(str)
    t = make_rate_table(j, "margin_group")
    t["wilson_95"] = [f"[{lo:.3f}, {hi:.3f}]" for lo, hi in zip(t["ci_low"], t["ci_high"])]
    edges = j[arrived].groupby("margin_group")[f"margin_r{r}"].agg(["min", "max"]).reset_index()
    t = t.drop(columns=["ci_low", "ci_high"]).merge(edges, on="margin_group", how="left")
    order = ["censored (no arrival)", "arrived: shortest margin", "arrived: middle", "arrived: longest margin"]
    t["margin_group"] = pd.Categorical(t["margin_group"], order, ordered=True)
    rep.table(t.sort_values("margin_group"), floatfmt=".3f")
    rep.p("Descriptive only. The audits found make rate on jumpers nearly flat in contest level and defender distance; small differences are expected here too.")

    radius_sensitivity(rep, c, windows, k, r)

    rep.write(OUT_PATH)
    print(f"wrote {OUT_PATH} (r = {r} ft)")


if __name__ == "__main__":
    main()
