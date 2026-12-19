"""Shared pieces for the chain figures: colors, sample rule, binning and drawing.

Every chain figure uses the same sample: half-court threes with a catch and no
stoppage between catch and release; kick-out chains (pick_kick, drive_kick,
pass_other) restricted to third-player shots; chains with at least
`MIN_SHOTS` shots. Series are binned in 0.2 s steps: each shot contributes its
mean within a bin and the line is the median over shots. Color follows the
chain, never its rank; slots 1 to 8 of the validated categorical palette on
a light surface.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analytics_cup import chains, contest, io, mix
from analytics_cup import shots as sh
from analytics_cup import tracking as tr
from analytics_cup.paths import GAME_IDS

MIN_SHOTS = 25
BIN = 0.2
T_MIN = -3.0
KICK_OUT = ("pick_kick", "drive_kick", "pass_other")  # a tuple: its order reaches report text
README_CURVE_CHAINS = ("pick_kick", "drive_kick")
CHAIN_STYLE = {
    "pick_kick": ("#2a78d6", "pick, kick-out"),
    "drive_kick": ("#eb6834", "drive and kick"),
    "offball": ("#1baf7a", "off-ball screen"),
    "handoff": ("#eda100", "handoff"),
    "pick": ("#e87ba4", "pick, handler or screener"),
    "iso_post": ("#008300", "iso or post"),
    "none_set": ("#4a3aa7", "no action, set play"),
    "drive_pop": ("#e34948", "drive, kick back to an actor"),
}
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def load_figure_inputs() -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    """Events, chain-labeled usable shots and the tracking windows (cache built if missing)."""
    ev = io.load_all_games()
    base = sh.build_shot_table(ev)
    u = base[base["usable_b"]].reset_index(drop=True)
    c, _ = chains.build_chains(u, ev)
    rosters = {g: (io.load_game_data(g)["homeTeam"]["teamId"], io.load_game_data(g)["awayTeam"]["teamId"]) for g in GAME_IDS}
    tr.build_cache(c, ev["closeouts"], rosters)
    return ev, c, tr.load_windows()


def figure_sample(c: pd.DataFrame, windows: pd.DataFrame, contest_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """The shots every chain figure draws (see the module docstring).

    `contest_df` (from `contest.build_contest`) is computed when not given.
    """
    k = (contest_df if contest_df is not None else contest.build_contest(c, windows)).set_index("shot_id")
    c = c.assign(stoppage_in_span=c["id"].map(k["stoppage_in_span"]))
    s = c[(~c["chance_transition"]) & (c["family"] == "three") & c["last_pass_catch_frame"].notna() & ~c["stoppage_in_span"].fillna(True).astype(bool)]
    s = s[~s["chain_coarse"].isin(KICK_OUT) | (s["shooter_role"] == "third")]
    counts = s["chain_coarse"].value_counts()
    return s[s["chain_coarse"].isin(counts[counts >= MIN_SHOTS].index) & s["chain_coarse"].isin(CHAIN_STYLE)]


def binned(series: pd.DataFrame, s: pd.DataFrame, value: str, names: tuple[str, str, str], mean_name: str | None = None) -> pd.DataFrame:
    """Per-shot mean of `value` per 0.2 s bin, then median and IQR over shots, per chain.

    `names` gives the output column names for the median, 25th and 75th percentile;
    `mean_name`, when given, adds the mean over shots (useful for small integer counts,
    whose median is a step function).
    """
    x = series[(series["t_rel"] >= T_MIN) & (series["t_rel"] <= 0) & series["shot_id"].isin(s["id"])].copy()
    x["bin_start"] = np.clip(np.floor((x["t_rel"] + 1e-9) / BIN) * BIN, T_MIN, -BIN).round(1)
    per_shot = x.groupby(["shot_id", "bin_start"])[value].mean().reset_index()
    per_shot["chain_coarse"] = per_shot["shot_id"].map(s.set_index("id")["chain_coarse"])
    g = per_shot.groupby(["chain_coarse", "bin_start"])[value]
    stats = {names[0]: g.median(), names[1]: g.quantile(0.25), names[2]: g.quantile(0.75)}
    if mean_name:
        stats[mean_name] = g.mean()
    out = pd.DataFrame({**stats, "n_shots": g.count()}).reset_index()
    out["bin_mid"] = (out["bin_start"] + BIN / 2).round(2)
    catch = s.groupby("chain_coarse")["hold_time"].median().rename("median_catch_s")
    out["median_catch_s"] = -out["chain_coarse"].map(catch)
    out["chain_shots"] = out["chain_coarse"].map(s["chain_coarse"].value_counts())
    return out


def chain_label(tab: pd.DataFrame, ch: str) -> str:
    d = tab[tab["chain_coarse"] == ch]
    n = int(d["chain_shots"].iloc[0])
    catch = float(d["median_catch_s"].iloc[0])
    catch_txt = f"median catch {catch:.1f} s" if catch >= T_MIN else f"median catch {catch:.1f} s, left of the axis"
    return f"{CHAIN_STYLE[ch][1]}  (n = {n}, {catch_txt})"


def values_at_catch(tab: pd.DataFrame, col: str) -> dict[str, float]:
    """Each chain's binned series interpolated at its median catch time (chains whose catch is on the axis)."""
    out = {}
    for ch, d in tab.groupby("chain_coarse"):
        d = d.sort_values("bin_mid")
        catch = float(d["median_catch_s"].iloc[0])
        if catch >= T_MIN:
            out[ch] = float(np.interp(catch, d["bin_mid"], d[col]))
    return out


def kickout_catch_three_share(d: pd.DataFrame, x: pd.DataFrame, res) -> tuple[float, tuple[float, float, float]]:
    """Numbers for README section 3: the median catch gap (ft) over the catch shooters of
    `README_CURVE_CHAINS`, every shot family, and the pick_kick predicted three share at that gap
    with its 95% interval.

    `d` is `mix.catch_shooter_sample`, `x` its `mix.catch_gap_design` and `res` the three-share
    logit fitted on them; other covariates sit at the pick_kick means.
    """
    gap = float(d.loc[d["chain"].isin(README_CURVE_CHAINS), "gap_catch"].median())
    xm = x[d["chain"] == "pick_kick"].mean()
    xm["gap_catch"] = gap
    return gap, mix.predict_with_interval(res, xm)


def draw_chains(ax: plt.Axes, tab: pd.DataFrame, col: str, y0: float) -> dict[str, float]:
    """One 2 px line per chain, plus a dotted drop line from `y0` to the curve at the chain's
    median catch, ending in a ringed dot. Returns each chain's value at its catch."""
    at_catch: dict[str, float] = {}
    for ch in [c for c in CHAIN_STYLE if c in set(tab["chain_coarse"])]:
        d = tab[tab["chain_coarse"] == ch].sort_values("bin_mid")
        color = CHAIN_STYLE[ch][0]
        catch = float(d["median_catch_s"].iloc[0])
        ax.plot(d["bin_mid"], d[col], color=color, lw=2, solid_capstyle="round", label=chain_label(tab, ch), zorder=3)
        if catch >= T_MIN:
            y_c = values_at_catch(d, col)[ch]
            at_catch[ch] = y_c
            ax.plot([catch, catch], [y0, y_c], color=color, lw=1.2, ls=(0, (1, 2.5)), zorder=2)
            ax.scatter([catch], [y_c], s=36, color=color, edgecolor=SURFACE, linewidth=2, zorder=4)
    return at_catch


def style_axis(ax: plt.Axes, ylabel: str, xlabel: str | None = "Seconds before release") -> None:
    """Recessive chrome: hairline y grid, no box, muted ticks, 'release' at zero."""
    ax.set_facecolor(SURFACE)
    ax.set_xlim(T_MIN, 0)
    ax.set_xticks(np.arange(T_MIN, 0.01, 0.5))
    ax.xaxis.set_major_formatter(lambda v, _: "release" if abs(v) < 1e-9 else f"{v:.1f}")
    ax.set_ylabel(ylabel, color=INK_2)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK_2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_2, length=0, pad=4)


def title_block(fig: plt.Figure, title: str, subtitle: str) -> None:
    fig.text(0.02, 0.975, title, ha="left", va="top", fontsize=11, color=INK, fontweight="bold")
    fig.text(0.02, 0.975 - 0.05 * 5.0 / fig.get_figheight(), subtitle, ha="left", va="top", fontsize=8.5, color=INK_2)


def bottom_legend(fig: plt.Figure, ax: plt.Axes) -> None:
    handles, labels = ax.get_legend_handles_labels()
    leg = fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.02, 0.01), ncol=1, frameon=False, fontsize=7.8, handlelength=1.8, labelcolor=INK)
    for line in leg.get_lines():
        line.set_linewidth(2)
