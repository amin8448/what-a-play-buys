"""Figure: how many shooters are still uncontested after the catch, by chain.

One minus the cumulative incidence of a contest (a defender within 5 ft)
against seconds after the catch, labeled "shooters not yet contested", for catch shooters on half-court threes: the chain-figure
sample from `analytics_cup.plotting`, restricted to catch-shooter roles, one
curve per chain with at least 25 shots. The release is the competing event,
so a curve flattens once shooters have released; its plateau is the share
released uncontested. The CSV keeps the cumulative incidence itself, as in the
report. A dotted drop line and dot mark each chain's median
hold time (catch to release). Pointwise 95% bootstrap intervals are in the CSV
and in reports/design_05_components.md; they are not drawn because four
overlapping bands hide the curves.

Writes reports/figures/contest_incidence.png (300 dpi) and the curves as
reports/figures/contest_incidence.csv.

Run: uv run python scripts/fig_contest_incidence.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analytics_cup import contest
from analytics_cup import openness as op
from analytics_cup import plotting as pl
from analytics_cup.paths import REPORTS_DIR

OUT_DIR = REPORTS_DIR / "figures"
SEED = 20261001
T_MAX = 2.0
GRID = np.round(np.arange(0.0, T_MAX + 1e-9, 0.02), 2)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _, c, windows = pl.load_figure_inputs()
    k = contest.build_contest(c, windows)
    s = pl.figure_sample(c, windows, contest_df=k)
    s = s[s["shooter_role"].isin(op.POPULATIONS["catch shooters"])]
    counts = s["chain_coarse"].value_counts()
    s = s[s["chain_coarse"].isin(counts[counts >= pl.MIN_SHOTS].index)]
    d = s.merge(k.drop(columns=[x for x in k.columns if x in s.columns]), left_on="id", right_on="shot_id")
    ev = op.event_table(d, 5)
    d = d.assign(time=ev["time"].to_numpy(), event=ev["event"].to_numpy())

    parts = []
    for ch, g in d.groupby("chain_coarse"):
        cv = op.cif_with_bootstrap(g["time"], g["event"], GRID, n_boot=1000, seed=SEED)
        cv.insert(0, "chain_coarse", ch)
        cv["chain_shots"] = len(g)
        cv["median_hold_s"] = g["hold_time"].median()
        parts.append(cv)
    tab = pd.concat(parts, ignore_index=True)
    tab.to_csv(OUT_DIR / "contest_incidence.csv", index=False, float_format="%.4f")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=300)
    fig.patch.set_facecolor(pl.SURFACE)
    ax.set_facecolor(pl.SURFACE)
    at_hold = {}
    for ch in [x for x in pl.CHAIN_STYLE if x in set(tab["chain_coarse"])]:
        g = tab[tab["chain_coarse"] == ch]
        color, label = pl.CHAIN_STYLE[ch]
        hold = float(g["median_hold_s"].iloc[0])
        n = int(g["chain_shots"].iloc[0])
        ax.step(g["time"], 1 - g["cif"], where="post", color=color, lw=2, label=f"{label}  (n = {n}, median release {hold:.1f} s after catch)", zorder=3)
        y = 1 - float(op.cif_at(g[["time", "cif"]], [hold])[0])
        at_hold[ch] = y
        ax.plot([hold, hold], [0, y], color=color, lw=1.2, ls=(0, (1, 2.5)), zorder=2)
        ax.scatter([hold], [y], s=36, color=color, edgecolor=pl.SURFACE, linewidth=2, zorder=4)
    ax.set_xlim(0, T_MAX)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xticks(np.arange(0, T_MAX + 1e-9, 0.25))
    ax.xaxis.set_major_formatter(lambda v, _: "catch" if abs(v) < 1e-9 else f"{v:.2f}".rstrip("0").rstrip("."))
    ax.set_xlabel("Seconds after the catch", color=pl.INK_2)
    ax.set_ylabel("Shooters not yet contested", color=pl.INK_2)
    ax.grid(axis="y", color=pl.GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(pl.GRID)
    ax.tick_params(colors=pl.INK_2, length=0, pad=4)
    ax.get_xticklabels()[0].set_horizontalalignment("left")

    final = d.groupby("chain_coarse")["event"].apply(lambda e: float((e == op.RELEASE).mean()))
    pl.title_block(
        fig,
        f"Pick-and-kick: {final['pick_kick']:.0%} released uncontested; handoff: {final['handoff']:.0%}",
        "Catch shooters on half-court threes; contested means a defender within 5 ft.\nCurves level off at the share released uncontested. Dots: median release.",
    )
    pl.bottom_legend(fig, ax)
    fig.subplots_adjust(left=0.1, right=0.96, top=0.84, bottom=0.27)
    fig.savefig(OUT_DIR / "contest_incidence.png", dpi=300, facecolor=pl.SURFACE)
    plt.close(fig)
    print(f"wrote {OUT_DIR / 'contest_incidence.png'} and .csv; at median release: {pd.Series(at_hold).round(3).to_dict()}; n: {counts.to_dict()}")


if __name__ == "__main__":
    main()
