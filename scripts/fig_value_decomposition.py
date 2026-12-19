"""Figure: created-shot value per chain against the pooled half court, and its three parts.

The title's ranges are over created shots (every chain except the offensive-rebound
putbacks, which stay in the figure as a labeled row). For each chain, a dot for
V(chain) minus V(pooled half court) in points per
shot with its 95% bootstrap interval, and three thin bars beneath it for the
parts that add up to it exactly: mix (which shots the chain creates), openness
(how open they are, applied to the league mix of shooters, distances and shot
clocks) and other (the chain's own shooters, distances and clocks).

Reads reports/design_06_value.csv, written by scripts/design_06_value.py (run
that first), and writes reports/figures/value_decomposition.png (300 dpi) with
the plotted values as reports/figures/value_decomposition.csv.

Run: uv run python scripts/fig_value_decomposition.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analytics_cup import plotting as pl
from analytics_cup.paths import REPORTS_DIR

SOURCE = REPORTS_DIR / "design_06_value.csv"
OUT_DIR = REPORTS_DIR / "figures"
THIN = {"pass_other"}
NOT_CREATED = {"none_orb"}  # offensive-rebound putbacks: no action created the shot
PART_STYLE = {"mix": ("#2a78d6", "mix"), "openness": ("#eb6834", "openness"), "other": ("#1baf7a", "other (shooters, distance, clock)")}
LABEL = {
    "pick": "pick, handler or screener",
    "drive": "drive",
    "drive_kick": "drive and kick",
    "drive_pop": "drive, kick back to an actor",
    "pick_kick": "pick, kick-out",
    "handoff": "handoff",
    "offball": "off-ball screen",
    "iso_post": "iso or post",
    "pass_other": "other pass",
    "none_orb": "offensive-rebound putback",
    "none_set": "no action, set play",
}


def main() -> None:
    if not SOURCE.exists():
        raise SystemExit(f"{SOURCE} not found: run scripts/design_06_value.py first")
    src = pd.read_csv(SOURCE)
    t = src[src["reference"] == "pooled"].pivot(index="chain", columns="part", values=["value", "ci_low", "ci_high"])
    tab = pd.DataFrame(
        {
            "chain": t.index,
            "total": t[("value", "total")].to_numpy(),
            "total_ci_low": t[("ci_low", "total")].to_numpy(),
            "total_ci_high": t[("ci_high", "total")].to_numpy(),
            "mix": t[("value", "mix")].to_numpy(),
            "openness": t[("value", "openness")].to_numpy(),
            "other": t[("value", "other")].to_numpy(),
        }
    ).sort_values("total").reset_index(drop=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tab.to_csv(OUT_DIR / "value_decomposition.csv", index=False, float_format="%.5f")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, ax = plt.subplots(figsize=(7.2, 6.4), dpi=300)
    fig.patch.set_facecolor(pl.SURFACE)
    ax.set_facecolor(pl.SURFACE)
    bar_h, gap = 0.16, 0.19
    for i, row in tab.iterrows():
        y = i * 1.0
        ax.plot([row["total_ci_low"], row["total_ci_high"]], [y + gap, y + gap], color=pl.INK, lw=1.2, solid_capstyle="round", zorder=3)
        ax.scatter([row["total"]], [y + gap], s=40, color=pl.INK, edgecolor=pl.SURFACE, linewidth=2, zorder=4, label="total, with 95% interval" if i == 0 else None)
        for k, part in enumerate(("mix", "openness", "other")):
            color, label = PART_STYLE[part]
            ax.barh(y - k * bar_h, row[part], height=bar_h * 0.8, color=color, lw=0, zorder=2, label=label if i == 0 else None)
    ax.axvline(0, color=pl.INK_2, lw=0.8, zorder=1)
    ax.set_yticks(np.arange(len(tab)))
    ax.set_yticklabels([LABEL[c] + ("  (thin)" if c in THIN else "") for c in tab["chain"]], color=pl.INK)
    ax.set_xlabel("Points per shot relative to the half-court average", color=pl.INK_2)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.2f}" if abs(v) > 1e-9 else "0")
    ax.grid(axis="x", color=pl.GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(pl.GRID)
    ax.tick_params(colors=pl.INK_2, length=0, pad=4)
    ax.set_ylim(-0.6, len(tab) - 0.4)

    created = tab[~tab["chain"].isin(NOT_CREATED)].set_index("chain")
    mx_ch, op_ch = created["mix"].abs().idxmax(), created["openness"].abs().idxmax()
    pl.title_block(
        fig,
        f"Largest parts: mix {created.loc[mx_ch, 'mix']:+.2f} ({LABEL[mx_ch]}), openness {created.loc[op_ch, 'openness']:+.2f} ({LABEL[op_ch]})",
        "Points per created shot against the half-court average; bars sum to the dot. The title excludes putbacks.",
    )
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.02, 0.01), ncol=2, frameon=False, fontsize=7.8, labelcolor=pl.INK)
    fig.subplots_adjust(left=0.3, right=0.96, top=0.89, bottom=0.14)
    fig.savefig(OUT_DIR / "value_decomposition.png", dpi=300, facecolor=pl.SURFACE)
    plt.close(fig)
    print(f"wrote {OUT_DIR / 'value_decomposition.png'} and .csv")


if __name__ == "__main__":
    main()
