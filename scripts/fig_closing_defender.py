"""Figure: how close the nearest defender is over the last 3 s before a half-court three.

Median distance from the shooter to the closest defender (`gap_any`) against
seconds before release, one line per chain; sample, binning and colors from
`analytics_cup.plotting`. Dotted drop lines and dots mark each chain's median
catch time.

Writes reports/figures/closing_defender.png (300 dpi) and the series behind it
as reports/figures/closing_defender.csv.

Run: uv run python scripts/fig_closing_defender.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analytics_cup import contest
from analytics_cup import plotting as pl
from analytics_cup.paths import REPORTS_DIR

OUT_DIR = REPORTS_DIR / "figures"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _, c, windows = pl.load_figure_inputs()
    s = pl.figure_sample(c, windows)
    series = contest.gap_series(s, windows)
    tab = pl.binned(series, s, "gap_any", ("median_gap_ft", "q25_ft", "q75_ft"))
    tab.to_csv(OUT_DIR / "closing_defender.csv", index=False, float_format="%.3f")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=300)
    fig.patch.set_facecolor(pl.SURFACE)
    y0 = 4.0
    at_catch = pl.draw_chains(ax, tab, "median_gap_ft", y0)
    ax.set_ylim(bottom=y0)
    pl.style_axis(ax, "Closest defender to shooter (ft)")
    kick = [v for ch, v in at_catch.items() if ch in pl.KICK_OUT]
    pl.title_block(
        fig,
        f"Kick-out threes: the nearest defender is about {np.mean(kick):.0f} ft away at the catch",
        "Half-court threes, median over shots in 0.2 s bins. Dotted line and dot: each chain's median catch time.",
    )
    pl.bottom_legend(fig, ax)
    ax.get_xticklabels()[-1].set_horizontalalignment("right")
    fig.subplots_adjust(left=0.09, right=0.96, top=0.88, bottom=0.30)
    fig.savefig(OUT_DIR / "closing_defender.png", dpi=300, facecolor=pl.SURFACE)
    plt.close(fig)
    print(f"wrote {OUT_DIR / 'closing_defender.png'} and .csv; chains: {s['chain_coarse'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
