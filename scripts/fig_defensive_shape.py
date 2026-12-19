"""Figure: the defense's shape over the last 3 s before a half-court three.

Two panels sharing the time axis: the median convex hull area of the five
defenders (top) and the median number of defenders inside the key (bottom),
one line per chain; sample, binning, colors and catch markers from
`analytics_cup.plotting`, as in the closing-defender figure. Both y axes start
at zero, so a shrinking hull and a fraction of a defender are not exaggerated.
The key panel shows the mean over shots, not the median: the count is a small
integer and its median sits at exactly 1 for most chains, which hides the
lines behind one another. The CSV carries both.

Writes reports/figures/defensive_shape.png (300 dpi) and the series behind it
as reports/figures/defensive_shape.csv.

Run: uv run python scripts/fig_defensive_shape.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from analytics_cup import plotting as pl
from analytics_cup import shape
from analytics_cup.paths import REPORTS_DIR

OUT_DIR = REPORTS_DIR / "figures"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _, c, windows = pl.load_figure_inputs()
    s = pl.figure_sample(c, windows)
    series = shape.shape_series(s, windows)
    hull = pl.binned(series, s, "def_hull", ("median_def_hull_sqft", "q25_sqft", "q75_sqft"))
    key = pl.binned(series, s, "def_in_key", ("median_def_in_key", "q25_in_key", "q75_in_key"), mean_name="mean_def_in_key")
    tab = hull.merge(key[["chain_coarse", "bin_start", "median_def_in_key", "q25_in_key", "q75_in_key", "mean_def_in_key"]], on=["chain_coarse", "bin_start"])
    tab.to_csv(OUT_DIR / "defensive_shape.csv", index=False, float_format="%.3f")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.2, 7.0), dpi=300, sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    fig.patch.set_facecolor(pl.SURFACE)
    at_catch = pl.draw_chains(top, tab, "median_def_hull_sqft", 0.0)
    pl.draw_chains(bottom, tab, "mean_def_in_key", 0.0)
    top.set_ylim(bottom=0)
    bottom.set_ylim(0, 3.2)
    pl.style_axis(top, "Defensive hull area (sq ft)", xlabel=None)
    pl.style_axis(bottom, "Defenders in the key (mean)")
    bottom.get_xticklabels()[-1].set_horizontalalignment("right")

    trough = tab.groupby("chain_coarse")["median_def_hull_sqft"].min()
    dk = trough["drive_kick"]
    floor_other = int(trough.drop("drive_kick").min() // 10 * 10)
    title = f"Drive and kick shrinks the defense to {dk:.0f} sq ft; others stay above {floor_other}"
    pl.title_block(
        fig,
        title,
        "Half-court threes, 0.2 s bins. Top: median hull. Bottom: mean defenders in the key. Dots: median catch.",
    )
    pl.bottom_legend(fig, bottom)
    fig.subplots_adjust(left=0.1, right=0.96, top=0.9, bottom=0.23, hspace=0.12)
    fig.savefig(OUT_DIR / "defensive_shape.png", dpi=300, facecolor=pl.SURFACE)
    plt.close(fig)
    print(f"wrote {OUT_DIR / 'defensive_shape.png'} and .csv; at catch: {pd.Series(at_catch).round(0).to_dict()}")


if __name__ == "__main__":
    main()
