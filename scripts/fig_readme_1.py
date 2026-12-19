"""README figure 1: the closing defender over time, and the three share by catch gap.

Left: the median distance from the shooter to the nearest defender over the
last 3 s before half-court threes, per chain (the series behind
closing_defender.png, read from reports/figures/closing_defender.csv; run
scripts/fig_closing_defender.py first).

Right: the predicted share of catches that become threes against the gap at
the catch, 4 to 18 ft, for pick_kick and drive_kick, from the natural-spline
shot-choice model (design 06 section H; primary since 5 October 2026: logistic
on a four-knot spline of the catch gap, chain, coverage and shot clock bin for
the design 05 catch shooters), other covariates at the chain's means,
with 95% delta-method bands; dots are the observed three share per catch-gap
tercile of the kick-out chains (third-player shots), placed at the tercile
median gap. The title states the relationship without numbers; the cited
numbers are in design 06 section G.

Writes reports/figures/readme_1.png (300 dpi) and readme_1.csv.

Run: uv run python scripts/fig_readme_1.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analytics_cup import contest, mix
from analytics_cup import plotting as pl
from analytics_cup.paths import REPORTS_DIR

OUT_DIR = REPORTS_DIR / "figures"
CLOSING = OUT_DIR / "closing_defender.csv"
GAPS = np.round(np.arange(4.0, 18.001, 0.25), 2)
CURVE_CHAINS = pl.README_CURVE_CHAINS


def right_panel_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Model curves with bands, and observed tercile points."""
    _, c, windows = pl.load_figure_inputs()
    k = contest.build_contest(c, windows)
    c = c.merge(k[["shot_id", "gap_catch", "stoppage_in_span"]].rename(columns={"shot_id": "id"}), on="id", how="left")
    d = mix.catch_shooter_sample(c)
    knots = mix.catch_gap_knots(d)
    x = mix.catch_gap_spline_design(d, knots)
    res = mix.fit_logit((d["family"] == "three").astype(float).to_numpy(), x)
    rows = []
    for ch in CURVE_CHAINS:
        xm = x[d["chain"] == ch].mean()
        for g in GAPS:
            p, lo, hi = mix.predict_with_interval(res, mix.spline_row_at(xm, g, knots))
            rows.append({"kind": "model", "chain_coarse": ch, "gap_catch": g, "three_share": p, "ci_low": lo, "ci_high": hi, "n": int((d["chain"] == ch).sum())})
    curves = pd.DataFrame(rows)
    kick = d[d["chain_coarse"].isin(pl.KICK_OUT) & (d["shooter_role"] == "third")].copy()
    kick["tercile"] = pd.qcut(kick["gap_catch"].rank(method="first"), 3, labels=["T1", "T2", "T3"])
    obs = kick.groupby("tercile", observed=True).agg(gap_catch=("gap_catch", "median"), three_share=("family", lambda f: float((f == "three").mean())), n=("id", "size")).reset_index()
    obs.insert(0, "kind", "observed tercile")
    obs["chain_coarse"] = "kick-out chains"
    return curves, obs


def main() -> None:
    if not CLOSING.exists():
        raise SystemExit(f"{CLOSING} not found: run scripts/fig_closing_defender.py first")
    left = pd.read_csv(CLOSING)
    curves, obs = right_panel_data()
    pd.concat([curves, obs.rename(columns={"tercile": "label"})], ignore_index=True).to_csv(OUT_DIR / "readme_1.csv", index=False, float_format="%.4f")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10.0, 5.2), dpi=300, gridspec_kw={"width_ratios": [1.25, 1]})
    fig.patch.set_facecolor(pl.SURFACE)

    y0 = 4.0
    pl.draw_chains(ax_l, left, "median_gap_ft", y0)
    ax_l.set_ylim(bottom=y0)
    pl.style_axis(ax_l, "Nearest defender to the shooter (ft)")
    ax_l.get_xticklabels()[-1].set_horizontalalignment("right")
    ax_l.set_title("Distance to the nearest defender before a half-court three", loc="left", fontsize=9, color=pl.INK)
    handles, labels = ax_l.get_legend_handles_labels()
    short = [lab.split("  (")[0] + "  (n = " + lab.split("n = ")[1].split(",")[0] + ")" for lab in labels]
    fig.legend(handles, short, loc="lower left", bbox_to_anchor=(0.06, 0.0), ncol=3, frameon=False, fontsize=7.4, labelcolor=pl.INK, handlelength=1.6)

    ax_r.set_facecolor(pl.SURFACE)
    for ch in CURVE_CHAINS:
        g = curves[curves["chain_coarse"] == ch]
        color, label = pl.CHAIN_STYLE[ch]
        ax_r.fill_between(g["gap_catch"], g["ci_low"], g["ci_high"], color=color, alpha=0.10, lw=0)
        style = (0, (4, 2.5)) if ch == "drive_kick" else "-"  # the two curves coincide; dashes keep both visible
        ax_r.plot(g["gap_catch"], g["three_share"], color=color, lw=2, ls=style, label=f"{label}, model (n = {int(g['n'].iloc[0])})")
    ax_r.scatter(obs["gap_catch"], obs["three_share"], s=40, color=pl.INK, edgecolor=pl.SURFACE, linewidth=2, zorder=4, label=f"kick-out chains, observed by gap tercile (n = {int(obs['n'].sum())})")
    ax_r.set_xlim(GAPS.min(), GAPS.max())
    ax_r.set_ylim(0, 1)
    ax_r.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax_r.set_xlabel("Gap to the nearest defender at the catch (ft)", color=pl.INK_2)
    ax_r.set_ylabel("Catches that become threes", color=pl.INK_2)
    ax_r.grid(axis="y", color=pl.GRID, lw=0.8)
    ax_r.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax_r.spines[side].set_visible(False)
    ax_r.spines["bottom"].set_color(pl.GRID)
    ax_r.tick_params(colors=pl.INK_2, length=0, pad=4)
    ax_r.set_title("Catches that become threes, by gap at the catch\n(the two chains' model curves coincide)", loc="left", fontsize=9, color=pl.INK)
    ax_r.legend(loc="lower right", frameon=False, fontsize=7.2, labelcolor=pl.INK, handlelength=1.6)

    pl.title_block(
        fig,
        "Kick-outs are caught with space, and wider catches become threes",
        "Left: median over half-court threes in 0.2 s bins; dots mark each chain's median catch. Right: catch shooters of every shot family, spline logistic model, 95% bands.",
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.80, bottom=0.21, wspace=0.22)
    fig.savefig(OUT_DIR / "readme_1.png", dpi=300, facecolor=pl.SURFACE)
    plt.close(fig)
    print(f"wrote {OUT_DIR / 'readme_1.png'} and .csv")


if __name__ == "__main__":
    main()
