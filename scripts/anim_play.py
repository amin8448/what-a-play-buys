"""Animations of the most typical pick-and-kick and handoff plays (for the video).

Animation A: one pick_kick play. Animation B: that play and the selected
handoff side by side on one clock aligned at the catch. Selection rule and
drawing conventions are in the `analytics_cup.animate` docstring.

Populations: half-court threes with a catch and no stoppage (the chain-figure
sample of `analytics_cup.plotting`); pick_kick shooters are third players,
handoff shooters are the receivers. Modal outcome at r = 5 ft: pick_kick is
most often released uncontested, handoff most often contested before release.

Writes GIFs (about 12 fps, 800 px wide), MP4s when ffmpeg is on the system,
and PNGs of the final frames to reports/figures/animations/.

Two caption modes: `--mode report` (default) keeps the full caption with the
selection details; `--mode video` shows the title, one key line and "Typical
play chosen by a fixed rule." and writes files with a `_video` suffix.

Run: uv run python scripts/anim_play.py [--mode report|video] [--no-mp4]
"""

from __future__ import annotations

import shutil
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter

from analytics_cup import animate as an
from analytics_cup import contest, io
from analytics_cup import plotting as pl
from analytics_cup import tracking as tr
from analytics_cup.paths import REPORTS_DIR

OUT = REPORTS_DIR / "figures" / "animations"
FPS_OUT = 12
STEP = 2  # every second source frame: 12.5 source fps shown at 12 fps, close to real time
HOLD = 18  # frames the last image is held (1.5 s)
DPI = 100
MAX_BYTES = 10_000_000
CHAINS = {"pick_kick": ("third", "released uncontested"), "handoff": ("receiver", "contested before release")}
TYPICAL = "the most typical play among the chain's most common outcome"
ROLE_TEXT = {"third": "third-player shooter", "receiver": "handoff receiver shooting"}


def select() -> tuple[pd.DataFrame, dict[str, tuple[pd.Series, dict]]]:
    _, c, windows = pl.load_figure_inputs()
    k = contest.build_contest(c, windows)
    s = pl.figure_sample(c, windows, contest_df=k)
    s = s.merge(k[["shot_id", "gap_catch", "censored_r5"]].rename(columns={"shot_id": "id"}), on="id", how="left")
    chosen = {}
    for ch, (role, expected) in CHAINS.items():
        pop = s[(s["chain_coarse"] == ch) & (s["shooter_role"] == role) & s["gap_catch"].notna()].copy()
        pop["outcome_r5"] = np.where(pop["censored_r5"].astype(bool), "released uncontested", "contested before release")
        modal = pop["outcome_r5"].value_counts().idxmax()
        if modal != expected:
            raise SystemExit(f"{ch}: the modal outcome is {modal}, not {expected}; revisit the selection rule")
        tracked = pop.apply(lambda r: an.fully_tracked(windows, r), axis=1, result_type="expand")
        pop["all_detected"], pop["no_empty_frame"] = tracked[0], tracked[1]
        eligible = (pop["outcome_r5"] == modal) & pop["all_detected"] & pop["no_empty_frame"]
        best, info = an.select_representative(pop, eligible)
        info.update({"chain": ch, "role": role, "modal": modal, "modal_share": float((pop["outcome_r5"] == modal).mean())})
        chosen[ch] = (best, info)
    return windows, chosen


def describe(best: pd.Series, info: dict) -> str:
    m = info["medians"]
    return (
        f"{info['chain']} ({ROLE_TEXT[info['role']]}), {TYPICAL} ({info['modal']}, {100 * info['modal_share']:.0f}% of {info['population']}); "
        f"{best['id']}: gap at catch {best['gap_catch']:.1f} ft, hold {best['hold_time']:.2f} s; chain medians {m['gap_catch']:.1f} ft and {m['hold_time']:.2f} s"
    )


LEGEND_TEXT = (
    "Blue: offense. Orange: defense, shaded hull. Hollow marker: extrapolated position. Ring: 5 ft around the shooter after the catch. "
    "Ball marker grows with its height."
)
BLIND = "Selection is blind to the outcome: the play is chosen on catch gap and hold time, and the result is read only for this display."


def raw_play(best: pd.Series) -> tuple[an.Play, dict]:
    """The selected play streamed from the raw tracking file, with the tail through the ball's arrival at the rim."""
    gd = io.load_game_data(int(best["gameId"]))
    return an.raw_play_frames(best, gd["homeTeam"]["teamId"], gd["awayTeam"]["teamId"])


def wrap(text: str, width: int = 118) -> str:
    return textwrap.fill(text, width=width)


FIXED_RULE = "Typical play chosen by a fixed rule."


def gap_at_release(play: an.Play) -> float:
    return float(play.gap[int(np.searchsorted(play.frames, play.release))])


def open_text(play: an.Play) -> str:
    return "open at release" if gap_at_release(play) > an.RING_FT else "contested at release"


def place_caption(fig: plt.Figure, title: str, lines: list[str], fontsize: float) -> float:
    """Title and caption lines at the top; returns the figure fraction where the plots may start."""
    h = fig.get_figheight()
    fig.text(0.02, 1 - 0.18 / h, title, fontsize=10.5, fontweight="bold", color=pl.INK, va="top")
    body = "\n".join(lines)
    fig.text(0.02, 1 - 0.46 / h, body, fontsize=fontsize, color=pl.INK_2, va="top", linespacing=1.35)
    n = body.count("\n") + 1
    line_in = fontsize / 72 * 1.35  # one caption line at this font size and line spacing
    return 1 - (0.46 + n * line_in + 0.5) / h  # 0.5 in leaves room for the court title and clock above the axes


def frame_indices(n: int) -> list[int]:
    idx = list(range(0, n, STEP))
    if idx[-1] != n - 1:
        idx.append(n - 1)
    return idx + [n - 1] * HOLD


def gap_axis(ax: plt.Axes, t_min: float, t_max: float, y_max: float) -> None:
    ax.set_facecolor(pl.SURFACE)
    ax.set_xlim(t_min, t_max)
    ax.set_ylim(0, y_max)
    ax.axhline(an.RING_FT, color=an.CONTESTED, lw=0.9, ls=(0, (2, 2)))
    ax.text(t_max, an.RING_FT + 0.3, "5 ft", ha="right", va="bottom", fontsize=8, color=an.CONTESTED)
    ax.set_xlabel("Seconds from the catch", color=pl.INK_2, fontsize=8.5)
    ax.set_ylabel("Nearest defender (ft)", color=pl.INK_2, fontsize=8.5)
    ax.grid(axis="y", color=pl.GRID, lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(pl.GRID)
    ax.spines["bottom"].set_color(pl.GRID)
    ax.tick_params(colors=pl.INK_2, length=0, labelsize=8)


def mark(ax: plt.Axes, x: float, text: str, y: float) -> None:
    ax.axvline(x, color=pl.INK_2, lw=0.8)
    ax.text(x, y, f" {text}", ha="left", va="top", fontsize=8, color=pl.INK_2)


def save(anim: FuncAnimation, fig: plt.Figure, stem: str, last: int, update, use_mp4: bool) -> dict[str, int]:
    sizes = {}
    gif = OUT / f"{stem}.gif"
    anim.save(gif, writer=PillowWriter(fps=FPS_OUT), dpi=DPI, savefig_kwargs={"facecolor": pl.SURFACE})
    sizes["gif"] = gif.stat().st_size
    if sizes["gif"] > MAX_BYTES:
        raise SystemExit(f"{gif} is {sizes['gif']} bytes, over {MAX_BYTES}")
    if use_mp4:
        mp4 = OUT / f"{stem}.mp4"
        anim.save(mp4, writer=FFMpegWriter(fps=FPS_OUT, codec="libx264", extra_args=["-pix_fmt", "yuv420p"]), dpi=DPI, savefig_kwargs={"facecolor": pl.SURFACE})
        sizes["mp4"] = mp4.stat().st_size
    update(last)
    png = OUT / f"{stem}_final.png"
    fig.savefig(png, dpi=DPI * 2, facecolor=pl.SURFACE)
    sizes["png"] = png.stat().st_size
    return sizes


def animation_a(play: an.Play, best: pd.Series, info: dict, use_mp4: bool, mode: str) -> dict[str, int]:
    t = play.t_catch()
    fig = plt.figure(figsize=(8.0, 8.8), dpi=DPI)
    fig.patch.set_facecolor(pl.SURFACE)
    title = "A typical pick-and-kick three: open at the catch, released before anyone arrives"
    if mode == "report":
        lines = [wrap(describe(best, info)), wrap(LEGEND_TEXT), wrap(BLIND)]
        top = place_caption(fig, title, lines, 7.6)
    else:
        key = f"Caught {best['gap_catch']:.0f} ft from the nearest defender, released {best['hold_time']:.1f} s later, {open_text(play)}: {play.outcome}."
        top = place_caption(fig, title, [key, FIXED_RULE], 9.0)
    gs = fig.add_gridspec(2, 1, height_ratios=[3.4, 1], hspace=0.2, left=0.08, right=0.97, top=top, bottom=0.06)
    ax_c, ax_g = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    layer = an.CourtLayer(ax_c, play, pl.CHAIN_STYLE["pick_kick"][1])
    y_top = np.nanmax(play.gap) + 2
    gap_axis(ax_g, t.min(), t.max(), y_top)
    mark(ax_g, 0.0, "catch", y_top - 0.5)
    mark(ax_g, (play.release - play.catch) / tr.FPS, "release", y_top - 0.5)
    if play.arrival is not None:
        mark(ax_g, (play.arrival - play.catch) / tr.FPS, "ball at rim", y_top - 0.5)
    (line,) = ax_g.plot([], [], color=pl.INK, lw=2)

    def update(i: int):
        layer.update(i)
        line.set_data(t[: i + 1], play.gap[: i + 1])
        return ()

    anim = FuncAnimation(fig, update, frames=frame_indices(len(t)), interval=1000 / FPS_OUT, blit=False)
    sizes = save(anim, fig, "pick_kick" + ("" if mode == "report" else "_video"), len(t) - 1, update, use_mp4)
    plt.close(fig)
    return sizes


def animation_b(plays: dict[str, an.Play], chosen: dict, use_mp4: bool, mode: str) -> dict[str, int]:
    t0 = min(p.t_catch().min() for p in plays.values())
    t1 = max(p.t_catch().max() for p in plays.values())
    grid = np.arange(t0, t1 + 1e-9, STEP / tr.FPS)
    fig = plt.figure(figsize=(8.0, 7.0), dpi=DPI)
    fig.patch.set_facecolor(pl.SURFACE)
    title = "One clock, two typical plays: the pick-and-kick shot goes open, the handoff shot is contested"
    if mode == "report":
        lines = [
            wrap(describe(*chosen["pick_kick"]), 132),
            wrap(describe(*chosen["handoff"]), 132),
            wrap("Clocks aligned at the catch; a play holds its first or last frame outside its own window. " + LEGEND_TEXT + " " + BLIND, 132),
        ]
        top = place_caption(fig, title, lines, 6.8)
    else:
        pk, ho = plays["pick_kick"], plays["handoff"]
        key = (
            f"Pick-and-kick: caught {chosen['pick_kick'][0]['gap_catch']:.0f} ft away, {open_text(pk)}. "
            f"Handoff: caught {chosen['handoff'][0]['gap_catch']:.0f} ft away, {open_text(ho)}."
        )
        top = place_caption(fig, title, [key, FIXED_RULE], 8.6)
    gs = fig.add_gridspec(2, 2, height_ratios=[2.2, 1], hspace=0.28, wspace=0.06, left=0.08, right=0.97, top=top, bottom=0.08)
    layers = {ch: an.CourtLayer(fig.add_subplot(gs[0, j]), plays[ch], pl.CHAIN_STYLE[ch][1]) for j, ch in enumerate(CHAINS)}
    ax_g = fig.add_subplot(gs[1, :])
    y_max = max(np.nanmax(p.gap) for p in plays.values()) + 2
    gap_axis(ax_g, t0, t1, y_max)
    mark(ax_g, 0.0, "catch", y_max - 0.3)
    styles = {"pick_kick": "-", "handoff": (0, (4, 2))}
    lines_, rel_marks = {}, {}
    for ch, p in plays.items():
        (lines_[ch],) = ax_g.plot([], [], color=pl.INK, lw=2, ls=styles[ch], label=f"{pl.CHAIN_STYLE[ch][1]} (dot: release)")
        rel = (p.release - p.catch) / tr.FPS
        rel_marks[ch] = ax_g.scatter([rel], [np.interp(rel, p.t_catch(), p.gap)], s=36, color=pl.INK, edgecolor=pl.SURFACE, linewidth=2, zorder=4, visible=False)
    ax_g.legend(loc="upper right", frameon=False, fontsize=8, labelcolor=pl.INK)

    def index_at(p: an.Play, t: float) -> int:
        return int(np.clip(round(t * tr.FPS + p.catch - p.frames[0]), 0, len(p.frames) - 1))

    def update(k: int):
        t = grid[k]
        for ch, p in plays.items():
            i = index_at(p, t)
            layers[ch].update(i)
            lines_[ch].set_data(p.t_catch()[: i + 1], p.gap[: i + 1])
            rel_marks[ch].set_visible(p.frames[i] >= p.release)
        return ()

    frames = list(range(len(grid))) + [len(grid) - 1] * HOLD
    anim = FuncAnimation(fig, update, frames=frames, interval=1000 / FPS_OUT, blit=False)
    sizes = save(anim, fig, "pick_kick_vs_handoff" + ("" if mode == "report" else "_video"), len(grid) - 1, update, use_mp4)
    plt.close(fig)
    return sizes


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    mode = sys.argv[sys.argv.index("--mode") + 1] if "--mode" in sys.argv else "report"
    if mode not in ("report", "video"):
        raise SystemExit("--mode must be report or video")
    ffmpeg = shutil.which("ffmpeg")
    use_mp4 = ffmpeg is not None and "--no-mp4" not in sys.argv
    print(f"ffmpeg: {ffmpeg or 'not found'}; MP4 {'written' if use_mp4 else 'skipped'}")
    _, chosen = select()
    for ch, (best, info) in chosen.items():
        m, sc = info["medians"], info["scales"]
        print(
            f"{ch}: shot {best['id']} (game {best['gameId']}, period {best['period']}, game clock {best['startGameClock']:.1f}); "
            f"gap at catch {best['gap_catch']:.2f} ft, hold {best['hold_time']:.2f} s; medians {m['gap_catch']:.2f} ft, {m['hold_time']:.2f} s; "
            f"scales {sc['gap_catch']:.2f}, {sc['hold_time']:.2f}; distance {info['distance']:.3f}; eligible {info['eligible']} of {info['population']} ({info['modal']})"
        )
    plays = {}
    for ch, (best, _) in chosen.items():
        plays[ch], tail = raw_play(best)
        arr = tail["arrival_after_release_s"]
        print(
            f"{ch}: outcome {plays[ch].outcome}; tail {tail['tail_frames']} frames ({tail['tail_s']:.2f} s) after release; "
            f"ball at the rim {'never within ' + str(an.RIM_REACH_FT) + ' ft' if arr is None else f'{arr:.2f} s after release'}; "
            f"capped {tail['capped']}; cut by an empty frame {tail['cut_by_empty_frame']}; "
            f"ball detected on {100 * tail['ball_detected_in_flight']:.0f}% of {tail['flight_frames']} flight frames"
        )
    sa = animation_a(plays["pick_kick"], *chosen["pick_kick"], use_mp4, mode)
    sb = animation_b(plays, chosen, use_mp4, mode)
    suffix = "" if mode == "report" else "_video"
    for name, sz in ((f"pick_kick{suffix}", sa), (f"pick_kick_vs_handoff{suffix}", sb)):
        print(name, {k: f"{v / 1e6:.2f} MB" for k, v in sz.items()})


if __name__ == "__main__":
    main()
