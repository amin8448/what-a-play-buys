"""Animations of single plays: a FIBA half court drawn with matplotlib patches.

Selection (`select_representative`). Within a chain's population, keep the
plays with the chain's most common outcome at r = 5 ft (released uncontested,
or contested before release) that are fully tracked, then take the play
nearest to the chain's medians of gap at the catch and hold time, in units of
a robust scale. Medians and scales come from the whole chain population, not
from the eligible plays, so the detection filter cannot move the target. The
scale is the MAD times 1.4826, or the interquartile range over 1.349 when the
MAD is zero. Ties go to the lowest shot id. The result is the most typical
play among the chain's most common outcome.

Frames (`play_frames`). From `LEAD` frames before the pass release to a tail
end after the shot release, in the offense frame (hoop on the left). For
the plays shown, `raw_play_frames` streams the raw tracking file (the cache
stops 0.5 s after release) and ends the tail when the ball first comes within
`RIM_REACH_FT` of the hoop center in the horizontal plane, plus `AFTER_RIM`
frames, capped at `MAX_TAIL` frames after release; an empty tracking frame in
the tail cuts it there. From that arrival the recorded outcome is shown.

Ball. The marker area grows with the ball's height z (ft):
area = clip(12 + 4 z, 16, 90) square points, so about 16 near the floor,
52 at rim height (10 ft) and 84 at an 18 ft apex.
Extrapolated positions are drawn hollow. A player absent from a frame is not
drawn on it; the defensive hull needs all five defenders; the 5 ft ring around
the receiver counts the defenders present. Selection excludes plays with an
empty frame in the window, so the last case does not arise for the plays shown.
"""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, QhullError

from analytics_cup import tracking as tr

FT_PER_M = 1 / 0.3048
LEAD = 12
TAIL = 12  # frames after release checked for gaps during selection
RIM_REACH_FT = 2.0
AFTER_RIM = 12  # frames (0.5 s) shown after the ball reaches the rim area
MAX_TAIL = 62  # frames (2.5 s) after release at most
RING_FT = 5.0
OFFENSE, DEFENSE, BALL = "#2a78d6", "#eb6834", "#0b0b0b"
CONTESTED = "#d03b3b"  # status critical, always paired with a text label
OPEN_RING = "#8a8983"
LINE = "#b9b7ae"
SURFACE, INK, INK_2 = "#fcfcfb", "#0b0b0b", "#52514e"


# ---------------------------------------------------------------------------
# Court
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FibaCourt:
    """FIBA court dimensions in meters, exposed in feet in the offense frame (origin at center court, hoop at negative x)."""

    length_m: float = 28.0
    width_m: float = 15.0
    hoop_from_baseline_m: float = 1.575
    rim_radius_m: float = 0.225
    backboard_from_baseline_m: float = 1.2
    backboard_width_m: float = 1.8
    key_length_m: float = 5.8
    key_width_m: float = 4.9
    free_throw_radius_m: float = 1.8
    restricted_radius_m: float = 1.25
    three_radius_m: float = 6.75
    three_corner_from_sideline_m: float = 0.9
    center_circle_radius_m: float = 1.8

    def ft(self, meters: float) -> float:
        return meters * FT_PER_M

    @property
    def baseline_x(self) -> float:
        return -self.ft(self.length_m / 2)

    @property
    def half_width(self) -> float:
        return self.ft(self.width_m / 2)

    @property
    def hoop_x(self) -> float:
        return self.baseline_x + self.ft(self.hoop_from_baseline_m)

    @property
    def key_end_x(self) -> float:
        return self.baseline_x + self.ft(self.key_length_m)

    @property
    def three_corner_y(self) -> float:
        return self.ft(self.width_m / 2 - self.three_corner_from_sideline_m)

    @property
    def three_corner_end_x(self) -> float:
        """x where the straight corner line meets the arc."""
        r, y = self.ft(self.three_radius_m), self.three_corner_y
        return self.hoop_x + float(np.sqrt(r**2 - y**2))


COURT = FibaCourt()


def draw_court(ax: plt.Axes, court: FibaCourt = COURT, lw: float = 1.0) -> None:
    """Half court (hoop on the left) with FIBA markings."""
    c, kw = court, {"fill": False, "ec": LINE, "lw": lw}
    b, hw = c.baseline_x, c.half_width
    ax.add_patch(mpatches.Rectangle((b, -hw), -b, 2 * hw, **kw))
    key_hw = c.ft(c.key_width_m / 2)
    ax.add_patch(mpatches.Rectangle((b, -key_hw), c.ft(c.key_length_m), 2 * key_hw, **kw))
    ft_r = c.ft(c.free_throw_radius_m)
    ax.add_patch(mpatches.Arc((c.key_end_x, 0), 2 * ft_r, 2 * ft_r, theta1=-90, theta2=90, **{k: v for k, v in kw.items() if k != "fill"}))
    ax.add_patch(mpatches.Arc((c.key_end_x, 0), 2 * ft_r, 2 * ft_r, theta1=90, theta2=270, ls=(0, (3, 3)), **{k: v for k, v in kw.items() if k != "fill"}))
    rr = c.ft(c.restricted_radius_m)
    ax.add_patch(mpatches.Arc((c.hoop_x, 0), 2 * rr, 2 * rr, theta1=-90, theta2=90, **{k: v for k, v in kw.items() if k != "fill"}))
    ax.add_patch(mpatches.Circle((c.hoop_x, 0), c.ft(c.rim_radius_m), fill=False, ec=INK_2, lw=lw))
    bb_x = b + c.ft(c.backboard_from_baseline_m)
    ax.plot([bb_x, bb_x], [-c.ft(c.backboard_width_m / 2), c.ft(c.backboard_width_m / 2)], color=INK_2, lw=lw * 1.6)
    r3, yc, xe = c.ft(c.three_radius_m), c.three_corner_y, c.three_corner_end_x
    theta = float(np.degrees(np.arcsin(yc / r3)))
    ax.add_patch(mpatches.Arc((c.hoop_x, 0), 2 * r3, 2 * r3, theta1=-theta, theta2=theta, **{k: v for k, v in kw.items() if k != "fill"}))
    for s in (-1, 1):
        ax.plot([b, xe], [s * yc, s * yc], color=LINE, lw=lw)
    cr = c.ft(c.center_circle_radius_m)
    ax.add_patch(mpatches.Arc((0, 0), 2 * cr, 2 * cr, theta1=90, theta2=270, **{k: v for k, v in kw.items() if k != "fill"}))
    ax.set_xlim(b - 1.5, 1.0)
    ax.set_ylim(-hw - 1.5, hw + 1.5)
    ax.set_aspect("equal")
    ax.axis("off")


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------
def robust_scale(x: pd.Series) -> float:
    """MAD times 1.4826; the interquartile range over 1.349 when the MAD is zero; 1.0 if both are zero."""
    x = x.dropna().astype(float)
    mad = float(np.median(np.abs(x - x.median())) * 1.4826)
    if mad > 0:
        return mad
    iqr = float((x.quantile(0.75) - x.quantile(0.25)) / 1.349)
    return iqr if iqr > 0 else 1.0


def select_representative(population: pd.DataFrame, eligible: pd.Series, cols: tuple[str, str] = ("gap_catch", "hold_time")) -> tuple[pd.Series, dict]:
    """The eligible row nearest to the population medians of `cols` in robust units.

    Returns the chosen row and a dict with the medians, scales and the distance.
    """
    med = {c: float(population[c].median()) for c in cols}
    scale = {c: robust_scale(population[c]) for c in cols}
    cand = population[eligible.reindex(population.index).fillna(False).astype(bool)].copy()
    if cand.empty:
        raise ValueError("no eligible play")
    cand["_d"] = np.sqrt(sum(((cand[c] - med[c]) / scale[c]) ** 2 for c in cols))
    best = cand.sort_values(["_d", "id"]).iloc[0]
    return best, {"medians": med, "scales": scale, "distance": float(best["_d"]), "eligible": len(cand), "population": len(population)}


def fully_tracked(windows: pd.DataFrame, shot: pd.Series) -> tuple[bool, bool]:
    """(all ten detected on every frame from pass release to release, no empty frame from LEAD before the pass to TAIL after release)."""
    w = windows[windows["shot_id"] == shot["id"]]
    span = w[(w["frameIdx"] >= shot["last_pass_frame"]) & (w["frameIdx"] <= shot["startFrame"])]
    pl = span[span["playerId"].notna()]
    n_frames = int(shot["startFrame"] - shot["last_pass_frame"] + 1)
    counts = pl.groupby("frameIdx").size()
    detected = bool(len(counts) == n_frames and (counts == 10).all() and pl["isDetected"].fillna(False).astype(bool).all())
    win = w[(w["frameIdx"] >= shot["last_pass_frame"] - LEAD) & (w["frameIdx"] <= shot["startFrame"] + TAIL)]
    expected = int(shot["startFrame"] + TAIL - (shot["last_pass_frame"] - LEAD) + 1)
    live = win[win["playerId"].notna()]["frameIdx"].nunique()
    return detected, bool(live == expected)


# ---------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------
@dataclass
class Play:
    shot_id: str
    frames: np.ndarray  # frameIdx values
    catch: int
    release: int
    pass_release: int
    offense: list[pd.DataFrame]  # per frame: playerId, x, y, det
    defense: list[pd.DataFrame]
    ball: list[tuple[float, float] | None]
    shooter: int
    gap: np.ndarray  # shooter to nearest defender per frame (NaN when unknown)
    ball_z: np.ndarray | None = None
    ball_det: np.ndarray | None = None
    arrival: int | None = None  # frame the ball first reaches the rim area
    outcome: str = ""

    def t_catch(self) -> np.ndarray:
        return (self.frames - self.catch) / tr.FPS


def ball_marker_area(z: float | None) -> float:
    """Ball marker area in square points from its height in feet (see the module docstring)."""
    if z is None or not np.isfinite(z):
        return 16.0
    return float(np.clip(12 + 4 * z, 16, 90))


def outcome_text(shot: pd.Series) -> str:
    kind = "three" if bool(shot["three"]) else "two"
    return f"{'made' if bool(shot['outcome']) else 'missed'} {kind}"


def play_frames(windows: pd.DataFrame, shot: pd.Series, end: int | None = None) -> Play:
    """Per-frame positions in the offense frame from LEAD frames before the pass release to `end` (default TAIL after release)."""
    lo = int(shot["last_pass_frame"]) - LEAD
    hi = int(shot["startFrame"]) + TAIL if end is None else int(end)
    w = windows[(windows["shot_id"] == shot["id"]) & windows["frameIdx"].between(lo, hi)].copy()
    left = bool(shot["leftHoop"]) if pd.notna(shot["leftHoop"]) else True
    w["x"], w["y"] = tr.to_offense_frame(w["x"], w["y"], left)
    frames = np.arange(lo, hi + 1)
    off, dfn, ball, gap, bz, bdet = [], [], [], [], [], []
    for f in frames:
        fw = w[w["frameIdx"] == f]
        o = fw[fw["teamId"] == shot["offTeamId"]][["playerId", "x", "y", "isDetected"]]
        d = fw[fw["teamId"] == shot["defTeamId"]][["playerId", "x", "y", "isDetected"]]
        b = fw[fw["side"] == "ball"]
        off.append(o)
        dfn.append(d)
        ball.append((float(b["x"].iloc[0]), float(b["y"].iloc[0])) if len(b) else None)
        bz.append(float(b["z"].iloc[0]) if len(b) else np.nan)
        bdet.append(bool(b["isDetected"].iloc[0]) if len(b) and pd.notna(b["isDetected"].iloc[0]) else False)
        me = o[o["playerId"] == shot["shooterId"]]
        gap.append(float(np.hypot(d["x"] - me["x"].iloc[0], d["y"] - me["y"].iloc[0]).min()) if len(me) and len(d) else np.nan)
    play = Play(str(shot["id"]), frames, int(shot["last_pass_catch_frame"]), int(shot["startFrame"]), int(shot["last_pass_frame"]), off, dfn, ball, int(shot["shooterId"]), np.array(gap), np.array(bz), np.array(bdet))
    play.arrival = rim_arrival(play)
    play.outcome = outcome_text(shot) if {"outcome", "three"} <= set(shot.index) else ""
    return play


def rim_arrival(play: Play) -> int | None:
    """First frame after release with the ball within RIM_REACH_FT of the hoop center (horizontal plane)."""
    hx, hy = tr.OFFENSE_HOOP
    for f, b in zip(play.frames, play.ball):
        if f > play.release and b is not None and np.hypot(b[0] - hx, b[1] - hy) <= RIM_REACH_FT:
            return int(f)
    return None


def raw_play_frames(shot: pd.Series, home_team_id: int, away_team_id: int) -> tuple[Play, dict]:
    """The play from the raw tracking file, with the tail ending AFTER_RIM frames after the ball reaches the rim area.

    Returns the play and a dict describing the tail (length, arrival, cap, cut by an empty frame, ball detection in flight).
    """
    lo = int(shot["last_pass_frame"]) - LEAD
    cap = int(shot["startFrame"]) + MAX_TAIL
    long = tr.frames_to_long(tr.iter_frames(tr.tracking_path(int(shot["gameId"])), set(range(lo, cap + 1))), int(shot["gameId"]), home_team_id, away_team_id)
    long.insert(0, "shot_id", shot["id"])
    empty = sorted(long.loc[long["frame_empty"] & (long["frameIdx"] > shot["startFrame"]), "frameIdx"].unique())
    first_empty = int(empty[0]) if empty else None
    full = play_frames(long, shot, end=cap)
    arrival = full.arrival
    end = cap if arrival is None else min(arrival + AFTER_RIM, cap)
    cut = first_empty is not None and first_empty <= end
    if cut:
        end = first_empty - 1
    play = play_frames(long, shot, end=end)
    rel = int(shot["startFrame"])
    flight = [i for i, f in enumerate(play.frames) if rel < f <= (arrival if arrival is not None else end)]
    info = {
        "tail_frames": end - rel,
        "tail_s": (end - rel) / tr.FPS,
        "arrival_after_release_s": None if arrival is None else (arrival - rel) / tr.FPS,
        "capped": arrival is None or arrival + AFTER_RIM > cap,
        "cut_by_empty_frame": cut,
        "ball_detected_in_flight": float(np.mean(play.ball_det[flight])) if flight else float("nan"),
        "flight_frames": len(flight),
    }
    return play, info


# ---------------------------------------------------------------------------
# Drawing one frame
# ---------------------------------------------------------------------------
class CourtLayer:
    """Artists for one court: players, ball, hull, ring and labels, updated per frame.

    The ring around the shooter appears at the catch. Up to the release it turns
    to the contested color whenever a defender is within 5 ft; after the
    release it is drawn dashed and keeps its state at the release frame, so a
    defender arriving after the ball has gone does not change the outcome
    shown. Extrapolated positions, the ball's included, are drawn hollow.
    """

    def __init__(self, ax: plt.Axes, play: Play, label: str) -> None:
        self.ax, self.play = ax, play
        draw_court(ax)
        self.hull = mpatches.Polygon(np.zeros((3, 2)), closed=True, fc=DEFENSE, alpha=0.10, ec="none", zorder=1)
        ax.add_patch(self.hull)
        self.ring = mpatches.Circle((0, 0), RING_FT, fill=False, lw=1.6, ec=OPEN_RING, zorder=2, visible=False)
        ax.add_patch(self.ring)
        self.off = ax.scatter([], [], s=70, zorder=4)
        self.dfn = ax.scatter([], [], s=70, zorder=4)
        self.ball = ax.scatter([], [], s=22, color=BALL, zorder=5)
        ax.set_title(label, loc="left", fontsize=9, color=INK, pad=16)
        self.clock = ax.text(0.0, 1.005, "", transform=ax.transAxes, ha="left", va="bottom", fontsize=8, color=INK_2)
        self.state = ax.text(0.0, -0.01, "", transform=ax.transAxes, ha="left", va="top", fontsize=8.5, fontweight="bold", color=OPEN_RING)
        self.result = ax.annotate("", xy=(0.0, -0.01), xycoords="axes fraction", xytext=(0, -14), textcoords="offset points", ha="left", va="top", fontsize=9, fontweight="bold", color=INK)
        i_rel = int(np.searchsorted(play.frames, play.release))
        self.release_state = self._contested(min(i_rel, len(play.frames) - 1))

    def _contested(self, i: int) -> bool | None:
        o, d = self.play.offense[i], self.play.defense[i]
        me = o[o["playerId"] == self.play.shooter]
        if not len(me):
            return None
        return bool((np.hypot(d["x"] - float(me["x"].iloc[0]), d["y"] - float(me["y"].iloc[0])) <= RING_FT).any())

    @staticmethod
    def _style(sc, pts: pd.DataFrame, color: str) -> None:
        det = pts["isDetected"].fillna(False).astype(bool).to_numpy()
        sc.set_offsets(pts[["x", "y"]].to_numpy() if len(pts) else np.empty((0, 2)))
        sc.set_facecolors([color if d else SURFACE for d in det])
        sc.set_edgecolors([color] * len(pts))
        sc.set_linewidths([1.6] * len(pts))

    def update(self, i: int) -> None:
        p = self.play
        o, d, b = p.offense[i], p.defense[i], p.ball[i]
        self._style(self.off, o, OFFENSE)
        self._style(self.dfn, d, DEFENSE)
        self.ball.set_offsets([b] if b is not None else np.empty((0, 2)))
        z = p.ball_z[i] if p.ball_z is not None else None
        self.ball.set_sizes([ball_marker_area(z)])
        detected = bool(p.ball_det[i]) if p.ball_det is not None else True
        self.ball.set_facecolors([BALL if detected else SURFACE])
        self.ball.set_edgecolors([BALL])
        self.ball.set_linewidths([1.4])
        reached = p.arrival is not None and p.frames[i] >= p.arrival
        self.result.set_text(p.outcome if reached and p.outcome else "")
        if len(d) == 5:
            try:
                h = ConvexHull(d[["x", "y"]].to_numpy())
                self.hull.set_xy(d[["x", "y"]].to_numpy()[h.vertices])
                self.hull.set_visible(True)
            except QhullError:
                self.hull.set_visible(False)
        else:
            self.hull.set_visible(False)
        me = o[o["playerId"] == p.shooter]
        f = p.frames[i]
        if f >= p.catch and len(me):
            after = f > p.release
            inside = self.release_state if after else self._contested(i)
            self.ring.set_center((float(me["x"].iloc[0]), float(me["y"].iloc[0])))
            self.ring.set_edgecolor(CONTESTED if inside else OPEN_RING)
            self.ring.set_linestyle((0, (4, 3)) if after else "-")
            self.ring.set_visible(True)
            if after:
                text = "at release: contested (defender within 5 ft)" if inside else "at release: open (no defender within 5 ft)"
            else:
                text = "contested: defender within 5 ft" if inside else "open: no defender within 5 ft"
            self.state.set_text(text)
            self.state.set_color(CONTESTED if inside else INK_2)
        else:
            self.ring.set_visible(False)
            self.state.set_text("")
        t = (f - p.catch) / tr.FPS
        if f < p.catch:
            phase = "before the catch"
        elif f <= p.release:
            phase = "catch to release"
        elif p.arrival is not None and f >= p.arrival:
            phase = "ball at the rim"
        else:
            phase = "ball in flight"
        self.clock.set_text(f"t = {t:+.2f} s from the catch, {phase}")
