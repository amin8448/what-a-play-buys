"""Defensive and offensive shape from the tracking cache, around the catch.

`shape_series(shots, windows)` returns one row per shot and frame from
`min(catch - 2 s, release - 3 s)` to release, in the offense frame:
`def_hull` and `off_hull` (convex hull area of the five defenders and five
attackers, sq ft), `def_in_key` and `off_in_key` (players inside the key,
`geometry.in_key`), `def_spread` (mean of the ten pairwise defender
distances, ft), `ball_x` (ball depth, ft), `n_def_det` (defenders detected).
Shots without a catch are skipped.

Hulls use all five players, including extrapolated positions. A hull of the
detected players only would have a variable number of vertices and would
shrink whenever a defender leaves the screen, which happens most for the
defenders far from the ball, that is the hull's corners; the bias would then
depend on how tight the camera is, which depends on the play. Extrapolated
positions add noise instead, and every feature carries the share of
defenders detected on the frames it used.

Missing players. Hull, spread and key counts are null on a frame unless all
five players of that side are present. On live frames in the 10 games this
never binds (every live frame has five and five); it matters on dead frames,
which are null, and on other exports.

`shape_features(series, shots)` returns one row per shot:
- values at pass release, catch and release of `def_hull`, `off_hull`,
  `def_in_key`, `off_in_key`, `def_spread`, with `def_det_{moment}`;
- over the window from 2 s before the catch to release: `def_hull_min`
  (the trough) with its time relative to the catch and to release,
  `def_in_key_at_trough`, and `def_in_key_max` with the time of the first
  frame at that peak;
- `collapse` = hull 2 s before the catch minus the trough; `recovery` = hull
  at release minus the trough; `recovery_fraction` = recovery / collapse,
  null when collapse is under `MIN_COLLAPSE` sq ft;
- `key_collapse` = key peak minus the count 2 s before the catch;
  `key_recovery` = key peak minus the count at release;
  `key_recovery_fraction`, null when key_collapse is under one defender;
- `def_det_share_window`: mean share of the five defenders detected over the
  live frames of the window.
Window features are null when fewer than half its frames are live; the
single-frame references (2 s before the catch, release) are null if that
frame is dead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, QhullError

from analytics_cup import geometry
from analytics_cup import tracking as tr

FPS = tr.FPS
PRE_CATCH = 50  # frames, 2 s
PRE_RELEASE = 75  # frames, 3 s
MIN_COLLAPSE = 20.0  # sq ft
MOMENTS = {"pass": "last_pass_frame", "catch": "last_pass_catch_frame", "rel": "startFrame"}
SERIES_COLUMNS = ["def_hull", "off_hull", "def_in_key", "off_in_key", "def_spread"]


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------
def hull_area(points: np.ndarray) -> float:
    """Convex hull area of 2-D points; 0 for collinear points, NaN for fewer than three or any NaN."""
    if len(points) < 3 or not np.isfinite(points).all():
        return float("nan")
    try:
        return float(ConvexHull(points).volume)
    except QhullError:
        return 0.0


def count_in_key(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Players inside the key per row; x and y are (frames, players)."""
    return geometry.in_key(x, y).sum(axis=-1)


def mean_pairwise(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Mean pairwise distance per row; x and y are (frames, players)."""
    d = np.hypot(x[:, :, None] - x[:, None, :], y[:, :, None] - y[:, None, :])
    iu = np.triu_indices(x.shape[1], 1)
    return d[:, iu[0], iu[1]].mean(axis=1)


def trough(y: np.ndarray) -> tuple[float, int]:
    """(min, index of min) over finite values; (NaN, -1) when under half are finite."""
    m = np.isfinite(y)
    if m.sum() < max(1, int(np.ceil(len(y) / 2))):
        return float("nan"), -1
    i = int(np.nanargmin(y))
    return float(y[i]), i


def first_peak(y: np.ndarray) -> tuple[float, int]:
    """(max, first index reaching it) over finite values; (NaN, -1) when under half are finite."""
    m = np.isfinite(y)
    if m.sum() < max(1, int(np.ceil(len(y) / 2))):
        return float("nan"), -1
    v = np.nanmax(y)
    return float(v), int(np.flatnonzero(y == v)[0])


# ---------------------------------------------------------------------------
# Series
# ---------------------------------------------------------------------------
def _side_arrays(rows: pd.DataFrame, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(x, y, detected) arrays of shape (frames, 5); NaN rows where the side does not have exactly five players."""
    n = len(frames)
    x = np.full((n, 5), np.nan)
    y = np.full((n, 5), np.nan)
    det = np.zeros((n, 5), dtype=bool)
    if rows.empty:
        return x, y, det
    rows = rows.sort_values(["frameIdx", "playerId"])
    counts = rows.groupby("frameIdx").size()
    full = counts.index[counts == 5]
    r = rows[rows["frameIdx"].isin(full)]
    pos = np.searchsorted(frames, full.to_numpy())
    x[pos] = r["x"].to_numpy().reshape(-1, 5)
    y[pos] = r["y"].to_numpy().reshape(-1, 5)
    det[pos] = r["isDetected"].fillna(False).astype(bool).to_numpy().reshape(-1, 5)
    return x, y, det


def shot_shape(w: pd.DataFrame, s: pd.Series) -> pd.DataFrame:
    """Per-frame shape series for one shot (offense frame)."""
    rel = int(s["startFrame"])
    catch = s["last_pass_catch_frame"]
    lo = int(min(catch - PRE_CATCH, rel - PRE_RELEASE))
    frames = np.arange(lo, rel + 1)
    w = w[(w["frameIdx"] >= lo) & (w["frameIdx"] <= rel)].copy()
    left = bool(s["leftHoop"]) if pd.notna(s["leftHoop"]) else True
    w["x"], w["y"] = tr.to_offense_frame(w["x"], w["y"], left)
    players = w[w["playerId"].notna()]
    dx, dy, ddet = _side_arrays(players[players["teamId"] == s["defTeamId"]], frames)
    ox, oy, _ = _side_arrays(players[players["teamId"] == s["offTeamId"]], frames)
    ball = w[w["side"] == "ball"].drop_duplicates("frameIdx").set_index("frameIdx")["x"].reindex(frames)
    live_d = np.isfinite(dx).all(axis=1)
    live_o = np.isfinite(ox).all(axis=1)
    out = pd.DataFrame(
        {
            "shot_id": s["id"],
            "frameIdx": frames,
            "t_rel": (frames - rel) / FPS,
            "t_catch": (frames - catch) / FPS,
            "def_hull": [hull_area(np.column_stack([dx[i], dy[i]])) for i in range(len(frames))],
            "off_hull": [hull_area(np.column_stack([ox[i], oy[i]])) for i in range(len(frames))],
            "def_in_key": np.where(live_d, count_in_key(dx, dy), np.nan),
            "off_in_key": np.where(live_o, count_in_key(ox, oy), np.nan),
            "def_spread": np.where(live_d, mean_pairwise(dx, dy), np.nan),
            "ball_x": ball.to_numpy(),
            "n_def_det": np.where(live_d, ddet.sum(axis=1), np.nan),
        }
    )
    return out


def shape_series(shots: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """Shape series for every shot with a catch. `shots` needs `id`, `startFrame`,
    `last_pass_catch_frame`, `leftHoop`, `offTeamId`, `defTeamId`."""
    s = shots[shots["last_pass_catch_frame"].notna()]
    groups = dict(tuple(windows[windows["shot_id"].isin(s["id"])].groupby("shot_id", sort=False)))
    return pd.concat([shot_shape(groups[r["id"]], r) for _, r in s.iterrows()], ignore_index=True)


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
def _features(g: pd.DataFrame, s: pd.Series) -> dict[str, object]:
    f = g["frameIdx"].to_numpy()
    rel = int(s["startFrame"])
    catch = int(s["last_pass_catch_frame"])
    at = {m: (int(s[c]) if pd.notna(s[c]) else None) for m, c in MOMENTS.items()}
    idx = {m: (int(np.searchsorted(f, v)) if v is not None and f[0] <= v <= f[-1] else None) for m, v in at.items()}
    out: dict[str, object] = {"shot_id": s["id"]}
    for m, i in idx.items():
        for col in SERIES_COLUMNS:
            out[f"{col}_{m}"] = g[col].iloc[i] if i is not None else np.nan
        out[f"def_det_{m}"] = g["n_def_det"].iloc[i] / 5 if i is not None else np.nan

    ci = int(np.searchsorted(f, catch))
    end = int(np.searchsorted(f, rel))
    ref = ci - PRE_CATCH
    hull = g["def_hull"].to_numpy()
    key = g["def_in_key"].to_numpy()
    win = slice(ref, end + 1)

    lo, li = trough(hull[win])
    out["def_hull_min"] = lo
    out["def_hull_min_t_catch"] = (ref + li - ci) / FPS if li >= 0 else np.nan
    out["def_hull_min_t_rel"] = (ref + li - end) / FPS if li >= 0 else np.nan
    out["def_in_key_at_trough"] = key[ref + li] if li >= 0 else np.nan
    hi, ki = first_peak(key[win])
    out["def_in_key_max"] = hi
    out["def_in_key_max_t_catch"] = (ref + ki - ci) / FPS if ki >= 0 else np.nan
    out["def_in_key_max_t_rel"] = (ref + ki - end) / FPS if ki >= 0 else np.nan

    out["def_hull_ref"] = hull[ref]
    out["collapse"] = hull[ref] - lo
    out["recovery"] = hull[end] - lo
    out["recovery_fraction"] = out["recovery"] / out["collapse"] if np.isfinite(out["collapse"]) and out["collapse"] >= MIN_COLLAPSE else np.nan
    out["def_in_key_ref"] = key[ref]
    out["key_collapse"] = hi - key[ref]
    out["key_recovery"] = hi - key[end]
    out["key_recovery_fraction"] = out["key_recovery"] / out["key_collapse"] if np.isfinite(out["key_collapse"]) and out["key_collapse"] >= 1 else np.nan
    det = g["n_def_det"].to_numpy()[win]
    out["def_det_share_window"] = float(np.nanmean(det) / 5) if np.isfinite(det).any() else np.nan
    return out


def shape_features(series: pd.DataFrame, shots: pd.DataFrame) -> pd.DataFrame:
    """One row per shot with a catch; see the module docstring for the columns."""
    groups = dict(tuple(series.groupby("shot_id", sort=False)))
    s = shots[shots["last_pass_catch_frame"].notna() & shots["id"].isin(groups)]
    return pd.DataFrame([_features(groups[r["id"]], r) for _, r in s.iterrows()])
