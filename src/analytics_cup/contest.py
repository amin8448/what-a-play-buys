"""Contest dynamics: when a defender reaches the shooter after the catch.

Measured from tracking, nothing modeled. `build_contest(shots, windows, rec_def)`
returns one row per shot; `calibrate_r` chooses the contest radius.

Series. For each shot, the distance from the shooter to every defender on each
frame from `min(catch - 2 s, release - 3 s)` to release (release - 3 s when there
is no catch). `gap_any` is the minimum over defenders, `gap_rec` the distance to
the recovery defender from `geometry`. Gaps are rotation invariant, so camera
coordinates are used; only the key flag needs the offense frame. Dead frames
(empty in tracking) are NaN and never interpolated: a stoppage is not a
trajectory. `dead_frames_in_span` counts them between catch and release and
`stoppage_in_span` flags any, so downstream code can exclude those shots.

Arrival at radius r (3, 4 and 5 ft):
- `arrival_r{r}`: seconds from the catch to the first live frame with
  `gap_any <= r`. Zero when the shooter is already covered at the catch. When
  no frame qualifies before release the value is censored at release:
  `arrival = hold_time`, `censored = True`.
- `arrival_last_r{r}`: seconds from the catch to the start of the final run of
  frames with `gap_any <= r` that contains the release (clipped at the catch).
  Censored when the gap at release is above r. This is the arrival of the
  contest that exists at the shot; for handler shots it differs from the first
  crossing, because the man is often on the handler at the catch.
- `margin = hold_time - arrival`: the time the contest existed before the shot;
  zero when censored.

Head start (at the catch): `gap_catch`, the peak of `gap_any` in the 2 s before
the catch and its time (negative seconds), and the rise from 2 s before the
catch to the catch.

Closing (primary r): the arriving defender is the first to arrive, or the
closest at release when censored. `closing_speed` is minus the least-squares
slope of his own gap over the 0.4 s ending at arrival (or release), positive
when closing. `closing_speed_rel` is the same for the closest defender at
release over the last 0.4 s and is defined for every shot, with or without a
catch.

Detection. Each feature carries the share of the frames it used on which both
players were detected. Nothing is filtered here.

Window features (peak, rise, slopes) are null when fewer than half the frames
in their window are live.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from analytics_cup import geometry
from analytics_cup import tracking as tr
from analytics_cup.stats import wilson_interval

FPS = tr.FPS
RADII = (3, 4, 5)
PRE_CATCH = 50  # frames, 2 s
PRE_RELEASE = 75  # frames, 3 s
SLOPE_FRAMES = 11  # 0.4 s between first and last frame
CONTESTED_LEVELS = ("average", "plus", "blocked")


# ---------------------------------------------------------------------------
# Array primitives (pure, tested on synthetic series)
# ---------------------------------------------------------------------------
def first_crossing(gap: np.ndarray, start: int, r: float) -> int:
    """First index >= start with gap <= r (NaN never qualifies); -1 if none."""
    idx = np.flatnonzero(gap[start:] <= r)
    return int(start + idx[0]) if len(idx) else -1


def last_run_start(gap: np.ndarray, start: int, r: float) -> int:
    """Start of the final run of gap <= r ending at the last index, clipped at start; -1 if the last value is above r or NaN."""
    ok = gap <= r
    if not ok[-1]:
        return -1
    i = len(gap) - 1
    while i > start and ok[i - 1]:
        i -= 1
    return i


def slope(y: np.ndarray, t: np.ndarray) -> float:
    """Least-squares slope of y on t over finite values; NaN when under half are finite."""
    m = np.isfinite(y)
    if m.sum() < max(2, int(np.ceil(len(y) / 2))):
        return float("nan")
    return float(np.polyfit(t[m], y[m], 1)[0])


def peak(y: np.ndarray) -> tuple[float, int]:
    """(max, index of max) over finite values; (NaN, -1) when under half are finite."""
    m = np.isfinite(y)
    if m.sum() < max(1, int(np.ceil(len(y) / 2))):
        return float("nan"), -1
    i = int(np.nanargmax(y))
    return float(y[i]), i


def det_share(mask: np.ndarray) -> float:
    return float(np.mean(mask)) if len(mask) else float("nan")


def calibrate_r(gap_at_release: pd.Series, contest_level: pd.Series, rs=(2, 3, 4, 5, 6)) -> pd.DataFrame:
    """Balanced accuracy of `gap <= r` against contestLevel in {average, plus, blocked}.

    Rows with a null gap or label are dropped. The row with the highest
    balanced accuracy is flagged `chosen` (the smaller r wins a tie).
    """
    ok = gap_at_release.notna() & contest_level.notna()
    g, y = gap_at_release[ok].to_numpy(float), contest_level[ok].isin(CONTESTED_LEVELS).to_numpy()
    rows = []
    for r in rs:
        pred = g <= r
        sens = (pred & y).sum() / max(1, y.sum())
        spec = (~pred & ~y).sum() / max(1, (~y).sum())
        rows.append({"r_ft": r, "n": int(ok.sum()), "balanced_accuracy": (sens + spec) / 2, "sensitivity": sens, "specificity": spec})
    out = pd.DataFrame(rows)
    out["chosen"] = False
    out.loc[out["balanced_accuracy"].idxmax(), "chosen"] = True
    return out


# ---------------------------------------------------------------------------
# Series
# ---------------------------------------------------------------------------
def _shot_arrays(w: pd.DataFrame, s: pd.Series) -> dict[str, np.ndarray]:
    """Frame-aligned arrays for one shot: shooter detection, defender distances, detections and offense-frame positions."""
    catch = s["last_pass_catch_frame"]
    rel = int(s["startFrame"])
    lo = rel - PRE_RELEASE if pd.isna(catch) else int(min(catch - PRE_CATCH, rel - PRE_RELEASE))
    frames = np.arange(lo, rel + 1)
    w = w[(w["frameIdx"] >= lo) & (w["frameIdx"] <= rel) & w["playerId"].notna()]
    me = w[w["playerId"] == s["shooterId"]].set_index("frameIdx").reindex(frames)
    de = w[w["teamId"] == s["defTeamId"]]
    x = de.pivot_table(index="frameIdx", columns="playerId", values="x").reindex(frames)
    y = de.pivot_table(index="frameIdx", columns="playerId", values="y").reindex(frames)
    dt = de.assign(d=de["isDetected"].fillna(False).astype(float)).pivot_table(index="frameIdx", columns="playerId", values="d").reindex(frames)
    dist = np.hypot(x.to_numpy() - me["x"].to_numpy()[:, None], y.to_numpy() - me["y"].to_numpy()[:, None])
    ox, oy = tr.to_offense_frame(x.to_numpy(), y.to_numpy(), bool(s["leftHoop"]) if pd.notna(s["leftHoop"]) else True)
    return {
        "frames": frames,
        "defs": x.columns.to_numpy(),
        "dist": dist,
        "def_det": np.nan_to_num(dt.to_numpy(), nan=0.0) > 0,
        "shooter_det": me["isDetected"].fillna(False).astype(bool).to_numpy(),
        "ox": ox,
        "oy": oy,
    }


def _gap_any(dist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Minimum over defenders per frame and the column index of the minimum (-1 on dead frames)."""
    live = np.isfinite(dist).any(axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        g = np.nanmin(dist, axis=1)
    arg = np.full(len(dist), -1)
    if live.any():
        arg[live] = np.nanargmin(dist[live], axis=1)
    return g, arg


def gap_series(shots: pd.DataFrame, windows: pd.DataFrame, rec_def: pd.Series | None = None) -> pd.DataFrame:
    """Long table of the per-frame gap series: `gap_any`, its defender, `gap_rec`, detection, time to release and from the catch."""
    rec_def = rec_def if rec_def is not None else pd.Series(dtype=float)
    parts = []
    groups = dict(tuple(windows.groupby("shot_id", sort=False)))
    for _, s in shots.iterrows():
        a = _shot_arrays(groups[s["id"]], s)
        g, arg = _gap_any(a["dist"])
        n = len(a["frames"])
        who = np.where(arg >= 0, a["defs"][np.clip(arg, 0, None)], np.nan) if a["dist"].shape[1] else np.full(n, np.nan)
        det_any = a["shooter_det"] & np.array([a["def_det"][i, arg[i]] if arg[i] >= 0 else False for i in range(n)])
        rd = rec_def.get(s["id"], np.nan)
        col = np.flatnonzero(a["defs"] == rd)
        gap_rec = a["dist"][:, col[0]] if len(col) else np.full(n, np.nan)
        catch = s["last_pass_catch_frame"]
        parts.append(
            pd.DataFrame(
                {
                    "shot_id": s["id"],
                    "frameIdx": a["frames"],
                    "t_rel": (a["frames"] - int(s["startFrame"])) / FPS,
                    "t_catch": (a["frames"] - catch) / FPS if pd.notna(catch) else np.nan,
                    "gap_any": g,
                    "gap_any_def": who,
                    "gap_rec": gap_rec,
                    "det_any": det_any,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
def _features(a: dict[str, np.ndarray], s: pd.Series, rec: float, primary_r: float) -> dict[str, object]:
    g, arg = _gap_any(a["dist"])
    n = len(g)
    end = n - 1
    t = np.arange(n) / FPS
    sd = a["shooter_det"]
    both_any = sd & np.array([a["def_det"][i, arg[i]] if arg[i] >= 0 else False for i in range(n)])
    out: dict[str, object] = {"shot_id": s["id"], "gap_rel": g[end]}

    # closing speed of the closest defender at release, for every shot
    ws = slice(max(0, end - SLOPE_FRAMES + 1), end + 1)
    if arg[end] >= 0:
        c = arg[end]
        out["closing_speed_rel"] = -slope(a["dist"][ws, c], t[ws])
        out["closing_speed_rel_det"] = det_share(sd[ws] & a["def_det"][ws, c])
    else:
        out["closing_speed_rel"], out["closing_speed_rel_det"] = np.nan, np.nan

    catch = s["last_pass_catch_frame"]
    out["has_catch"] = pd.notna(catch)
    if pd.isna(catch):
        return out
    ci = int(catch) - int(a["frames"][0])
    hold = (end - ci) / FPS
    span = g[ci:]
    out["hold_time"] = hold
    out["dead_frames_in_span"] = int(np.isnan(span).sum())
    out["stoppage_in_span"] = bool(np.isnan(span).any())

    for r in RADII:
        i = first_crossing(g, ci, r)
        cen = i < 0
        arr = hold if cen else (i - ci) / FPS
        who = a["defs"][arg[i]] if not cen else np.nan
        out[f"arrival_r{r}"] = arr
        out[f"censored_r{r}"] = cen
        out[f"margin_r{r}"] = hold - arr
        out[f"arrival_def_r{r}"] = who
        out[f"arrival_is_rec_r{r}"] = (who == rec) if (not cen and pd.notna(rec)) else np.nan
        out[f"arrival_det_r{r}"] = det_share(both_any[ci : (end if cen else i) + 1])
        j = last_run_start(g, ci, r)
        cen_last = j < 0
        arr_last = hold if cen_last else (j - ci) / FPS
        out[f"arrival_last_r{r}"] = arr_last
        out[f"censored_last_r{r}"] = cen_last
        out[f"margin_last_r{r}"] = hold - arr_last

    # head start: the 2 s before the catch
    pre = slice(ci - PRE_CATCH, ci + 1)
    gp = g[pre]
    out["gap_catch"] = g[ci]
    out["gap_catch_det"] = float(both_any[ci])
    pk, pi = peak(gp)
    out["peak_pre_catch"] = pk
    out["peak_time_pre_catch"] = (pi - PRE_CATCH) / FPS if pi >= 0 else np.nan
    out["rise_pre_catch"] = g[ci] - g[ci - PRE_CATCH] if np.isfinite(g[ci - PRE_CATCH]) else np.nan
    out["pre_catch_det"] = det_share(both_any[pre])

    # closing defender at the primary radius
    i = first_crossing(g, ci, primary_r)
    k = i if i >= 0 else end
    c = arg[k]
    if c < 0:
        return out
    ws = slice(max(0, k - SLOPE_FRAMES + 1), k + 1)
    out["closer_def"] = a["defs"][c]
    out["closer_is_rec"] = (a["defs"][c] == rec) if pd.notna(rec) else np.nan
    out["closing_speed"] = -slope(a["dist"][ws, c], t[ws])
    out["closing_speed_det"] = det_share(sd[ws] & a["def_det"][ws, c])
    out["closer_gap_catch"] = a["dist"][ci, c]
    out["closer_in_key_catch"] = bool(geometry.in_key(a["ox"][ci, c], a["oy"][ci, c])) if np.isfinite(a["ox"][ci, c]) else np.nan
    return out


def build_contest(
    shots: pd.DataFrame, windows: pd.DataFrame, rec_def: pd.Series | None = None, primary_r: float = 5.0
) -> pd.DataFrame:
    """One row per shot with arrival, margin, head start and closing features.

    `shots` needs `id`, `shooterId`, `defTeamId`, `startFrame`,
    `last_pass_catch_frame` and `leftHoop`. `rec_def` maps shot id to the
    recovery defender from `geometry.build_geometry`.
    """
    rec_def = rec_def if rec_def is not None else pd.Series(dtype=float)
    groups = dict(tuple(windows.groupby("shot_id", sort=False)))
    rows = [_features(_shot_arrays(groups[s["id"]], s), s, rec_def.get(s["id"], np.nan), primary_r) for _, s in shots.iterrows()]
    out = pd.DataFrame(rows)
    for c in [c for c in out.columns if c.startswith(("censored", "arrival_is_rec", "closer_is_rec", "closer_in_key")) or c in ("stoppage_in_span", "has_catch")]:
        out[c] = out[c].map(lambda v: pd.NA if (v is None or (isinstance(v, float) and np.isnan(v))) else bool(v)).astype("boolean")
    return out


# ---------------------------------------------------------------------------
# Radius sensitivity (design 03, section 7)
# ---------------------------------------------------------------------------
def span_min(gap: np.ndarray) -> float:
    """Minimum over the finite values of a gap series; NaN when there are none (dead frames never count)."""
    finite = np.isfinite(gap)
    return float(gap[finite].min()) if finite.any() else float("nan")


def min_gap_after_catch(shots: pd.DataFrame, windows: pd.DataFrame) -> pd.Series:
    """Minimum nearest-defender gap (ft) over the live frames from the catch to the release, inclusive, per shot id.

    A shooter is contested at radius r (a first arrival, `arrival_r{r}` not
    censored) exactly when this minimum is at or below r, so one value per
    shot gives the contest status at every radius. Shots without a catch get NaN.
    """
    groups = dict(tuple(windows.groupby("shot_id", sort=False)))
    out = {}
    for _, s in shots.iterrows():
        catch = s["last_pass_catch_frame"]
        if pd.isna(catch):
            out[s["id"]] = float("nan")
            continue
        a = _shot_arrays(groups[s["id"]], s)
        g, _ = _gap_any(a["dist"])
        out[s["id"]] = span_min(g[int(catch) - int(a["frames"][0]) :])
    return pd.Series(out, name="min_gap", dtype=float)


def choose_r_logo(gap_at_release: pd.Series, contest_level: pd.Series, games: pd.Series, rs, primary: float = 5.0) -> pd.DataFrame:
    """Leave one game out: the radius `calibrate_r` chooses on the other games, and the held-out game's balanced accuracy at it and at `primary`.

    The three inputs are aligned row by row; `primary` must be in `rs`.
    """
    gap, level, game = gap_at_release.reset_index(drop=True), contest_level.reset_index(drop=True), games.reset_index(drop=True)
    rows = []
    for g in sorted(game.unique()):
        held = game == g
        chosen = calibrate_r(gap[~held], level[~held], rs)
        r = float(chosen.loc[chosen["chosen"], "r_ft"].item())
        test = calibrate_r(gap[held], level[held], rs).set_index("r_ft")
        rows.append(
            {
                "held_out_game": g,
                "shots": int(test["n"].iloc[0]),
                "r_chosen_ft": r,
                "balanced_accuracy_at_chosen": float(test.loc[r, "balanced_accuracy"]),
                f"balanced_accuracy_at_{primary:g}_ft": float(test.loc[primary, "balanced_accuracy"]),
            }
        )
    return pd.DataFrame(rows)


def uncontested_by_radius(min_gap: pd.Series, group: pd.Series, rs) -> pd.DataFrame:
    """Share released uncontested (minimum gap above r) per group and radius, with Wilson 95% intervals."""
    rows = []
    for g, m in min_gap.groupby(group.to_numpy(), sort=False):
        v = m.to_numpy(dtype=float)
        for r in rs:
            k = int((v > r).sum())
            lo, hi = wilson_interval(k, len(v))
            rows.append({"group": g, "r_ft": float(r), "shots": len(v), "uncontested": k, "share": k / len(v), "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def bootstrap_difference(a: np.ndarray, b: np.ndarray, rs, n_boot: int = 2000, seed: int = 20261001) -> pd.DataFrame:
    """Difference in the share released uncontested (minimum gap above r), sample `a` minus sample `b`, per radius.

    Percentile 95% interval from `n_boot` resamples of each sample (shots resampled within sample).
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    rs = np.asarray(rs, dtype=float)
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, len(rs)))
    for i in range(n_boot):
        ra, rb = a[rng.integers(0, len(a), len(a))], b[rng.integers(0, len(b), len(b))]
        draws[i] = [(ra > r).mean() - (rb > r).mean() for r in rs]
    point = np.array([(a > r).mean() - (b > r).mean() for r in rs])
    return pd.DataFrame({"r_ft": rs, "difference": point, "ci_low": np.percentile(draws, 2.5, axis=0), "ci_high": np.percentile(draws, 97.5, axis=0)})

