"""Tracking data: streaming extraction of shot windows, coordinate transform, gaps.

The tracking files are gzipped JSON Lines, one frame per line at 25 fps, about
half of them dead frames with empty player lists. Nothing here loads a whole
file into memory: `iter_frames` streams and only parses the frames requested.

Cache
-----
`build_cache` writes one parquet per game under `data/cache/` with every frame
in a window around each usable shot: from the earliest of 3 s before release,
12 frames before the last pass to the shooter, 2 s before the shooter's catch
and 5 frames before a linked closeout's touch frame, to 0.5 s after release.
The pass lead keeps catch-level geometry (pass release, catch, shot release)
inside the window; the catch lead keeps the 2 s before the catch, used for the
defender's head start in `contest`; see `shot_windows`. Long format, one
row per shot, frame and tracked object (10 players plus the ball). Empty frames
are kept as a single row with `frame_empty = True` so that gaps are countable.
Coordinates in the cache are raw camera coordinates.

Coordinate frames
-----------------
Tracking `xyz` is in the broadcast camera frame. Event locations are in the
offense frame: the hoop the offense attacks is at negative x. The two differ by
a 180 degree rotation whenever `possessions.leftHoop` is false (the offense
attacks the right broadcast hoop). `to_offense_frame` applies that rule and
`OFFENSE_HOOP` holds the hoop position in the offense frame, set from the audit
in reports/audit_02_tracking.md (FIBA geometry, 28 m court, hoop center 1.575 m
from the baseline).

Notebook helper
---------------
`load_shot_window(shot_id)` returns one shot's window from the cache, already in
the offense frame, with `t_rel` = seconds relative to release (negative before)
and `is_shooter`, `is_defense` flags. Use it to plot a single play.
"""

from __future__ import annotations

import gzip
import json
import re
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from analytics_cup.paths import DATA_DIR, GAME_IDS, tracking_path

CACHE_DIR = DATA_DIR.parent.parent / "cache"
FPS = 25
WINDOW_BEFORE = 75  # frames, 3 s
WINDOW_AFTER = 12  # frames, 0.48 s
CLOSEOUT_LEAD = 5  # frames kept before a linked closeout's touch frame
PASS_LEAD = 12  # frames kept before the last pass to the shooter
CATCH_LEAD = 50  # frames (2 s) kept before the shooter's catch

# Offense frame: attacked hoop on negative x. 28 m court, hoop center 1.575 m
# from the baseline: (14 - 1.575) m = 12.425 m = 40.76 ft.
OFFENSE_HOOP = (-40.76, 0.0)

_FRAME_RE = re.compile(rb'"frameIdx":\s*(\d+)')

LONG_COLUMNS = [
    "shot_id",
    "gameId",
    "frameIdx",
    "wallClock",
    "period",
    "gameClock",
    "shotClock",
    "gameClockStopped",
    "frame_empty",
    "side",
    "playerId",
    "teamId",
    "x",
    "y",
    "z",
    "speed",
    "isDetected",
    "predError",
]


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------
def iter_frames(
    path: Path, wanted: set[int] | None = None
) -> Iterator[dict[str, Any]]:
    """Yield parsed frames from a gzipped JSONL tracking file.

    With `wanted`, only lines whose `frameIdx` is in the set are parsed; the
    index is read from the raw bytes first so unwanted lines cost one regex.
    """
    with gzip.open(path, "rb") as fh:
        for line in fh:
            if not line.strip():
                continue
            if wanted is not None:
                m = _FRAME_RE.search(line, 0, 40)
                if m is None or int(m.group(1)) not in wanted:
                    continue
            yield json.loads(line)


def count_lines(path: Path) -> tuple[int, int]:
    """Return (total frames, dead frames) for one tracking file, without parsing JSON."""
    total = dead = 0
    with gzip.open(path, "rb") as fh:
        for line in fh:
            if not line.strip():
                continue
            total += 1
            if b'"homePlayers": []' in line and b'"awayPlayers": []' in line:
                dead += 1
    return total, dead


def frames_to_long(
    frames: Iterable[dict[str, Any]],
    game_id: int,
    home_team_id: int,
    away_team_id: int,
) -> pd.DataFrame:
    """One row per tracked object per frame; empty frames become one flagged row."""
    rows: list[tuple] = []
    for f in frames:
        base = (
            game_id,
            f["frameIdx"],
            f["wallClock"],
            f["period"],
            f["gameClock"],
            f.get("shotClock"),
            f["gameClockStopped"],
        )
        home, away, ball = f.get("homePlayers") or [], f.get("awayPlayers") or [], f.get("ball") or {}
        if not home and not away and not ball:
            rows.append((*base, True, None, None, None, np.nan, np.nan, np.nan, np.nan, None, np.nan))
            continue
        for side, team_id, players in (("home", home_team_id, home), ("away", away_team_id, away)):
            for p in players:
                x, y, z = p["xyz"]
                rows.append((*base, False, side, p["playerId"], team_id, x, y, z, p.get("speed"), bool(p.get("isDetected")), p.get("predError")))
        if ball:
            x, y, z = ball["xyz"]
            rows.append((*base, False, "ball", None, None, x, y, z, ball.get("speed"), bool(ball.get("isDetected")), ball.get("predError")))
    cols = LONG_COLUMNS[1:]
    df = pd.DataFrame(rows, columns=cols)
    df["playerId"] = df["playerId"].astype("Int64")
    df["teamId"] = df["teamId"].astype("Int64")
    df["isDetected"] = df["isDetected"].astype("boolean")
    return df


# ---------------------------------------------------------------------------
# Windows and cache
# ---------------------------------------------------------------------------
def shot_windows(shots: pd.DataFrame, closeouts: pd.DataFrame) -> pd.DataFrame:
    """Frame window per shot, ending 0.5 s after release.

    The start is the earliest of: 3 s before release; `PASS_LEAD` frames before
    the last pass to the shooter (column `last_pass_frame`, from
    `chains.build_chains`, used when present) so the pass release and a short
    run-up before it are inside the window; `CATCH_LEAD` frames (2 s) before the
    catch (`last_pass_catch_frame`) so the defender's head start before the
    catch can be measured; and `CLOSEOUT_LEAD` frames before a closeout linked
    by `touchId`. Window length is not capped.
    """
    w = shots[["id", "gameId", "startFrame", "touchId"]].rename(columns={"id": "shot_id"}).copy()
    w["win_start"] = w["startFrame"] - WINDOW_BEFORE
    w["win_end"] = w["startFrame"] + WINDOW_AFTER
    if "last_pass_frame" in shots.columns:
        lp = shots["last_pass_frame"].to_numpy(dtype=float) - PASS_LEAD
        w["win_start"] = np.fmin(w["win_start"].to_numpy(dtype=float), lp).astype(int)
    if "last_pass_catch_frame" in shots.columns:
        lc = shots["last_pass_catch_frame"].to_numpy(dtype=float) - CATCH_LEAD
        w["win_start"] = np.fmin(w["win_start"].to_numpy(dtype=float), lc).astype(int)
    co = closeouts.dropna(subset=["touchId", "touchFrame"]).drop_duplicates("touchId")
    co = co[["touchId", "touchFrame"]]
    w = w.merge(co, on="touchId", how="left")
    ext = w["touchFrame"].notna()
    w.loc[ext, "win_start"] = np.minimum(
        w.loc[ext, "win_start"], (w.loc[ext, "touchFrame"] - CLOSEOUT_LEAD).astype(int)
    )
    w["win_start"] = w["win_start"].clip(lower=0).astype(int)
    w["window_extended"] = ext
    return w.drop(columns=["touchFrame"])


def cache_path(game_id: int) -> Path:
    """Parquet path of one game's cached windows."""
    return CACHE_DIR / f"tracking_windows_{game_id}.parquet"


def extract_game_windows(
    game_id: int,
    windows: pd.DataFrame,
    home_team_id: int,
    away_team_id: int,
    path: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Stream one game once and return the long table of all its shot windows.

    Frames shared by overlapping windows are duplicated, once per `shot_id`.
    The second return value holds loading statistics for the report. `path`
    overrides the configured location of the game's tracking file.
    """
    w = windows[windows["gameId"] == game_id]
    wanted: set[int] = set()
    for a, b in zip(w["win_start"], w["win_end"]):
        wanted.update(range(int(a), int(b) + 1))
    t0 = time.perf_counter()
    long = frames_to_long(iter_frames(tracking_path(game_id) if path is None else path, wanted), game_id, home_team_id, away_team_id)
    elapsed = time.perf_counter() - t0
    present = set(long["frameIdx"].unique())
    parts = []
    for shot_id, a, b in zip(w["shot_id"], w["win_start"], w["win_end"]):
        part = long[(long["frameIdx"] >= a) & (long["frameIdx"] <= b)].copy()
        part.insert(0, "shot_id", shot_id)
        parts.append(part)
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=LONG_COLUMNS)
    stats = {
        "frames_wanted": len(wanted),
        "frames_found": len(present),
        "frames_missing": len(wanted - present),
        "rows": len(out),
        "seconds": elapsed,
    }
    return out, stats


def build_cache(
    shots: pd.DataFrame,
    closeouts: pd.DataFrame,
    rosters: dict[int, tuple[int, int]],
    game_ids: Iterable[int] = GAME_IDS,
    force: bool = False,
) -> pd.DataFrame:
    """Write one parquet per game under `data/cache/`; return per-game load statistics.

    `rosters` maps gameId to (home_team_id, away_team_id).
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    windows = shot_windows(shots, closeouts)
    rows = []
    for g in game_ids:
        path = cache_path(g)
        if path.exists() and not force:
            cached = pd.read_parquet(path, columns=["shot_id", "frameIdx"])
            rows.append({"gameId": g, "cached": True, "rows": len(cached), "bytes": path.stat().st_size})
            continue
        long, stats = extract_game_windows(g, windows, *rosters[g])
        long.to_parquet(path, index=False)
        rows.append({"gameId": g, "cached": False, **stats, "bytes": path.stat().st_size})
    return pd.DataFrame(rows)


def load_windows(game_ids: Iterable[int] = GAME_IDS) -> pd.DataFrame:
    """Concatenate the cached windows for the given games (raw camera coordinates)."""
    return pd.concat([pd.read_parquet(cache_path(g)) for g in game_ids], ignore_index=True)


# ---------------------------------------------------------------------------
# Coordinates
# ---------------------------------------------------------------------------
def to_offense_frame(
    x: np.ndarray | pd.Series, y: np.ndarray | pd.Series, left_hoop: np.ndarray | pd.Series | bool
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate camera coordinates into the offense frame (attacked hoop at negative x).

    When the offense attacks the left broadcast hoop the frames coincide;
    otherwise both axes flip (a 180 degree rotation about the court center).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    flip = ~np.asarray(left_hoop, dtype=bool)
    sign = np.where(flip, -1.0, 1.0)
    return x * sign, y * sign


def hoop_distance(x: np.ndarray | pd.Series, y: np.ndarray | pd.Series, hoop: tuple[float, float] = OFFENSE_HOOP) -> np.ndarray:
    """Euclidean distance in feet from offense-frame points to the attacked hoop."""
    return np.hypot(np.asarray(x, dtype=float) - hoop[0], np.asarray(y, dtype=float) - hoop[1])


# ---------------------------------------------------------------------------
# Per-shot helpers
# ---------------------------------------------------------------------------
def player_track(window: pd.DataFrame, player_id: int) -> pd.DataFrame:
    """One player's rows in a shot window, indexed by frameIdx and sorted."""
    t = window[window["playerId"] == player_id].sort_values("frameIdx")
    return t.set_index("frameIdx")


def pair_gap(window: pd.DataFrame, id_a: int, id_b: int) -> pd.Series:
    """Distance between two players per frame (frames where both are present)."""
    a = player_track(window, id_a)[["x", "y"]]
    b = player_track(window, id_b)[["x", "y"]]
    j = a.join(b, how="inner", lsuffix="_a", rsuffix="_b")
    return pd.Series(np.hypot(j["x_a"] - j["x_b"], j["y_a"] - j["y_b"]), index=j.index, name="gap")


def smooth_xy(track: pd.DataFrame, window_frames: int = 9, polyorder: int = 2) -> pd.DataFrame:
    """Savitzky-Golay smoothed copy of a player's x and y (needs a contiguous frame index).

    Tracks shorter than the window are returned unchanged.
    """
    out = track.copy()
    if len(out) < window_frames:
        return out
    for c in ("x", "y"):
        out[c] = savgol_filter(out[c].to_numpy(dtype=float), window_frames, polyorder, mode="interp")
    return out


def detection_summary(window: pd.DataFrame, player_id: int, release_frame: int, n_frames: int = 25) -> dict[str, float]:
    """Detection of one player over the `n_frames` ending at the release frame."""
    t = player_track(window, player_id)
    span = range(release_frame - n_frames + 1, release_frame + 1)
    t = t[t.index.isin(span)]
    present = len(t)
    detected = int(t["isDetected"].fillna(False).sum()) if present else 0
    at_release = t.loc[release_frame] if release_frame in t.index else None
    return {
        "frames_present": present,
        "frames_detected": detected,
        "share_detected": detected / n_frames,
        "detected_at_release": bool(at_release["isDetected"]) if at_release is not None else False,
        "predError_at_release": float(at_release["predError"]) if at_release is not None else np.nan,
    }


def load_shot_window(shot_id: str, shots: pd.DataFrame | None = None) -> pd.DataFrame:
    """One shot's window in the offense frame with `t_rel` seconds relative to release.

    Reads the game's cached parquet. `shots` must carry `id`, `gameId`, `startFrame`,
    `shooterId`, `defTeamId`, `closestDefId` and `leftHoop` (join `possessions.leftHoop`
    on `possessionId`); when omitted it is built from the event files, which is slower.
    Adds `is_shooter`, `is_closest_def`, `is_defense`.
    """
    if shots is None:
        from analytics_cup import io
        from analytics_cup import shots as sh

        ev = io.load_all_games()
        shots = sh.add_fga_flag(ev["shots"])
        shots = shots.merge(ev["possessions"][["id", "leftHoop"]].rename(columns={"id": "possessionId"}), on="possessionId", how="left")
    row = shots.loc[shots["id"] == shot_id]
    if row.empty:
        raise KeyError(f"unknown shot id {shot_id}")
    row = row.iloc[0]
    w = pd.read_parquet(cache_path(int(row["gameId"])))
    w = w[w["shot_id"] == shot_id].copy()
    w["x"], w["y"] = to_offense_frame(w["x"], w["y"], bool(row["leftHoop"]))
    w["t_rel"] = (w["frameIdx"] - int(row["startFrame"])) / FPS
    w["is_shooter"] = w["playerId"] == row["shooterId"]
    w["is_closest_def"] = w["playerId"] == row["closestDefId"]
    w["is_defense"] = w["teamId"] == row["defTeamId"]
    return w.sort_values(["frameIdx", "side", "playerId"]).reset_index(drop=True)
