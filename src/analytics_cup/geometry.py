"""Catch-level geometry: the shooter and his defenders at pass release, catch and shot release.

`build_geometry(chains_df, windows, matchups, chances)` returns one row per shot.

Moments. `pass` is the release of the last completed pass to the shooter
(`last_pass_frame`), `catch` its reception (`last_pass_catch_frame`), `rel` the
shot release (`startFrame`). Shots with no such pass keep only `rel`. The
tracking cache windows start early enough to contain the pass release (see
`tracking.shot_windows`). Positions are in the offense frame.

Per moment `m` in (pass, catch, rel): shooter position and detection; closest
and second closest defender to the shooter with distance and detection; the
matchup defender with distance and detection.

Matchup lookup rules. The matchup at a frame is the `matchups` interval with
`offPlayerId` = shooter covering that frame. When several intervals cover it,
the latest `startFrame` wins (`{m}_matchup_def`) and the other covering
defender is kept as `{m}_matchup_def_2` with `{m}_double_assignment = True`.
When none covers it the matchup is null, with no nearest-interval guessing, and
`{m}_matchup_reason` says why: `backcourt` (before the chance's
`frontcourtFrame`, when no assignment exists), `no_row` (the shooter has no
interval in the chance), `not_started`, `ended` or `gap`.

Recovery defender (`rec_*`): the shooter's matchup at pass release, else at
the catch, else at shot release (`rec_def_source`). Distance to the shooter,
delivered speed and detection at each moment; path length from pass release
to shot release; distance to the ball and whether he stood in the key at
pass release; and `rec_contested`, whether he was the closest defender at
shot release. `rec_dist_pass` is his distance to the shooter at pass release.

Key. `KEY_X_MAX` and `KEY_HALF_WIDTH` define the FIBA restricted-area
rectangle (the key) in the offense frame: the key is 5.8 m deep from the
baseline and 4.9 m wide; the hoop center is 1.575 m from the baseline, so the
key ends 4.225 m = 13.86 ft beyond the hoop center, and its half-width is
2.45 m = 8.04 ft, taken as 8 ft. Until 24 September 2026 this module used the
exploration notebook's wider region (x within 19 ft of the hoop), which
reached roughly to the free-throw line extended; counts in the key are lower.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analytics_cup import tracking as tr

MOMENTS: dict[str, str] = {"pass": "last_pass_frame", "catch": "last_pass_catch_frame", "rel": "startFrame"}
KEY_DEPTH_FROM_HOOP = 13.86  # ft: (5.8 - 1.575) m
KEY_X_MAX = tr.OFFENSE_HOOP[0] + KEY_DEPTH_FROM_HOOP
KEY_HALF_WIDTH = 8.0  # ft: 2.45 m is 8.04 ft


def in_key(
    x: pd.Series | np.ndarray, y: pd.Series | np.ndarray, x_max: float = KEY_X_MAX, half_width: float = KEY_HALF_WIDTH
) -> np.ndarray:
    """Offense-frame points inside the key (FIBA dimensions by default)."""
    return (np.asarray(x, dtype=float) < x_max) & (np.abs(np.asarray(y, dtype=float)) < half_width)


def moment_frames(shots: pd.DataFrame) -> pd.DataFrame:
    """Long table (shot_id, moment, frame) for the moments each shot has."""
    parts = []
    for m, col in MOMENTS.items():
        d = shots[["id", col]].dropna().rename(columns={"id": "shot_id", col: "frame"})
        d["moment"] = m
        parts.append(d)
    out = pd.concat(parts, ignore_index=True)
    out["frame"] = out["frame"].astype(int)
    return out


def positions_at(moments: pd.DataFrame, windows: pd.DataFrame, shots: pd.DataFrame) -> pd.DataFrame:
    """Every tracked object at each (shot, moment), in the offense frame."""
    w = windows[["shot_id", "frameIdx", "side", "playerId", "teamId", "x", "y", "speed", "isDetected"]]
    p = moments.merge(w, left_on=["shot_id", "frame"], right_on=["shot_id", "frameIdx"], how="inner").drop(columns="frameIdx")
    meta = shots[["id", "leftHoop", "shooterId", "defTeamId"]].rename(columns={"id": "shot_id"})
    p = p.merge(meta, on="shot_id", how="left")
    p["x"], p["y"] = tr.to_offense_frame(p["x"], p["y"], p["leftHoop"].fillna(True).astype(bool))
    p["isDetected"] = p["isDetected"].fillna(False).astype(bool)
    return p


def lookup_matchups(queries: pd.DataFrame, matchups: pd.DataFrame, chances: pd.DataFrame) -> pd.DataFrame:
    """Matchup defender of `offPlayerId` at `frame` for each query row.

    `queries` has `key`, `chanceId`, `offPlayerId`, `frame`. Returns one row per
    key with `matchup_def`, `matchup_def_2`, `matchup_n_rows`,
    `double_assignment` and `matchup_reason` (null when covered).
    """
    m = matchups[["chanceId", "offPlayerId", "defPlayerId", "startFrame", "endFrame"]]
    j = queries.merge(m, on=["chanceId", "offPlayerId"], how="left")
    cov = j[(j["startFrame"] <= j["frame"]) & (j["endFrame"] >= j["frame"])]
    cov = cov.sort_values(["key", "startFrame"], ascending=[True, False])
    first = cov.drop_duplicates("key", keep="first").set_index("key")["defPlayerId"]
    second = cov.groupby("key")["defPlayerId"].nth(1)
    second = pd.Series(second.to_numpy(), index=cov.loc[second.index, "key"]) if len(second) else pd.Series(dtype=float)
    n_rows = cov.groupby("key").size()

    out = queries[["key"]].copy()
    out["matchup_def"] = out["key"].map(first)
    out["matchup_def_2"] = out["key"].map(second)
    out["matchup_n_rows"] = out["key"].map(n_rows).fillna(0).astype(int)
    out["double_assignment"] = out["matchup_n_rows"] > 1

    has_row = j.groupby("key")["startFrame"].apply(lambda s: s.notna().any())
    before = j[j["endFrame"] < j["frame"]].groupby("key").size()
    after = j[j["startFrame"] > j["frame"]].groupby("key").size()
    fc = queries["chanceId"].map(chances.set_index("id")["frontcourtFrame"])
    reason = pd.Series(pd.NA, index=queries.index, dtype="object")
    uncovered = out["matchup_def"].isna()
    k = queries["key"]
    is_back = uncovered & fc.notna() & (queries["frame"] < fc)
    reason[is_back] = "backcourt"
    rest = uncovered & ~is_back
    no_row = rest & ~k.map(has_row).fillna(False).astype(bool)
    reason[no_row] = "no_row"
    rest = rest & ~no_row
    b = k.map(before).fillna(0) > 0
    a = k.map(after).fillna(0) > 0
    reason[rest & b & a] = "gap"
    reason[rest & b & ~a] = "ended"
    reason[rest & ~b & a] = "not_started"
    out["matchup_reason"] = reason
    return out


def _player_value(pos: pd.DataFrame, who: pd.Series, col: str) -> pd.Series:
    """Value of `col` for player `who` (indexed by shot_id) at each moment, wide by moment."""
    q = pos.merge(who.rename("target").reset_index(), on="shot_id")
    q = q[q["playerId"] == q["target"]]
    return q.set_index(["shot_id", "moment"])[col]


def build_geometry(
    shots: pd.DataFrame, windows: pd.DataFrame, matchups: pd.DataFrame, chances: pd.DataFrame
) -> pd.DataFrame:
    """One row per shot with defender geometry at pass release, catch and shot release.

    `shots` is the output of `chains.build_chains` joined with `leftHoop` and
    `defTeamId` (both present when built from `shots.build_shot_table`).
    """
    moments = moment_frames(shots)
    pos = positions_at(moments, windows, shots)
    players = pos[pos["playerId"].notna()]

    # shooter and defenders at each moment
    me = players[players["playerId"] == players["shooterId"]][["shot_id", "moment", "x", "y", "isDetected"]]
    me = me.rename(columns={"x": "sx", "y": "sy", "isDetected": "shooter_det"})
    de = players[players["teamId"] == players["defTeamId"]].merge(me, on=["shot_id", "moment"])
    de["dist"] = np.hypot(de["x"] - de["sx"], de["y"] - de["sy"])
    de = de.sort_values(["shot_id", "moment", "dist"])
    de["rank"] = de.groupby(["shot_id", "moment"]).cumcount()

    out = shots[["id"]].rename(columns={"id": "shot_id"}).set_index("shot_id")
    for m, col in MOMENTS.items():
        out[f"{m}_frame"] = shots.set_index("id")[col]
        s = me[me["moment"] == m].set_index("shot_id")
        out[f"{m}_shooter_x"], out[f"{m}_shooter_y"] = s["sx"], s["sy"]
        out[f"{m}_shooter_det"] = s["shooter_det"]
        for rank, name in ((0, "closest"), (1, "second")):
            d = de[(de["moment"] == m) & (de["rank"] == rank)].set_index("shot_id")
            out[f"{m}_{name}_def"] = d["playerId"]
            out[f"{m}_{name}_dist"] = d["dist"]
            out[f"{m}_{name}_det"] = d["isDetected"]

        q = shots[["id", "chanceId", "shooterId", col]].dropna(subset=[col])
        q = q.rename(columns={"id": "key", "shooterId": "offPlayerId", col: "frame"})
        q["frame"] = q["frame"].astype(int)
        mu = lookup_matchups(q.reset_index(drop=True), matchups, chances).set_index("key")
        for c in ("matchup_def", "matchup_def_2", "double_assignment", "matchup_reason", "matchup_n_rows"):
            out[f"{m}_{c}"] = mu[c]
        tgt = mu["matchup_def"].dropna()
        dm = de[de["moment"] == m].merge(tgt.rename("t").reset_index().rename(columns={"key": "shot_id"}), on="shot_id")
        dm = dm[dm["playerId"] == dm["t"]].set_index("shot_id")
        out[f"{m}_matchup_dist"] = dm["dist"]
        out[f"{m}_matchup_det"] = dm["isDetected"]

    out["rotation"] = np.where(
        out["pass_closest_def"].notna() & out["rel_closest_def"].notna(),
        out["pass_closest_def"] != out["rel_closest_def"],
        np.nan,
    )
    out["matchup_changed"] = np.where(
        out["pass_matchup_def"].notna() & out["rel_matchup_def"].notna(),
        out["pass_matchup_def"] != out["rel_matchup_def"],
        np.nan,
    )

    # recovery defender
    has_pass = out["pass_frame"].notna()
    rec = out["pass_matchup_def"].where(has_pass)
    src = pd.Series(np.where(rec.notna(), "pass", None), index=out.index, dtype="object")
    for m in ("catch", "rel"):
        fill = rec.isna() & has_pass & out[f"{m}_matchup_def"].notna()
        rec[fill] = out.loc[fill, f"{m}_matchup_def"]
        src[fill] = m
    out["rec_def"], out["rec_def_source"] = rec, src
    rd = rec.dropna()
    dr = de.merge(rd.rename("t").reset_index(), on="shot_id")
    dr = dr[dr["playerId"] == dr["t"]]
    for m in MOMENTS:
        d = dr[dr["moment"] == m].set_index("shot_id")
        out[f"rec_dist_{m}"] = d["dist"]
        out[f"rec_speed_{m}"] = d["speed"]
        out[f"rec_det_{m}"] = d["isDetected"]
    dp = dr[dr["moment"] == "pass"].set_index("shot_id")
    ball = pos[(pos["side"] == "ball")]
    bp = ball[ball["moment"] == "pass"].set_index("shot_id")
    bc = ball[ball["moment"] == "catch"].set_index("shot_id")
    out["rec_dist_to_ball_pass"] = np.hypot(dp["x"] - bp["x"].reindex(dp.index), dp["y"] - bp["y"].reindex(dp.index)).reindex(out.index)
    rik = pd.Series(in_key(dp["x"], dp["y"]), index=dp.index)
    out["rec_in_key_pass"] = rik.reindex(out.index)
    out["rec_contested"] = np.where(rec.notna() & out["rel_closest_def"].notna(), rec == out["rel_closest_def"], np.nan)

    # path length of the recovery defender from pass release to shot release
    w = windows[windows["playerId"].notna()][["shot_id", "frameIdx", "playerId", "x", "y"]]
    span = out.loc[rd.index, ["pass_frame", "rel_frame"]].assign(t=rd).reset_index()
    wp = w.merge(span, on="shot_id")
    wp = wp[(wp["playerId"] == wp["t"]) & (wp["frameIdx"] >= wp["pass_frame"]) & (wp["frameIdx"] <= wp["rel_frame"])]
    wp = wp.sort_values(["shot_id", "frameIdx"])
    step = np.hypot(wp.groupby("shot_id")["x"].diff(), wp.groupby("shot_id")["y"].diff())
    out["rec_path_ft"] = step.groupby(wp["shot_id"]).sum().reindex(out.index)
    out.loc[rec.notna() & out["rec_path_ft"].isna(), "rec_path_ft"] = 0.0

    # ball and pass
    S = shots.set_index("id")
    out["ball_flight"] = S["ball_flight"]
    pl, rl = S["last_pass_passer_loc"], S["last_pass_receiver_loc"]
    ok = pl.map(lambda v: isinstance(v, list | np.ndarray) and len(v) >= 2) & rl.map(lambda v: isinstance(v, list | np.ndarray) and len(v) >= 2)
    out["pass_length_events"] = pd.Series(
        [float(np.hypot(a[0] - b[0], a[1] - b[1])) for a, b in zip(pl[ok], rl[ok])], index=pl[ok].index
    ).reindex(out.index)
    out["pass_passer_x"] = pd.Series([float(a[0]) for a in pl[ok]], index=pl[ok].index).reindex(out.index)
    out["ball_x_pass"] = bp["x"]
    out["ball_det_pass"] = bp["isDetected"]
    out["ball_travel"] = np.hypot(bc["x"] - bp["x"].reindex(bc.index), bc["y"] - bp["y"].reindex(bc.index)).reindex(out.index)
    fc = S["chanceId"].map(chances.set_index("id")["frontcourtFrame"])
    out["pass_in_frontcourt"] = np.where(out["pass_frame"].notna(), (out["pass_frame"] >= fc) | fc.isna(), np.nan)

    for c in ("rotation", "matchup_changed", "rec_contested", "pass_in_frontcourt"):
        out[c] = out[c].map({1.0: True, 0.0: False}).astype("boolean")
    for c in [c for c in out.columns if c.endswith("_det") or c.startswith("rec_det_") or c in ("ball_det_pass", "rec_in_key_pass")] + [f"{m}_double_assignment" for m in MOMENTS]:
        out[c] = out[c].astype("boolean")
    return out.reset_index()
