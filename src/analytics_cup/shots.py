"""Shot-level derived columns and links from a shot to its context events.

Every rule here is an interpretation of the data dictionary, not a documented
join. The audit report states which rule produced which count.
"""

from __future__ import annotations

import pandas as pd

# Provisional map from the 14 event-level `region` strings to the aggregate
# zone vocabulary in docs/aggregates_columns.md. Not documented by SkillCorner.
REGION_TO_ZONE: dict[str, str] = {
    "ra": "restricted_area",
    "key": "paint_non_ra",
    "left wing two": "mid_range",
    "right wing two": "mid_range",
    "middle two": "mid_range",
    "left corner two": "mid_range",
    "right corner two": "mid_range",
    "left corner three": "corner_3",
    "right corner three": "corner_3",
    "left wing three": "wing_3",
    "right wing three": "wing_3",
    "middle three": "top_3",
    "backcourt": "backcourt_far",
    "far": "backcourt_far",
}

SHOT_OUTCOME_CODES = {"FGM", "FGM3", "FGX", "FGX3", "BLK"}


def add_fga_flag(shots: pd.DataFrame) -> pd.DataFrame:
    """Add `is_fga`: FIBA field goal attempt convention.

    A shot missed while the shooter was fouled is a free throw trip, not an
    attempt. A fouled make (and-one) is an attempt.
    """
    out = shots.copy()
    out["fouled_miss"] = out["fouled"] & ~out["outcome"]
    out["fouled_make"] = out["fouled"] & out["outcome"]
    out["is_fga"] = ~out["fouled_miss"]
    return out


def attach_chance_flags(shots: pd.DataFrame, chances: pd.DataFrame) -> pd.DataFrame:
    """Join `qualityIndex`, `usable` and `transition` from the parent chance."""
    cols = ["id", "qualityIndex", "usable", "transition", "startType", "outcome"]
    ch = chances[cols].rename(
        columns={
            "id": "chanceId",
            "usable": "chance_usable",
            "qualityIndex": "chance_quality",
            "transition": "chance_transition",
            "startType": "chance_start_type",
            "outcome": "chance_outcome",
        }
    )
    return shots.merge(ch, on="chanceId", how="left", validate="many_to_one")


def add_zone(shots: pd.DataFrame) -> pd.DataFrame:
    """Add `zone` from `region` using the provisional REGION_TO_ZONE map."""
    out = shots.copy()
    out["zone"] = out["region"].map(REGION_TO_ZONE)
    return out


def add_sample_flags(shots: pd.DataFrame) -> pd.DataFrame:
    """Add the two usable-sample definitions used throughout the audit.

    `usable_a`: field goal attempt in a chance flagged usable by SkillCorner.
    `usable_b` (headline): `usable_a`, not a heave, not from backcourt or far,
    with a non-null closest defender distance.
    """
    out = shots.copy()
    out["usable_a"] = out["is_fga"] & out["chance_usable"].fillna(False).astype(bool)
    out["usable_b"] = (
        out["usable_a"]
        & out["shotType"].ne("heave")
        & ~out["region"].isin(["backcourt", "far"])
        & out["closestDefDist"].notna()
    )
    return out


def attach_touch_context(shots: pd.DataFrame, touches: pd.DataFrame) -> pd.DataFrame:
    """Join the shooter's touch (defender id, defender location, duration, dribbles)."""
    cols = ["id", "defenderId", "closestDefLoc", "endClosestDefLoc", "touchTime", "numDribbles"]
    t = touches[cols].rename(
        columns={
            "id": "touchId",
            "defenderId": "touch_defenderId",
            "closestDefLoc": "touch_closestDefLoc",
            "endClosestDefLoc": "touch_endClosestDefLoc",
            "touchTime": "touch_time",
            "numDribbles": "touch_numDribbles",
        }
    )
    out = shots.merge(t, on="touchId", how="left", validate="many_to_one")
    out["touch_found"] = out["touchId"].notna() & out["touch_time"].notna()
    return out


def link_closeouts(shots: pd.DataFrame, closeouts: pd.DataFrame) -> pd.DataFrame:
    """Link each shot to a closeout by two routes and record whether they agree.

    Route T: same `touchId` (the closeout is on the catch the shot came from).
    Route C: same chance, closeout ball handler is the shooter, and the
    closeout starts at or before the shot release; the latest one wins.
    """
    out = shots.copy()

    by_touch = closeouts.dropna(subset=["touchId"]).drop_duplicates("touchId")
    t = by_touch[["touchId", "id", "bhrAction", "direct"]].rename(
        columns={"id": "closeout_id_touch", "bhrAction": "closeout_bhrAction", "direct": "closeout_direct"}
    )
    out = out.merge(t, on="touchId", how="left", validate="many_to_one")

    c = closeouts[["id", "chanceId", "ballhandlerId", "startFrame"]].rename(
        columns={"id": "closeout_id_chance", "ballhandlerId": "shooterId", "startFrame": "closeout_startFrame"}
    )
    cand = out[["id", "chanceId", "shooterId", "startFrame"]].merge(
        c, on=["chanceId", "shooterId"], how="inner"
    )
    cand = cand[cand["closeout_startFrame"] <= cand["startFrame"]]
    cand = cand.sort_values("closeout_startFrame").drop_duplicates("id", keep="last")
    out = out.merge(cand[["id", "closeout_id_chance"]], on="id", how="left", validate="one_to_one")

    out["has_closeout_touch"] = out["closeout_id_touch"].notna()
    out["has_closeout_chance"] = out["closeout_id_chance"].notna()
    out["has_closeout"] = out["has_closeout_touch"] | out["has_closeout_chance"]
    return out


def _link_action(
    shots: pd.DataFrame,
    actions: pd.DataFrame,
    name: str,
    frame_col: str,
    actor_cols: list[str],
) -> pd.DataFrame:
    """Add three link flags for one action table (pick, handoff, drive).

    `<name>_touch`: the action carries the shot's `touchId`.
    `<name>_actor`: same chance, action before release, shooter is one of the
    actors listed in `actor_cols`.
    `<name>_chance`: same chance, action before release, any actor.
    `<name>_direct`: the linked action (actor route) has `direct == True`.
    """
    out = shots.copy()
    a = actions.copy()

    touch_ids = set(a["touchId"].dropna())
    out[f"{name}_touch"] = out["touchId"].isin(touch_ids)

    keep = ["id", "chanceId", frame_col, "direct", *actor_cols]
    a = a[keep].rename(columns={"id": "action_id", frame_col: "action_frame"})
    cand = out[["id", "chanceId", "shooterId", "startFrame"]].merge(a, on="chanceId", how="inner")
    cand = cand[cand["action_frame"] <= cand["startFrame"]]

    chance_ids = set(cand["id"])
    out[f"{name}_chance"] = out["id"].isin(chance_ids)

    is_actor = pd.Series(False, index=cand.index)
    for col in actor_cols:
        is_actor |= cand[col].eq(cand["shooterId"])
    actor = cand[is_actor].sort_values("action_frame").drop_duplicates("id", keep="last")
    out[f"{name}_actor"] = out["id"].isin(set(actor["id"]))
    direct_ids = set(actor.loc[actor["direct"].astype(bool), "id"])
    out[f"{name}_direct"] = out["id"].isin(direct_ids)
    out = out.merge(
        actor[["id", "action_id"]].rename(columns={"action_id": f"{name}_id"}),
        on="id",
        how="left",
        validate="one_to_one",
    )
    return out


def link_preceding_actions(
    shots: pd.DataFrame,
    picks: pd.DataFrame,
    handoffs: pd.DataFrame,
    drives: pd.DataFrame,
) -> pd.DataFrame:
    """Link shots to picks, handoffs and drives in the same chance before release."""
    out = _link_action(shots, picks, "pick", "frame", ["ballhandlerId", "screenerId"])
    out = _link_action(out, handoffs, "handoff", "frame", ["receiverId", "setterId"])
    out = _link_action(out, drives, "drive", "startFrame", ["ballhandlerId"])
    return out


def attach_pick_coverage(shots: pd.DataFrame, picks: pd.DataFrame) -> pd.DataFrame:
    """Join coverage on the linked pick (actor route) and the shooter's role in it."""
    p = picks[["id", "bhrDefType", "scrDefType", "locationType", "ballhandlerId", "screenerId"]].rename(
        columns={"id": "pick_id"}
    )
    out = shots.merge(p, on="pick_id", how="left", validate="many_to_one")
    role = pd.Series(pd.NA, index=out.index, dtype="object")
    role[out["ballhandlerId"].eq(out["shooterId"])] = "handler"
    role[out["screenerId"].eq(out["shooterId"])] = "screener"
    out["pick_role"] = role
    return out.drop(columns=["ballhandlerId", "screenerId"])


def build_shot_table(ev: dict[str, pd.DataFrame], aliases: pd.DataFrame | None = None) -> pd.DataFrame:
    """Shots with every derived column the audits use, from the loaded event tables.

    Adds FGA and sample flags, chance quality, provisional zone, touch context,
    closeout and preceding-action links, pick coverage, canonical player ids and
    the possession's `leftHoop`. `aliases` is the player id map; the data
    repo's `player_id_aliases.csv` when not given.
    """
    from analytics_cup import io

    s = add_fga_flag(ev["shots"])
    s = attach_chance_flags(s, ev["chances"])
    s = add_zone(s)
    s = add_sample_flags(s)
    s = attach_touch_context(s, ev["touches"])
    s = link_closeouts(s, ev["closeouts"])
    s = link_preceding_actions(s, ev["picks"], ev["handoffs"], ev["drives"])
    s = attach_pick_coverage(s, ev["picks"])
    aliases = io.load_player_aliases() if aliases is None else aliases
    s["shooter_canon"] = io.canonical_player_id(s["shooterId"], aliases)
    s["closest_def_canon"] = io.canonical_player_id(s["closestDefId"], aliases)
    hoop = ev["possessions"][["id", "leftHoop"]].rename(columns={"id": "possessionId"})
    return s.merge(hoop, on="possessionId", how="left", validate="many_to_one")
