"""Unit, source and meaning of every column in the six tables the command line writes.

`TABLES` maps each table name (the CSV file name without `.csv`, in the order of
`cli.TABLES`) to a `Table`: its grain, the API function that returns it and an
ordered mapping from column name to `Column`. The order is the order of the
columns in the CSV. docs/output_columns.md is generated from this module by
scripts/write_output_columns.py, which checks it against a run of the pipeline;
tests/test_columns.py checks that the pipeline writes exactly these columns.

Units: distances in feet, times in seconds, frames at 25 per second on the
video clock of the tracking file, areas in square feet, speeds in feet per
second. "Offense frame": court coordinates rotated so that the attacked hoop
is at negative x, hoop center at (-40.76, 0) ft (`tracking.to_offense_frame`).
"Court frame": SkillCorner's coordinates as delivered (origin at court center,
x from left to right of the broadcast camera).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

NO_UNIT = "-"


@dataclass(frozen=True)
class Column:
    """One column: its unit (`NO_UNIT` when it has none), where it comes from and what it holds."""

    unit: str
    source: str
    meaning: str


@dataclass(frozen=True)
class Table:
    """One output table: one row per `grain`, returned by `function`, with `columns` in CSV order."""

    grain: str
    function: str
    columns: dict[str, Column]


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------
SC_SHOTS = "SkillCorner `shots`, unchanged"


def _sc(table: str, field: str, key: str) -> str:
    return f"SkillCorner `{table}.{field}`, joined on `{key}`"


SHOTS_PY = "events, `shots.py`"
CHAINS_PY = "events, `chains.py`"
GEOMETRY_PY = "tracking, `geometry.py`"
CONTEST_PY = "tracking, `contest.py`"
SHAPE_PY = "tracking, `shape.py`"
POINTS_PY = "value model, `points.py`"
VALUE_PY = "value model, `value.py`"

MOMENT_NAMES = {"pass": "the release of the last pass to the shooter", "catch": "the catch of that pass", "rel": "the shot release"}


# ---------------------------------------------------------------------------
# chains
# ---------------------------------------------------------------------------
def _chains() -> dict[str, Column]:
    c: dict[str, Column] = {}

    def sc(name: str, unit: str, meaning: str) -> None:
        c[name] = Column(unit, SC_SHOTS, meaning)

    sc("id", NO_UNIT, "Shot id.")
    sc("gameId", NO_UNIT, "Game id.")
    sc("season", NO_UNIT, "Season, for example 2025-2026.")
    sc("period", NO_UNIT, "Period, from 1.")
    sc("chanceId", NO_UNIT, "Id of the scoring chance the shot ends.")
    sc("possessionId", NO_UNIT, "Id of the possession.")
    sc("startFrame", "frame", "Frame of the release.")
    sc("startWallClock", "ms", "Release time from the start of the video.")
    sc("startGameClock", "s", "Game clock at the release.")
    sc("endFrame", "frame", "Frame of the end of the shot.")
    sc("endWallClock", "ms", "End of the shot from the start of the video.")
    sc("endGameClock", "s", "Game clock at the end of the shot.")
    sc("location", "ft, court frame", "Shooter position [x, y] at the release.")
    sc("region", NO_UNIT, "Court region at the release (14 values, for example ra, key, left corner three).")
    sc("shotClock", "s", "Shot clock at the release; empty when not available.")
    sc("shooterId", NO_UNIT, "Shooter's player id.")
    sc("offTeamId", NO_UNIT, "Offensive team id.")
    sc("defTeamId", NO_UNIT, "Defensive team id.")
    sc("three", NO_UNIT, "True for a three-point attempt.")
    sc("outcome", NO_UNIT, "True when the shot was made.")
    sc("fouled", NO_UNIT, "True when the shooter was fouled on the shot.")
    sc("foulId", NO_UNIT, "Id of the foul on the shot, if any.")
    sc("assisted", NO_UNIT, "True when the shot was assisted.")
    sc("assistOpp", NO_UNIT, "True when assisted or taken less than 3 s after receiving a pass.")
    sc("passerId", NO_UNIT, "Player id of the passer to the shooter; empty when no pass.")
    sc("blocked", NO_UNIT, "True when the shot was blocked.")
    sc("blockerId", NO_UNIT, "Player id of the blocker.")
    sc("distance", "ft", "Shooter to hoop at the release.")
    sc("dribblesBefore", "count", "Dribbles before the shot; empty without a touch.")
    sc("shotType", NO_UNIT, "jumper, floater, layup, post or heave.")
    sc("complexShotType", NO_UNIT, "Detailed shot type (for example catchAndShoot, dribblePullUp, stepback, dunk, tip).")
    sc("catchAndShoot", NO_UNIT, "True when releaseTime is at most 1.5 s or complexShotType is catchAndShoot.")
    sc("shotQuality", "0 to 100", "SkillCorner's shot quality score; carried for comparison, never used as an input.")
    sc("createdFromPaint", NO_UNIT, "True when the shot comes directly from a touch, drive or pass in the paint.")
    sc("contested", NO_UNIT, "True when contestLevel is average, plus or blocked.")
    sc("contestLevel", NO_UNIT, "open, light, average, plus or blocked; blocked is set by the outcome.")
    sc("releaseTime", "s", "Start of the touch to the release; empty without a touch.")
    sc("closestDefDist", "ft", "SkillCorner's shooter to closest defender distance at the release.")
    sc("closestDefId", NO_UNIT, "SkillCorner's closest defender at the release.")
    sc("touchId", NO_UNIT, "Id of the touch the shot was taken from; empty on some tips and putbacks.")

    c["fouled_miss"] = Column(NO_UNIT, f"{SHOTS_PY}, `add_fga_flag`", "fouled and not outcome: a free-throw trip, not a field goal attempt.")
    c["fouled_make"] = Column(NO_UNIT, f"{SHOTS_PY}, `add_fga_flag`", "fouled and outcome: an and-one, counted as an attempt.")
    c["is_fga"] = Column(NO_UNIT, f"{SHOTS_PY}, `add_fga_flag`", "Field goal attempt: not fouled_miss.")
    c["chance_quality"] = Column("0 to 5", _sc("chances", "qualityIndex", "chanceId"), "SkillCorner's quality index of the chance.")
    c["chance_usable"] = Column(NO_UNIT, _sc("chances", "usable", "chanceId"), "True when chance_quality is at least 3.")
    c["chance_transition"] = Column(NO_UNIT, _sc("chances", "transition", "chanceId"), "True for a transition chance (missing read as False); transition shots are left out of the value sample.")
    c["chance_start_type"] = Column(NO_UNIT, _sc("chances", "startType", "chanceId"), "Event that starts the chance (for example FGDRB, FGORB, DEFOB, FTM, TO).")
    c["chance_outcome"] = Column(NO_UNIT, _sc("chances", "outcome", "chanceId"), "Event that ends the chance (for example FGM, FGX3, TO).")
    c["zone"] = Column(NO_UNIT, f"{SHOTS_PY}, `REGION_TO_ZONE`", "Season-aggregate zone of the region (restricted_area, paint_non_ra, mid_range, corner_3, wing_3, top_3, backcourt_far); a provisional map, not documented by SkillCorner.")
    c["usable_a"] = Column(NO_UNIT, f"{SHOTS_PY}, `add_sample_flags`", "Field goal attempt in a usable chance.")
    c["usable_b"] = Column(NO_UNIT, f"{SHOTS_PY}, `add_sample_flags`", "usable_a, not a heave, not from backcourt or far, closestDefDist present: the usable attempts. False rows are fouled misses.")
    c["touch_defenderId"] = Column(NO_UNIT, _sc("touches", "defenderId", "touchId"), "Defender assigned to the shooter on the shot's touch.")
    c["touch_closestDefLoc"] = Column("ft, court frame", _sc("touches", "closestDefLoc", "touchId"), "That defender's position [x, y] at the start of the touch.")
    c["touch_endClosestDefLoc"] = Column("ft, court frame", _sc("touches", "endClosestDefLoc", "touchId"), "That defender's position [x, y] at the end of the touch.")
    c["touch_time"] = Column("s", _sc("touches", "touchTime", "touchId"), "Duration of the touch.")
    c["touch_numDribbles"] = Column("count", _sc("touches", "numDribbles", "touchId"), "Dribbles during the touch.")
    c["touch_found"] = Column(NO_UNIT, f"{SHOTS_PY}, `attach_touch_context`", "True when the shot has a touchId and the touch was found.")
    c["closeout_id_touch"] = Column(NO_UNIT, _sc("closeouts", "id", "touchId"), "Closeout on the touch the shot came from.")
    c["closeout_bhrAction"] = Column(NO_UNIT, _sc("closeouts", "bhrAction", "touchId"), "Ball handler's action after that closeout: shot, drive, pass or other.")
    c["closeout_direct"] = Column(NO_UNIT, _sc("closeouts", "direct", "touchId"), "SkillCorner's direct flag of that closeout.")
    c["closeout_id_chance"] = Column(NO_UNIT, f"{SHOTS_PY}, `link_closeouts`", "Latest closeout in the chance on the shooter as ball handler starting at or before the release.")
    c["has_closeout_touch"] = Column(NO_UNIT, f"{SHOTS_PY}, `link_closeouts`", "closeout_id_touch present.")
    c["has_closeout_chance"] = Column(NO_UNIT, f"{SHOTS_PY}, `link_closeouts`", "closeout_id_chance present.")
    c["has_closeout"] = Column(NO_UNIT, f"{SHOTS_PY}, `link_closeouts`", "Either link present.")
    for name, actors in (("pick", "ball handler or screener"), ("handoff", "receiver or setter"), ("drive", "ball handler")):
        src = f"{SHOTS_PY}, `link_preceding_actions`"
        c[f"{name}_touch"] = Column(NO_UNIT, src, f"A {name} carries the shot's touchId.")
        c[f"{name}_chance"] = Column(NO_UNIT, src, f"A {name} in the same chance at or before the release.")
        c[f"{name}_actor"] = Column(NO_UNIT, src, f"Such a {name} with the shooter as {actors}.")
        c[f"{name}_direct"] = Column(NO_UNIT, src, f"The latest such {name} with the shooter as an actor has SkillCorner's direct flag.")
        c[f"{name}_id"] = Column(NO_UNIT, src, f"Id of the latest {name} with the shooter as an actor.")
    c["bhrDefType"] = Column(NO_UNIT, _sc("picks", "bhrDefType", "pick_id"), "Coverage on the ball handler of the pick in pick_id (none, ice, switch, over, blitz, under).")
    c["scrDefType"] = Column(NO_UNIT, _sc("picks", "scrDefType", "pick_id"), "Coverage on the screener of that pick (none, ice, soft, switch, blitz, show).")
    c["locationType"] = Column(NO_UNIT, _sc("picks", "locationType", "pick_id"), "Location of that pick: wing, middle or stepUp.")
    c["pick_role"] = Column(NO_UNIT, f"{SHOTS_PY}, `attach_pick_coverage`", "Shooter's role in that pick: handler or screener.")
    c["shooter_canon"] = Column(NO_UNIT, f"{SHOTS_PY}, `build_shot_table`", "Shooter id after the alias map. The API's `label_chains` applies no aliases, so it equals shooterId here; `shot_values` applies the map carried by the shooter rates.")
    c["closest_def_canon"] = Column(NO_UNIT, f"{SHOTS_PY}, `build_shot_table`", "closestDefId after the alias map (equal to closestDefId here, as above).")
    c["leftHoop"] = Column(NO_UNIT, _sc("possessions", "leftHoop", "possessionId"), "True when the offense attacks the left broadcast hoop; sets the rotation to the offense frame.")

    c["chain_full"] = Column(NO_UNIT, f"{CHAINS_PY}, `build_chains`", "Tracked actions in the chance before the release, in frame order: P pick, H handoff, S off-ball screen, D drive, I isolation, O post, joined by '-'; empty when none.")
    c["chain_len"] = Column("count", f"{CHAINS_PY}, `build_chains`", "Number of actions in chain_full.")
    c["shooter_role"] = Column(NO_UNIT, f"{CHAINS_PY}, `build_chains`", "Shooter's slot in the last action the shooter was part of (handler, screener, receiver, setter, cutter, driver, iso, post), or third when in none.")
    c["pick_bhr_def"] = Column(NO_UNIT, f"{CHAINS_PY}, `build_chains`", "bhrDefType of the last pick in the chain (any actors).")
    c["pick_scr_def"] = Column(NO_UNIT, f"{CHAINS_PY}, `build_chains`", "scrDefType of the last pick in the chain.")
    c["coverage_group"] = Column(NO_UNIT, f"{CHAINS_PY}, `coverage_group`", "Coverage of the last pick: over-show, over-soft, under (show and soft), switch, or excluded (ice, blitz and other pairs); empty when the chain has no pick.")
    c["handoff_cov_receiver"] = Column(NO_UNIT, f"{CHAINS_PY}, `build_chains`", "receiverDefType of the last handoff in the chain.")
    c["handoff_cov_setter"] = Column(NO_UNIT, f"{CHAINS_PY}, `build_chains`", "setterDefType of the last handoff in the chain.")
    c["last_pass_id"] = Column(NO_UNIT, f"{CHAINS_PY}, `_last_pass`", "Last completed pass to the shooter in the chance received at or before the release (SkillCorner `passes.id`).")
    c["last_pass_frame"] = Column("frame", f"{CHAINS_PY}, `_last_pass`", "Release of that pass (`passes.startFrame`).")
    c["last_pass_catch_frame"] = Column("frame", f"{CHAINS_PY}, `_last_pass`", "Catch of that pass (`passes.endFrame`); empty for shots without a pass. On many handoffs this is the exchange itself.")
    c["last_pass_passer"] = Column(NO_UNIT, f"{CHAINS_PY}, `_last_pass`", "Passer of that pass.")
    c["last_pass_passer_loc"] = Column("ft, court frame", f"{CHAINS_PY}, `_last_pass`", "Passer position [x, y] at the pass release (`passes.passerLoc`).")
    c["last_pass_receiver_loc"] = Column("ft, court frame", f"{CHAINS_PY}, `_last_pass`", "Shooter position [x, y] at the pass release (`passes.receiverLoc`).")
    c["hold_time"] = Column("s", f"{CHAINS_PY}, `_last_pass`", "Catch to release.")
    c["ball_flight"] = Column("s", f"{CHAINS_PY}, `_last_pass`", "Pass release to catch.")
    c["chain"] = Column(NO_UNIT, f"{CHAINS_PY}, `build_chains`", "Fine chain label (16 values; rules in the `chains` docstring).")
    c["chain_coarse"] = Column(NO_UNIT, f"{CHAINS_PY}, `COARSE`", "Chain label used for analysis: pick, drive, drive_kick, drive_pop, pick_kick, handoff, offball, iso_post, pass_other, none_orb, none_set.")
    c["family"] = Column(NO_UNIT, f"{CHAINS_PY}, `shot_family`", "Shot family from region: rim (ra), paint (key), mid (other twos) or three.")
    c["closeout_id"] = Column(NO_UNIT, f"{CHAINS_PY}, `build_chains`", "closeout_id_touch, carried under a shorter name.")
    return c


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------
def _geometry() -> dict[str, Column]:
    c: dict[str, Column] = {"shot_id": Column(NO_UNIT, GEOMETRY_PY, "Shot id (chains.id).")}
    src = f"{GEOMETRY_PY}, `build_geometry`"
    for m, when in MOMENT_NAMES.items():
        empty = "" if m == "rel" else " Empty without a pass."
        c[f"{m}_frame"] = Column("frame", src, f"Frame of {when}.{empty}")
        c[f"{m}_shooter_x"] = Column("ft, offense frame", src, f"Shooter x at {when}.")
        c[f"{m}_shooter_y"] = Column("ft, offense frame", src, f"Shooter y at {when}.")
        c[f"{m}_shooter_det"] = Column(NO_UNIT, src, f"Shooter detected (not extrapolated) at {when}.")
        for rank, label in (("closest", "Nearest"), ("second", "Second nearest")):
            c[f"{m}_{rank}_def"] = Column(NO_UNIT, src, f"{label} defender to the shooter at {when} (player id).")
            c[f"{m}_{rank}_dist"] = Column("ft", src, "Distance from the shooter to that defender.")
            c[f"{m}_{rank}_det"] = Column(NO_UNIT, src, "That defender detected.")
        c[f"{m}_matchup_def"] = Column(NO_UNIT, f"{src}, SkillCorner `matchups`", f"Shooter's assigned defender at {when}: the covering matchup interval with the latest start.")
        c[f"{m}_matchup_def_2"] = Column(NO_UNIT, f"{src}, SkillCorner `matchups`", "The other covering defender when two intervals cover the frame.")
        c[f"{m}_double_assignment"] = Column(NO_UNIT, src, "More than one matchup interval covers the frame.")
        c[f"{m}_matchup_reason"] = Column(NO_UNIT, src, "Why no matchup was found: backcourt, no_row, not_started, ended or gap; empty when found.")
        c[f"{m}_matchup_n_rows"] = Column("count", src, "Matchup intervals covering the frame.")
        c[f"{m}_matchup_dist"] = Column("ft", src, "Distance from the shooter to the assigned defender.")
        c[f"{m}_matchup_det"] = Column(NO_UNIT, src, "Assigned defender detected.")
    c["rotation"] = Column(NO_UNIT, src, "Nearest defender at the release differs from the nearest at the pass release.")
    c["matchup_changed"] = Column(NO_UNIT, src, "Assigned defender at the release differs from the one at the pass release.")
    c["rec_def"] = Column(NO_UNIT, src, "Recovery defender: the shooter's assigned defender at the pass release, else at the catch, else at the release (player id).")
    c["rec_def_source"] = Column(NO_UNIT, src, "Moment rec_def was taken from: pass, catch or rel.")
    for m, when in MOMENT_NAMES.items():
        c[f"rec_dist_{m}"] = Column("ft", src, f"Recovery defender to the shooter at {when}.")
        c[f"rec_speed_{m}"] = Column("ft/s", f"{src}, tracking `speed`", f"Recovery defender's speed as delivered by SkillCorner at {when} (not smoothed).")
        c[f"rec_det_{m}"] = Column(NO_UNIT, src, f"Recovery defender detected at {when}.")
    c["rec_dist_to_ball_pass"] = Column("ft", src, "Recovery defender to the ball at the pass release.")
    c["rec_in_key_pass"] = Column(NO_UNIT, src, "Recovery defender inside the FIBA key at the pass release (`geometry.in_key`).")
    c["rec_contested"] = Column(NO_UNIT, src, "Recovery defender is the nearest defender at the release.")
    c["rec_path_ft"] = Column("ft", src, "Recovery defender's path length from the pass release to the release.")
    c["ball_flight"] = Column("s", f"{src}, from chains", "Pass release to catch (chains.ball_flight).")
    c["pass_length_events"] = Column("ft", f"{src}, SkillCorner `passes`", "Distance between passerLoc and receiverLoc of the last pass.")
    c["pass_passer_x"] = Column("ft, court frame", f"{src}, SkillCorner `passes`", "Passer x at the pass release, as delivered (not rotated).")
    c["ball_x_pass"] = Column("ft, offense frame", src, "Ball x at the pass release.")
    c["ball_det_pass"] = Column(NO_UNIT, src, "Ball detected at the pass release.")
    c["ball_travel"] = Column("ft", src, "Ball displacement from the pass release to the catch.")
    c["pass_in_frontcourt"] = Column(NO_UNIT, f"{src}, SkillCorner `chances.frontcourtFrame`", "Pass released at or after the chance's first frame in the frontcourt (True when that frame is missing).")
    return c


# ---------------------------------------------------------------------------
# contest
# ---------------------------------------------------------------------------
def _contest() -> dict[str, Column]:
    src = f"{CONTEST_PY}, `build_contest`"
    c: dict[str, Column] = {
        "shot_id": Column(NO_UNIT, CONTEST_PY, "Shot id (chains.id)."),
        "gap_rel": Column("ft", src, "Nearest defender to the shooter at the release, from tracking. Not the same column as shot_values.closest_def_dist_sc (SkillCorner's closestDefDist); the two agree on most shots (reports/design_02_geometry.md, section 8)."),
        "closing_speed_rel": Column("ft/s", src, "Closing speed of the nearest defender at the release: minus the least-squares slope of that defender's gap over the last 0.4 s, positive when closing."),
        "closing_speed_rel_det": Column("share", src, "Share of those frames with shooter and defender both detected."),
        "has_catch": Column(NO_UNIT, src, "The shot has a last pass (and a catch frame)."),
        "hold_time": Column("s", src, "Catch to release."),
        "dead_frames_in_span": Column("count", src, "Dead tracking frames (empty player arrays) between the catch and the release."),
        "stoppage_in_span": Column(NO_UNIT, src, "Any dead frame between the catch and the release; such shots are left out of the timing analyses."),
    }
    for r in (3, 4, 5):
        primary = " The primary radius is 5 ft." if r == 5 else ""
        c[f"arrival_r{r}"] = Column("s", src, f"Catch to the first live frame with a defender within {r} ft (0 when covered at the catch); equals hold_time when censored.{primary}")
        c[f"censored_r{r}"] = Column(NO_UNIT, src, f"No defender within {r} ft from the catch to the release: released uncontested at {r} ft.")
        c[f"margin_r{r}"] = Column("s", src, f"hold_time minus arrival_r{r}: how long the contest existed before the shot; 0 when censored.")
        c[f"arrival_def_r{r}"] = Column(NO_UNIT, src, f"Defender who arrived first within {r} ft (player id).")
        c[f"arrival_is_rec_r{r}"] = Column(NO_UNIT, src, "That defender is the recovery defender (geometry.rec_def).")
        c[f"arrival_det_r{r}"] = Column("share", src, "Share of frames from the catch to the arrival (or the release when censored) with shooter and nearest defender both detected; 1 means fully detected.")
        c[f"arrival_last_r{r}"] = Column("s", src, f"Catch to the start of the final run of frames within {r} ft that contains the release (the contest that exists at the shot).")
        c[f"censored_last_r{r}"] = Column(NO_UNIT, src, f"Nearest defender beyond {r} ft at the release.")
        c[f"margin_last_r{r}"] = Column("s", src, f"hold_time minus arrival_last_r{r}.")
    c["gap_catch"] = Column("ft", src, "Nearest defender to the shooter at the catch: the catch gap.")
    c["gap_catch_det"] = Column("share", src, "1 when shooter and nearest defender are both detected at the catch, else 0.")
    c["peak_pre_catch"] = Column("ft", src, "Largest nearest-defender gap in the 2 s before the catch.")
    c["peak_time_pre_catch"] = Column("s", src, "Time of that peak relative to the catch (negative).")
    c["rise_pre_catch"] = Column("ft", src, "Gap at the catch minus the gap 2 s before it.")
    c["pre_catch_det"] = Column("share", src, "Share of the 2 s before the catch with both players detected.")
    c["closer_def"] = Column(NO_UNIT, src, "Closing defender: the first to arrive within 5 ft, or the nearest at the release when none arrives (player id).")
    c["closer_is_rec"] = Column(NO_UNIT, src, "The closing defender is the recovery defender.")
    c["closing_speed"] = Column("ft/s", src, "Closing defender's closing speed over the 0.4 s ending at the arrival (or the release), positive when closing.")
    c["closing_speed_det"] = Column("share", src, "Share of those frames with both players detected.")
    c["closer_gap_catch"] = Column("ft", src, "Closing defender's distance to the shooter at the catch.")
    c["closer_in_key_catch"] = Column(NO_UNIT, src, "Closing defender inside the FIBA key at the catch.")
    return c


# ---------------------------------------------------------------------------
# shape
# ---------------------------------------------------------------------------
def _shape() -> dict[str, Column]:
    src = f"{SHAPE_PY}, `shape_features`"
    c: dict[str, Column] = {"shot_id": Column(NO_UNIT, SHAPE_PY, "Shot id (chains.id); only usable attempts with a catch.")}
    for m, when in MOMENT_NAMES.items():
        c[f"def_hull_{m}"] = Column("sq ft", src, f"Convex hull area of the five defenders at {when} (extrapolated positions included).")
        c[f"off_hull_{m}"] = Column("sq ft", src, f"Convex hull area of the five attackers at {when}.")
        c[f"def_in_key_{m}"] = Column("count", src, f"Defenders inside the FIBA key at {when}.")
        c[f"off_in_key_{m}"] = Column("count", src, f"Attackers inside the FIBA key at {when}.")
        c[f"def_spread_{m}"] = Column("ft", src, f"Mean of the ten pairwise defender distances at {when}.")
        c[f"def_det_{m}"] = Column("share", src, f"Share of the five defenders detected at {when}.")
    c["def_hull_min"] = Column("sq ft", src, "Smallest defensive hull from 2 s before the catch to the release (the trough).")
    c["def_hull_min_t_catch"] = Column("s", src, "Time of the trough relative to the catch.")
    c["def_hull_min_t_rel"] = Column("s", src, "Time of the trough relative to the release (negative).")
    c["def_in_key_at_trough"] = Column("count", src, "Defenders in the key at the trough.")
    c["def_in_key_max"] = Column("count", src, "Most defenders in the key over the same window.")
    c["def_in_key_max_t_catch"] = Column("s", src, "First frame at that maximum, relative to the catch.")
    c["def_in_key_max_t_rel"] = Column("s", src, "First frame at that maximum, relative to the release.")
    c["def_hull_ref"] = Column("sq ft", src, "Defensive hull 2 s before the catch (the reference).")
    c["collapse"] = Column("sq ft", src, "def_hull_ref minus def_hull_min.")
    c["recovery"] = Column("sq ft", src, "Hull at the release minus def_hull_min.")
    c["recovery_fraction"] = Column("share", src, "recovery / collapse; empty when collapse is under 20 sq ft.")
    c["def_in_key_ref"] = Column("count", src, "Defenders in the key 2 s before the catch.")
    c["key_collapse"] = Column("count", src, "def_in_key_max minus def_in_key_ref.")
    c["key_recovery"] = Column("count", src, "def_in_key_max minus the count at the release.")
    c["key_recovery_fraction"] = Column("share", src, "key_recovery / key_collapse; empty when key_collapse is under one defender.")
    c["def_det_share_window"] = Column("share", src, "Mean share of the five defenders detected over the live frames of the window.")
    return c


# ---------------------------------------------------------------------------
# shot_values and chain_value
# ---------------------------------------------------------------------------
def _shot_values() -> dict[str, Column]:
    return {
        "id": Column(NO_UNIT, "chains", "Shot id."),
        "gameId": Column(NO_UNIT, "chains", "Game id."),
        "chain_coarse": Column(NO_UNIT, "chains", "Chain label used for value."),
        "coverage_group": Column(NO_UNIT, "chains", "Coverage of the last pick; empty when no pick (excluded coverage is not in this table)."),
        "shooter_role": Column(NO_UNIT, "chains", "Shooter's slot in the shooter's last action, or third."),
        "outcome5": Column(NO_UNIT, f"{POINTS_PY}, `outcome_of`", "Value outcome: the shot family for attempts, foul drawn for fouled misses."),
        "family": Column(NO_UNIT, "chains", "Shot family from region (also set for fouled misses)."),
        "distance": Column("ft", SC_SHOTS, "Shooter to hoop at the release."),
        "gap_catch": Column("ft", "contest", "Catch gap from tracking (contest.gap_catch); empty without a catch."),
        "closest_def_dist_sc": Column("ft", SC_SHOTS, "SkillCorner's closestDefDist at the release: the observed release gap the make model is fitted on and uses for shots without a catch. contest.gap_rel is the tracking counterpart."),
        "zone_rate": Column("share", f"{POINTS_PY}, `zone_rates`", "Shooter's make rate in the zone matching the family, from the season aggregates net of the games under --data-root; the league rate below 20 net attempts or without --data-root."),
        "zone_fallback": Column(NO_UNIT, f"{POINTS_PY}, `ZoneRates.lookup`", "zone_rate is the league rate."),
        "p_make": Column("probability", f"{POINTS_PY}, `MakeModel`", "Make probability from the packaged primary make model; for shots with a catch the release gap is predicted from the catch gap, hold time and family. Empty for fouled misses."),
        "expected_points": Column("points", f"{VALUE_PY}, `scored`", "Attempts: p_make times (2 or 3 plus the and-one rate for the family times the free-throw rate). Fouled misses: 2 or 3 times the free-throw rate."),
        "lp_rest": Column("logit", f"{POINTS_PY}, `MakeModel.linear_parts`", "Part of the make model's linear predictor other than openness (family, distance, zone rate, shot clock). Empty for fouled misses."),
        "lp_open": Column("logit", f"{POINTS_PY}, `MakeModel.linear_parts`", "Openness part of the linear predictor (release-gap slope times the release gap used). Empty for fouled misses."),
    }


def _chain_value() -> dict[str, Column]:
    src = f"{VALUE_PY}, `api.chain_value`"
    c: dict[str, Column] = {
        "chain": Column(NO_UNIT, src, "Chain (chain_coarse), plus the last row `pooled (model reference)`, the ten-game pooled half court stored in the model."),
        "shots": Column("count", src, "Shots of the chain in the input (the reference row: shots in the model's fit sample)."),
        "V_own": Column("points per shot", src, "Created-shot value: sum over the five outcomes of the chain's share times its own mean expected points; cells under 10 shots take the pooled value."),
        "V_std": Column("points per shot", src, "Same with each family's expected points standardized: the chain's openness applied to the pooled shooters, distances and shot clocks."),
    }
    for o in ("three", "rim", "paint", "mid", "foul drawn"):
        c[f"share:{o}"] = Column("share", src, f"Share of the chain's shots with outcome {o}.")
    c["mix"] = Column("points per shot", src, "Kitagawa mix part of V_own(chain) minus V_own(reference): differences in outcome shares at average standardized points.")
    c["openness"] = Column("points per shot", src, "Kitagawa openness part: differences in standardized points at average shares.")
    c["other"] = Column("points per shot", src, "What the chain's own shooters, distances and shot clocks add beyond the standardized value, relative to the reference.")
    c["total"] = Column("points per shot", src, "V_own(chain) minus V_own(reference) = mix + openness + other exactly.")
    c["cells_pooled"] = Column("count", src, "Of the five outcome cells, those under 10 shots that take the pooled value. The command-line summary prints n/a for mix, openness and other when the chain has fewer than 10 shots.")
    return c


TABLES: dict[str, Table] = {
    "chains": Table("usable attempt or fouled miss (`usable_b` tells them apart)", "label_chains", _chains()),
    "geometry": Table("usable attempt", "catch_geometry", _geometry()),
    "contest": Table("usable attempt", "contest_timing", _contest()),
    "shape": Table("usable attempt with a catch", "shape_features", _shape()),
    "shot_values": Table("shot of the value sample: half court, coverage not excluded, shot clock present (usable attempts and fouled misses)", "shot_values", _shot_values()),
    "chain_value": Table("chain present in the input, plus the model's reference row", "chain_value", _chain_value()),
}


def frames_of(result: Any) -> dict[str, pd.DataFrame]:
    """The six tables of an `api.GameResult`, keyed as in `TABLES`."""
    return {name: getattr(result, name) for name in TABLES}


def mismatches(frames: dict[str, pd.DataFrame]) -> list[str]:
    """Differences between the columns of each table and `TABLES`, in words; empty when they agree in name and order."""
    out = []
    for name, t in TABLES.items():
        got, want = list(frames[name].columns), list(t.columns)
        if got == want:
            continue
        missing = [c for c in got if c not in t.columns]
        stale = [c for c in want if c not in got]
        out.append(f"{name}: undescribed {missing}, described but absent {stale}" if missing or stale else f"{name}: same columns in a different order")
    return out


def dtypes_of(frames: dict[str, pd.DataFrame]) -> dict[str, dict[str, str]]:
    """Pandas dtype of every column, per table."""
    return {name: {c: str(t) for c, t in df.dtypes.items()} for name, df in frames.items()}


def render_markdown(dtypes: dict[str, dict[str, str]], game_id: int) -> str:
    """docs/output_columns.md: one section per table with column, pandas type, unit, source and meaning.

    `dtypes` maps table to column to the pandas dtype observed in a run on `game_id`.
    """
    intro = (
        "Every column of the six CSV files that `analytics-cup <game folder>` writes, in file order. "
        f"Generated by `scripts/write_output_columns.py` from `analytics_cup.columns`, checked against a run on game {game_id}; do not edit by hand."
    )
    units = (
        "Units: distances in feet, times in seconds, frames at 25 per second, areas in square feet, speeds in feet per second. "
        "Offense frame: court coordinates rotated so that the attacked hoop is at negative x, hoop center at (-40.76, 0) ft. "
        "Court frame: SkillCorner's coordinates as delivered. Empty cells are missing values. Booleans are written True or False. "
        "Positions in list columns are written [x, y]. `type` is the pandas dtype in that run: integer ids with missing values are written as floats, "
        "and a column that is empty in one game can have another type in the next."
    )
    sources = (
        "Source: `SkillCorner <table>` is a field of the open-data event tables (data dictionary in the data repository, docs/data_dictionary/); "
        "`events` is derived from the event tables, `tracking` from the tracking positions, `value model` from the packaged model (src/analytics_cup/value_model.json); "
        "the file named is the module under src/analytics_cup/."
    )
    gaps = (
        "Two release gaps: `contest.gap_rel` is computed from tracking; `shot_values.closest_def_dist_sc` is SkillCorner's `closestDefDist`. "
        "They agree on most shots and differ by up to about 2.6 ft on a few percent (reports/design_02_geometry.md, section 8)."
    )
    out = ["# Output columns", "", intro, "", units, "", sources, "", gaps]
    for name, t in TABLES.items():
        out += ["", f"## {name}.csv", "", f"One row per {t.grain}. API: `analytics_cup.{t.function}`. {len(t.columns)} columns.", ""]
        out += ["| column | type | unit | source | meaning |", "|---|---|---|---|---|"]
        for col, spec in t.columns.items():
            out.append(f"| `{col}` | {dtypes[name][col]} | {spec.unit} | {spec.source} | {spec.meaning} |")
    return "\n".join(out) + "\n"
