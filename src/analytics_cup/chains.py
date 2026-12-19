"""Chains: what the offense ran before each shot, and the coverage it faced.

`build_chains(shots, ev)` returns two tables.

`actions`, long: one row per shot per tracked action in the shot's chance with
`frame < shots.startFrame` (strict; no action in the 10 games shares the shot
frame). Order and multiplicity are preserved through `seq`; actions on the
same frame are ordered handoff, pick, off-ball screen, post, isolation, drive. A handoffPick is
two rows, handoff then pick: in the data the pick always follows the handoff
by 0.3 to 1.9 s, with the handoff receiver as ball handler and a different
screener, so it is a two-action sequence, not one moment recorded twice.

`shots`, one row per input shot, with the chain summary, coverage, the
shooter's role, the last pass to the shooter and context.

Taxonomy (`chain`, fine; `chain_coarse`, used for analysis cells). Rules in
priority order:
1. No tracked action before release: `none_orb` (FGORB, FTORB),
   `none_deadball` (DEFOB, FTM) or `none_live` (anything else).
2. The last passer to the shooter drove, the drive started at or before that
   pass, and the shooter did not drive in the chance: `drive_kick` when the
   shooter was in no tracked action (the kick-out to a third player), or
   `drive_pop` when the shooter was an actor in an earlier action (a screener
   popping, a cutter, a setter or any other actor receiving the kick).
3. The last action in which the shooter was an actor, by slot:
   `pick_handler`, `pick_screener`, `handoff_receiver`, `handoff_setter`,
   `offball_cutter`, `offball_screener`, `drive_self`, `iso`, `post`.
4. The shooter was in no action: `pick_kick` if a pick happened earlier in
   the chance, otherwise `pass_other`.
Counts per cell are in reports/design_01_chains.md.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FPS = 25

# kind: (table, frame column, first actor spec, second actor spec or None)
# actor spec: (id column, role name, defender column, coverage column or None)
ACTION_SPEC: dict[str, tuple] = {
    "pick": (
        "picks",
        "frame",
        ("ballhandlerId", "handler", "ballhandlerDefId", "bhrDefType"),
        ("screenerId", "screener", "screenerDefId", "scrDefType"),
    ),
    "handoff": (
        "handoffs",
        "frame",
        ("receiverId", "receiver", "receiverDefId", "receiverDefType"),
        ("setterId", "setter", "setterDefId", "setterDefType"),
    ),
    "off_ball_screen": (
        "off_ball_screens",
        "frame",
        ("cutterId", "cutter", "cutterDefId", "cutterDefType"),
        ("screenerId", "screener", "screenerDefId", "screenerDefType"),
    ),
    "drive": ("drives", "startFrame", ("ballhandlerId", "driver", "ballhandlerDefId", None), None),
    "isolation": ("isolations", "startFrame", ("ballhandlerId", "iso", "ballhandlerDefId", None), None),
    "post": ("posts", "startFrame", ("ballhandlerId", "post", "ballhandlerDefId", None), None),
}
ACTION_COLUMNS = [
    "kind", "action_id", "chanceId", "frame", "actor_1", "role_1", "def_1", "cov_1",
    "actor_2", "role_2", "def_2", "cov_2", "direct", "handoffPick", "touchId",
    "endType", "blowby", "category",
]
# Tie-break within one frame: screens before the ball handler's attack, so a pick
# and a drive on the same frame read as P-D. 14 usable shots have such a tie.
KIND_ORDER = {"handoff": 0, "pick": 1, "off_ball_screen": 2, "post": 3, "isolation": 4, "drive": 5}
ABBR = {"pick": "P", "handoff": "H", "off_ball_screen": "S", "drive": "D", "isolation": "I", "post": "O"}

START_GROUP = {"FGORB": "orb", "FTORB": "orb", "DEFOB": "deadball", "FTM": "deadball"}

SLOT_LABEL = {
    ("pick", "handler"): "pick_handler",
    ("pick", "screener"): "pick_screener",
    ("handoff", "receiver"): "handoff_receiver",
    ("handoff", "setter"): "handoff_setter",
    ("off_ball_screen", "cutter"): "offball_cutter",
    ("off_ball_screen", "screener"): "offball_screener",
    ("drive", "driver"): "drive_self",
    ("isolation", "iso"): "iso",
    ("post", "post"): "post",
}

COARSE = {
    "pick_handler": "pick",
    "pick_screener": "pick",
    "handoff_receiver": "handoff",
    "handoff_setter": "handoff",
    "offball_cutter": "offball",
    "offball_screener": "offball",
    "drive_self": "drive",
    "drive_kick": "drive_kick",
    "drive_pop": "drive_pop",
    "iso": "iso_post",
    "post": "iso_post",
    "pick_kick": "pick_kick",
    "pass_other": "pass_other",
    "none_orb": "none_orb",
    "none_deadball": "none_set",
    "none_live": "none_set",
}

COVERAGE_GROUP = {
    ("over", "show"): "over-show",
    ("over", "soft"): "over-soft",
    ("under", "show"): "under",
    ("under", "soft"): "under",
    ("switch", "switch"): "switch",
}


def shot_family(region: pd.Series) -> pd.Series:
    """rim (ra), paint (key), three (any three region), mid (other two-point regions)."""
    r = region.astype("string")
    out = pd.Series("mid", index=region.index, dtype="object")
    out[r.str.contains("three", na=False)] = "three"
    out[r.eq("key").fillna(False)] = "paint"
    out[r.eq("ra").fillna(False)] = "rim"
    out[region.isna() | r.isin(["backcourt", "far"]).fillna(False)] = None
    return out


def coverage_group(bhr_def: object, scr_def: object) -> str | None:
    """Four-way coverage group of a pick; 'excluded' for ice, blitz and other rare pairs."""
    if pd.isna(bhr_def) and pd.isna(scr_def):
        return None
    return COVERAGE_GROUP.get((bhr_def, scr_def), "excluded")


def action_table(ev: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """All tracked actions of the six kinds in one frame, one row per action."""
    parts = []
    for kind, (table, fcol, first, second) in ACTION_SPEC.items():
        df = ev.get(table, pd.DataFrame())
        if df.empty:
            continue
        d = pd.DataFrame(
            {
                "kind": kind,
                "action_id": df["id"],
                "chanceId": df["chanceId"],
                "frame": df[fcol],
                "actor_1": df[first[0]],
                "role_1": first[1],
                "def_1": df.get(first[2]),
                "cov_1": df[first[3]] if first[3] else None,
            }
        )
        if second:
            d["actor_2"], d["role_2"] = df[second[0]], second[1]
            d["def_2"], d["cov_2"] = df.get(second[2]), df.get(second[3])
        else:
            d["actor_2"], d["role_2"], d["def_2"], d["cov_2"] = np.nan, None, np.nan, None
        d["direct"] = df.get("direct")
        d["handoffPick"] = df["handoffPick"] if "handoffPick" in df.columns else False
        d["touchId"] = df.get("touchId")
        d["endType"] = df["endType"] if kind == "drive" else None
        d["blowby"] = df["blowby"] if kind == "drive" else None
        d["category"] = df["category"] if kind == "drive" else None
        parts.append(d)
    if not parts:
        return pd.DataFrame(columns=ACTION_COLUMNS)
    return pd.concat(parts, ignore_index=True)[ACTION_COLUMNS]


def _last_pass(shots: pd.DataFrame, passes: pd.DataFrame) -> pd.DataFrame:
    """Last completed pass received by the shooter at or before release."""
    p = passes[passes["complete"].astype(bool)]
    p = p[["id", "chanceId", "passerId", "receiverId", "startFrame", "endFrame", "passerLoc", "receiverLoc"]].rename(
        columns={"id": "last_pass_id", "startFrame": "pass_start", "endFrame": "pass_end", "passerId": "last_pass_passer"}
    )
    m = shots[["id", "chanceId", "shooterId", "startFrame"]].merge(p, on="chanceId")
    m = m[(m["receiverId"] == m["shooterId"]) & (m["pass_end"] <= m["startFrame"])]
    m = m.sort_values("pass_end").drop_duplicates("id", keep="last")
    return pd.DataFrame(
        {
            "id": m["id"],
            "last_pass_id": m["last_pass_id"],
            "last_pass_frame": m["pass_start"],
            "last_pass_catch_frame": m["pass_end"],
            "last_pass_passer": m["last_pass_passer"],
            "last_pass_passer_loc": m["passerLoc"],
            "last_pass_receiver_loc": m["receiverLoc"],
            "hold_time": (m["startFrame"] - m["pass_end"]) / FPS,
            "ball_flight": (m["pass_end"] - m["pass_start"]) / FPS,
        }
    )


def build_chains(shots: pd.DataFrame, ev: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Label every shot with its chain, coverage, shooter role and last pass.

    `shots` needs `id`, `chanceId`, `shooterId`, `startFrame`, `region`,
    `shotClock`, `catchAndShoot`, `chance_transition` and `chance_start_type`
    (see `shots.build_shot_table`). `closeout_id_touch` is carried as
    `closeout_id` when present. `ev` needs the six action tables and `passes`.
    Returns `(shots_out, actions)`.
    """
    acts = action_table(ev)
    j = shots[["id", "chanceId", "shooterId", "startFrame"]].rename(columns={"id": "shot_id", "startFrame": "shot_frame"})
    a = j.merge(acts, on="chanceId", how="inner")
    a = a[a["frame"] < a["shot_frame"]].assign(_k=lambda d: d["kind"].map(KIND_ORDER))
    a = a.sort_values(["shot_id", "frame", "_k", "action_id"]).drop(columns="_k")
    a["seq"] = a.groupby("shot_id").cumcount()
    a["shooter_slot"] = np.where(
        a["actor_1"] == a["shooterId"], a["role_1"], np.where(a["actor_2"] == a["shooterId"], a["role_2"], None)
    )
    actions = a.drop(columns=["chanceId", "shooterId", "shot_frame"]).reset_index(drop=True)

    out = shots.copy()
    g = a.groupby("shot_id")
    out["chain_full"] = out["id"].map(g["kind"].agg(lambda k: "-".join(ABBR[x] for x in k))).fillna("")
    out["chain_len"] = out["id"].map(g.size()).fillna(0).astype(int)

    me = a[a["shooter_slot"].notna()].drop_duplicates("shot_id", keep="last").set_index("shot_id")
    out["shooter_role"] = out["id"].map(me["shooter_slot"]).fillna("third")
    me_label = pd.Series([SLOT_LABEL[(k, s)] for k, s in zip(me["kind"], me["shooter_slot"])], index=me.index)

    picks = a[a["kind"] == "pick"].drop_duplicates("shot_id", keep="last").set_index("shot_id")
    out["pick_bhr_def"] = out["id"].map(picks["cov_1"])
    out["pick_scr_def"] = out["id"].map(picks["cov_2"])
    out["coverage_group"] = [coverage_group(b, s) for b, s in zip(out["pick_bhr_def"], out["pick_scr_def"])]
    hand = a[a["kind"] == "handoff"].drop_duplicates("shot_id", keep="last").set_index("shot_id")
    out["handoff_cov_receiver"] = out["id"].map(hand["cov_1"])
    out["handoff_cov_setter"] = out["id"].map(hand["cov_2"])

    lp = _last_pass(shots, ev["passes"])
    out = out.merge(lp, on="id", how="left")

    drives = a[a["kind"] == "drive"]
    shooter_drove = set(drives.loc[drives["actor_1"] == drives["shooterId"], "shot_id"])
    dk = drives.merge(lp[["id", "last_pass_passer", "last_pass_frame"]], left_on="shot_id", right_on="id")
    dk = dk[(dk["actor_1"] == dk["last_pass_passer"]) & (dk["frame"] <= dk["last_pass_frame"])]
    drive_kick = set(dk["shot_id"]) - shooter_drove
    had_pick = set(picks.index)

    labels = []
    for sid, n, start in zip(out["id"], out["chain_len"], out["chance_start_type"]):
        if n == 0:
            labels.append("none_" + START_GROUP.get(start, "live"))
        elif sid in drive_kick:
            labels.append("drive_kick" if sid not in me_label.index else "drive_pop")
        elif sid in me_label.index:
            labels.append(me_label[sid])
        elif sid in had_pick:
            labels.append("pick_kick")
        else:
            labels.append("pass_other")
    out["chain"] = labels
    out["chain_coarse"] = out["chain"].map(COARSE)
    out["family"] = shot_family(out["region"])
    out["chance_transition"] = out["chance_transition"].fillna(False).astype(bool)
    out["closeout_id"] = out["closeout_id_touch"] if "closeout_id_touch" in out.columns else None
    return out, actions
