"""Chain labeling on synthetic chances. Runs without the SkillCorner data."""

import numpy as np
import pandas as pd

from analytics_cup import chains

SHOOTER, HANDLER, SCREENER, DRIVER = 1, 2, 3, 4


def _empty(cols: list[str]) -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in cols})


def _events(picks=None, drives=None, handoffs=None, passes=None) -> dict[str, pd.DataFrame]:
    base = ["id", "chanceId", "direct", "touchId"]
    return {
        "picks": picks if picks is not None else _empty(base + ["frame", "ballhandlerId", "screenerId", "ballhandlerDefId", "screenerDefId", "bhrDefType", "scrDefType", "handoffPick"]),
        "handoffs": handoffs if handoffs is not None else _empty(base + ["frame", "receiverId", "setterId", "receiverDefId", "setterDefId", "receiverDefType", "setterDefType", "handoffPick"]),
        "off_ball_screens": _empty(base + ["frame", "cutterId", "screenerId", "cutterDefId", "screenerDefId", "cutterDefType", "screenerDefType"]),
        "drives": drives if drives is not None else _empty(base + ["startFrame", "ballhandlerId", "ballhandlerDefId", "endType", "blowby", "category"]),
        "isolations": _empty(base + ["startFrame", "ballhandlerId", "ballhandlerDefId"]),
        "posts": _empty(base + ["startFrame", "ballhandlerId", "ballhandlerDefId"]),
        "passes": passes if passes is not None else _empty(["id", "chanceId", "passerId", "receiverId", "startFrame", "endFrame", "passerLoc", "receiverLoc", "complete"]),
    }


def _pick(frame: int = 100, pid: str = "p1", handoff_pick: bool = False) -> dict:
    return {"id": pid, "chanceId": "c1", "frame": frame, "ballhandlerId": HANDLER, "screenerId": SCREENER, "ballhandlerDefId": 12, "screenerDefId": 13, "bhrDefType": "over", "scrDefType": "soft", "handoffPick": handoff_pick, "direct": True, "touchId": "t1"}


def _drive(driver: int, frame: int = 140) -> dict:
    return {"id": "d1", "chanceId": "c1", "startFrame": frame, "ballhandlerId": driver, "ballhandlerDefId": 14, "endType": "kickout", "blowby": True, "category": "pick", "direct": True, "touchId": "t2"}


def _pass(passer: int) -> dict:
    return {"id": "x1", "chanceId": "c1", "passerId": passer, "receiverId": SHOOTER, "startFrame": 170, "endFrame": 175, "passerLoc": [-30.0, 5.0], "receiverLoc": [-20.0, 20.0], "complete": True}


def _shot(frame: int = 200) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": ["s1"],
            "chanceId": ["c1"],
            "shooterId": [SHOOTER],
            "startFrame": [frame],
            "region": ["left corner three"],
            "shotClock": [10.0],
            "catchAndShoot": [True],
            "chance_transition": [False],
            "chance_start_type": ["DEFOB"],
        }
    )


def _run(**kw) -> tuple[pd.Series, pd.DataFrame]:
    out, actions = chains.build_chains(_shot(), _events(**kw))
    return out.iloc[0], actions


def test_pick_drive_kick_to_third_player() -> None:
    row, actions = _run(picks=pd.DataFrame([_pick()]), drives=pd.DataFrame([_drive(HANDLER)]), passes=pd.DataFrame([_pass(HANDLER)]))
    assert row["chain_full"] == "P-D"
    assert list(actions["kind"]) == ["pick", "drive"] and list(actions["seq"]) == [0, 1]
    assert row["shooter_role"] == "third"
    assert row["chain"] == "drive_kick" and row["chain_coarse"] == "drive_kick"
    assert row["coverage_group"] == "over-soft"
    assert np.isclose(row["hold_time"], 1.0) and np.isclose(row["ball_flight"], 0.2)
    assert row["family"] == "three"
    drive = actions[actions["kind"] == "drive"].iloc[0]
    assert drive["blowby"] and drive["endType"] == "kickout" and drive["direct"]


def test_drive_by_someone_other_than_passer_is_pick_kick() -> None:
    row, _ = _run(picks=pd.DataFrame([_pick()]), drives=pd.DataFrame([_drive(DRIVER)]), passes=pd.DataFrame([_pass(HANDLER)]))
    assert row["chain"] == "pick_kick" and row["shooter_role"] == "third"


def test_shooter_as_screener() -> None:
    p = _pick()
    p["screenerId"] = SHOOTER
    row, _ = _run(picks=pd.DataFrame([p]), passes=pd.DataFrame([_pass(HANDLER)]))
    assert row["shooter_role"] == "screener" and row["chain"] == "pick_screener"


def test_no_action_splits_by_start_type_and_no_pass_gives_nulls() -> None:
    row, actions = _run()
    assert actions.empty and row["chain"] == "none_deadball" and row["chain_coarse"] == "none_set"
    assert pd.isna(row["last_pass_id"]) and pd.isna(row["hold_time"])


def test_handoff_pick_kept_in_frame_order() -> None:
    h = {"id": "h1", "chanceId": "c1", "frame": 90, "receiverId": HANDLER, "setterId": 5, "receiverDefId": 12, "setterDefId": 15, "receiverDefType": "under", "setterDefType": "soft", "handoffPick": True, "direct": False, "touchId": "t0"}
    _, actions = _run(picks=pd.DataFrame([_pick(frame=115, handoff_pick=True)]), handoffs=pd.DataFrame([h]))
    assert list(actions["kind"]) == ["handoff", "pick"]
    assert actions["handoffPick"].astype(bool).all()


def test_action_at_shot_frame_is_excluded() -> None:
    row, actions = _run(picks=pd.DataFrame([_pick(frame=200)]))
    assert actions.empty and row["chain_len"] == 0


def test_ice_is_excluded_coverage() -> None:
    p = _pick()
    p["bhrDefType"], p["scrDefType"] = "ice", "ice"
    row, _ = _run(picks=pd.DataFrame([p]))
    assert row["coverage_group"] == "excluded"


def test_same_frame_tie_puts_drive_after_pick() -> None:
    p = _pick(frame=140)
    p["ballhandlerId"] = SHOOTER
    d = _drive(SHOOTER, frame=140)
    row, actions = _run(picks=pd.DataFrame([p]), drives=pd.DataFrame([d]))
    assert list(actions["kind"]) == ["pick", "drive"]
    assert row["chain"] == "drive_self" and row["shooter_role"] == "driver"


def test_drive_kick_back_to_an_actor_is_drive_pop() -> None:
    # the shooter set the pick, the handler drove and kicked it back to him
    p = _pick()
    p["screenerId"] = SHOOTER
    row, _ = _run(picks=pd.DataFrame([p]), drives=pd.DataFrame([_drive(HANDLER)]), passes=pd.DataFrame([_pass(HANDLER)]))
    assert row["chain"] == "drive_pop" and row["chain_coarse"] == "drive_pop"
    assert row["shooter_role"] == "screener"
