"""Unit tests for the tracking module. They run without the SkillCorner data."""

import gzip
import json

import numpy as np
import pandas as pd

from analytics_cup import tracking as tr


def test_offense_frame_identity_when_left_hoop() -> None:
    x, y = tr.to_offense_frame([1.0, -2.0], [3.0, -4.0], [True, True])
    assert np.allclose(x, [1.0, -2.0])
    assert np.allclose(y, [3.0, -4.0])


def test_offense_frame_rotates_when_right_hoop() -> None:
    x, y = tr.to_offense_frame([1.0, -2.0], [3.0, -4.0], [False, False])
    assert np.allclose(x, [-1.0, 2.0])
    assert np.allclose(y, [-3.0, 4.0])


def test_offense_frame_rotation_is_involution() -> None:
    x0, y0 = np.array([5.5, -12.0]), np.array([-7.25, 0.0])
    x1, y1 = tr.to_offense_frame(x0, y0, False)
    x2, y2 = tr.to_offense_frame(x1, y1, False)
    assert np.allclose(x2, x0) and np.allclose(y2, y0)


def test_hoop_distance() -> None:
    hx, hy = tr.OFFENSE_HOOP
    assert np.isclose(tr.hoop_distance([hx], [hy])[0], 0.0)
    assert np.isclose(tr.hoop_distance([hx + 3.0], [hy + 4.0])[0], 5.0)


def _frame(idx: int, home: list, away: list, ball: dict) -> dict:
    return {
        "frameIdx": idx,
        "wallClock": idx * 40,
        "gameClock": 600 - idx / 25,
        "gameClockStopped": False,
        "period": 1,
        "homePlayers": home,
        "awayPlayers": away,
        "ball": ball,
        "shotClock": 20.0,
    }


def _player(pid: int, x: float, y: float, det: int = 1) -> dict:
    return {"xyz": [x, y, 0.0], "speed": 1.0, "predError": 0.9, "jersey": "1", "isDetected": det, "playerId": pid}


def test_iter_frames_filters_on_prefix(tmp_path) -> None:
    path = tmp_path / "t.jsonl.gz"
    frames = [_frame(i, [], [], {}) for i in range(20)]
    frames[7] = _frame(7, [_player(1, 1.0, 2.0)], [_player(2, -1.0, -2.0)], {"xyz": [0, 0, 5], "speed": 0, "isDetected": 1.0, "predError": 2})
    with gzip.open(path, "wt") as fh:
        for f in frames:
            fh.write(json.dumps(f) + "\n")
    got = list(tr.iter_frames(path, wanted={7, 8, 99}))
    assert [f["frameIdx"] for f in got] == [7, 8]


def test_frames_to_long_keeps_empty_frames() -> None:
    frames = [
        _frame(1, [], [], {}),
        _frame(2, [_player(1, 1.0, 2.0)], [_player(2, -1.0, -2.0, det=0)], {"xyz": [0, 0, 5], "speed": 0, "isDetected": 0.0, "predError": 2}),
    ]
    df = tr.frames_to_long(frames, game_id=9, home_team_id=100, away_team_id=200)
    assert len(df) == 4
    assert df.loc[df["frameIdx"] == 1, "frame_empty"].all()
    live = df[df["frameIdx"] == 2]
    assert set(live["side"]) == {"home", "away", "ball"}
    assert live.loc[live["playerId"] == 2, "teamId"].iloc[0] == 200
    assert not bool(live.loc[live["playerId"] == 2, "isDetected"].iloc[0])


def test_shot_windows_extend_to_closeout() -> None:
    shots = pd.DataFrame({"id": ["s1", "s2"], "gameId": [1, 1], "startFrame": [1000, 2000], "touchId": ["t1", None]})
    closeouts = pd.DataFrame({"touchId": ["t1"], "touchFrame": [850]})
    w = tr.shot_windows(shots, closeouts)
    s1 = w[w["shot_id"] == "s1"].iloc[0]
    s2 = w[w["shot_id"] == "s2"].iloc[0]
    assert s1["win_start"] == 850 - tr.CLOSEOUT_LEAD and s1["window_extended"]
    assert s2["win_start"] == 2000 - tr.WINDOW_BEFORE and not s2["window_extended"]
    assert s2["win_end"] == 2000 + tr.WINDOW_AFTER


def test_pair_gap_and_smoothing() -> None:
    frames = []
    for i in range(12):
        frames.append(_frame(i, [_player(1, float(i), 0.0)], [_player(2, 0.0, 0.0)], {}))
    w = tr.frames_to_long(frames, 1, 10, 20)
    w.insert(0, "shot_id", "s")
    gap = tr.pair_gap(w, 1, 2)
    assert np.allclose(gap.to_numpy(), np.arange(12, dtype=float))
    sm = tr.smooth_xy(tr.player_track(w, 1))
    assert np.allclose(sm["x"].to_numpy(), np.arange(12, dtype=float), atol=1e-9)
