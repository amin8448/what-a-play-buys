"""Catch-level geometry on a synthetic window. Runs without the SkillCorner data."""

import numpy as np
import pandas as pd

from analytics_cup import geometry as geo

SHOOTER, MAN, HELP, FAR = 1, 21, 22, 23
OFF, DEF = 10, 20
FRAMES = range(90, 213)


def man_x(f: int) -> float:
    """Original defender: in the key at (-30, 0) until frame 150, then closes 8 ft by frame 200."""
    return -30.0 if f <= 150 else -30.0 + 8.0 * min(f - 150, 50) / 50


def _windows(help_y: float = 5.0, flip: bool = False) -> pd.DataFrame:
    s = -1.0 if flip else 1.0  # camera coordinates are the offense frame rotated when flip
    rows = []
    for f in FRAMES:
        for pid, team, x, y in (
            (SHOOTER, OFF, -20.0, 0.0),
            (MAN, DEF, man_x(f), 0.0),
            (HELP, DEF, -20.0, help_y),
            (FAR, DEF, 0.0, 0.0),
        ):
            rows.append(("s1", f, "home" if team == OFF else "away", pid, team, s * x, s * y, 5.0, True))
        bx = -10.0 if f <= 100 else -20.0
        rows.append(("s1", f, "ball", np.nan, np.nan, s * bx, 0.0, 20.0, True))
    return pd.DataFrame(rows, columns=["shot_id", "frameIdx", "side", "playerId", "teamId", "x", "y", "speed", "isDetected"])


def _shots(with_pass: bool = True, left_hoop: bool = True) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": ["s1"],
            "chanceId": ["c1"],
            "shooterId": [SHOOTER],
            "defTeamId": [DEF],
            "leftHoop": [left_hoop],
            "startFrame": [200],
            "last_pass_frame": [100.0 if with_pass else np.nan],
            "last_pass_catch_frame": [105.0 if with_pass else np.nan],
            "ball_flight": [0.2 if with_pass else np.nan],
            "last_pass_passer_loc": [[-10.0, 0.0] if with_pass else None],
            "last_pass_receiver_loc": [[-20.0, 0.0] if with_pass else None],
        }
    )


def _matchups(rows: list[tuple[int, int, int]]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"chanceId": "c1", "offPlayerId": SHOOTER, "defPlayerId": d, "startFrame": a, "endFrame": b} for d, a, b in rows]
    )


CHANCES = pd.DataFrame({"id": ["c1"], "frontcourtFrame": [50]})


def _run(matchups=None, **kw) -> pd.Series:
    mu = matchups if matchups is not None else _matchups([(MAN, 95, 210)])
    flip = kw.pop("flip", False)
    help_y = kw.pop("help_y", 5.0)
    g = geo.build_geometry(_shots(**kw), _windows(help_y=help_y, flip=flip), mu, CHANCES)
    return g.iloc[0]


def test_moments_pick_the_right_frames_and_distances() -> None:
    r = _run()
    assert (r["pass_frame"], r["catch_frame"], r["rel_frame"]) == (100, 105, 200)
    assert r["pass_closest_def"] == HELP and np.isclose(r["pass_closest_dist"], 5.0)
    assert r["rel_closest_def"] == MAN and np.isclose(r["rel_closest_dist"], 2.0)
    assert r["rel_second_def"] == HELP and np.isclose(r["rel_second_dist"], 5.0)
    assert np.isclose(r["pass_matchup_dist"], 10.0)


def test_rotation_flag() -> None:
    assert bool(_run()["rotation"])  # help defender closest at the pass, original man at release
    assert not bool(_run(help_y=30.0)["rotation"])  # help far away: the man is closest throughout


def test_recovery_defender_fields() -> None:
    r = _run()
    assert r["rec_def"] == MAN and r["rec_def_source"] == "pass"
    assert np.isclose(r["rec_dist_pass"], 10.0) and np.isclose(r["rec_dist_rel"], 2.0)
    assert np.isclose(r["rec_path_ft"], 8.0)
    assert np.isclose(r["rec_dist_to_ball_pass"], 20.0)
    assert bool(r["rec_in_key_pass"]) and bool(r["rec_contested"])
    assert np.isclose(r["pass_length_events"], 10.0) and np.isclose(r["ball_travel"], 10.0)


def test_overlapping_matchups_latest_start_wins() -> None:
    r = _run(matchups=_matchups([(MAN, 95, 210), (HELP, 190, 210)]))
    assert r["rel_matchup_def"] == HELP and r["rel_matchup_def_2"] == MAN
    assert bool(r["rel_double_assignment"]) and r["rel_matchup_n_rows"] == 2
    assert not bool(r["pass_double_assignment"]) and pd.isna(r["pass_matchup_def_2"])
    assert r["rec_def"] == MAN  # recovery defender is the pass-release matchup


def test_uncovered_pass_falls_back_to_catch() -> None:
    r = _run(matchups=_matchups([(MAN, 103, 210)]))
    assert pd.isna(r["pass_matchup_def"]) and r["pass_matchup_reason"] == "not_started"
    assert r["rec_def"] == MAN and r["rec_def_source"] == "catch"


def test_matchup_reasons() -> None:
    q = pd.DataFrame({"key": ["a", "b", "c", "d"], "chanceId": ["c1", "c1", "c1", "c2"], "offPlayerId": [1, 1, 1, 1], "frame": [40, 120, 300, 120]})
    mu = _matchups([(MAN, 60, 100), (MAN, 140, 200)])
    ch = pd.DataFrame({"id": ["c1", "c2"], "frontcourtFrame": [50, 50]})
    out = geo.lookup_matchups(q, mu, ch).set_index("key")
    assert out.loc["a", "matchup_reason"] == "backcourt"
    assert out.loc["b", "matchup_reason"] == "gap"
    assert out.loc["c", "matchup_reason"] == "ended"
    assert out.loc["d", "matchup_reason"] == "no_row"


def test_no_pass_keeps_release_only() -> None:
    r = _run(with_pass=False)
    assert pd.isna(r["pass_frame"]) and pd.isna(r["pass_closest_dist"]) and pd.isna(r["catch_matchup_def"])
    assert r["rel_closest_def"] == MAN and pd.isna(r["rec_def"])


def test_offense_frame_transform_applied() -> None:
    r = _run(flip=True, left_hoop=False)
    assert np.isclose(r["rel_shooter_x"], -20.0)
    assert bool(r["rec_in_key_pass"]) and np.isclose(r["rel_closest_dist"], 2.0)
