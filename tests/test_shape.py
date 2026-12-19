"""Shape primitives and features on synthetic positions. Runs without the SkillCorner data."""

import numpy as np
import pandas as pd

from analytics_cup import geometry, shape

KX = geometry.KEY_X_MAX


def test_hull_area_square_interior_and_collinear() -> None:
    sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=float)
    assert np.isclose(shape.hull_area(sq), 100.0)
    assert np.isclose(shape.hull_area(np.vstack([sq, [[5, 5]]])), 100.0)
    assert shape.hull_area(np.array([[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]], dtype=float)) == 0.0
    assert np.isnan(shape.hull_area(np.array([[0, 0], [1, 0], [np.nan, 1]], dtype=float)))


def test_count_in_key_boundaries() -> None:
    x = np.array([[KX - 0.1, KX + 0.1, KX - 5, KX - 5, KX - 5]])
    y = np.array([[0.0, 0.0, 7.9, -8.1, 3.0]])
    assert shape.count_in_key(x, y)[0] == 3


def test_mean_pairwise() -> None:
    x = np.array([[0.0, 3.0, 0.0]])
    y = np.array([[0.0, 0.0, 4.0]])
    assert np.isclose(shape.mean_pairwise(x, y)[0], (3 + 4 + 5) / 3)


def test_trough_and_peak_helpers() -> None:
    assert shape.trough(np.array([5.0, 3.0, 4.0, 3.5])) == (3.0, 1)
    assert shape.first_peak(np.array([1.0, 3.0, 2.0, 3.0])) == (3.0, 1)
    assert shape.trough(np.array([np.nan, np.nan, np.nan, 1.0]))[1] == -1


# ---------------------------------------------------------------------------
# A synthetic shot: five defenders on a square that contracts and re-expands.
# Catch at frame 200, release at 250, series from 150. Offense frame (leftHoop True).
# ---------------------------------------------------------------------------
CATCH, REL = 200, 250
OFF, DEF = 10, 20


def half_side(f: int) -> float:
    """Half the defensive square's side: 10 ft until 190, down to 5 at 220, back to 7.5 at release."""
    if f <= 190:
        return 10.0
    if f <= 220:
        return 10.0 - 5.0 * (f - 190) / 30
    return 5.0 + 2.5 * (f - 220) / 30


def _windows(drop_defender_at: int | None = None) -> pd.DataFrame:
    rows = []
    cx = -30.0  # square centered 10.76 ft in front of the hoop
    for f in range(150, 263):
        h = half_side(f)
        corners = [(cx - h, -h), (cx + h, -h), (cx + h, h), (cx - h, h), (cx, 0.0)]
        for k, (x, y) in enumerate(corners):
            if f == drop_defender_at and k == 0:
                continue
            rows.append(("s1", f, "away", 21 + k, DEF, x, y, 5.0, True))
        for k in range(5):
            rows.append(("s1", f, "home", 1 + k, OFF, -20.0 + 5 * k, 20.0 - 10 * k, 5.0, True))
        rows.append(("s1", f, "ball", np.nan, np.nan, -25.0, 0.0, 10.0, True))
    return pd.DataFrame(rows, columns=["shot_id", "frameIdx", "side", "playerId", "teamId", "x", "y", "speed", "isDetected"])


SHOTS = pd.DataFrame(
    {"id": ["s1"], "startFrame": [REL], "last_pass_frame": [195.0], "last_pass_catch_frame": [float(CATCH)], "leftHoop": [True], "offTeamId": [OFF], "defTeamId": [DEF]}
)


def test_series_and_features() -> None:
    ser = shape.shape_series(SHOTS, _windows())
    assert ser["frameIdx"].min() == 150 and ser["frameIdx"].max() == REL
    catch_row = ser[ser["frameIdx"] == CATCH].iloc[0]
    assert np.isclose(catch_row["def_hull"], (2 * half_side(CATCH)) ** 2)
    f = shape.shape_features(ser, SHOTS).iloc[0]
    assert np.isclose(f["def_hull_min"], 100.0)  # side 10 at frame 220
    assert np.isclose(f["def_hull_min_t_catch"], 20 / 25) and np.isclose(f["def_hull_min_t_rel"], -30 / 25)
    assert np.isclose(f["collapse"], 400.0 - 100.0)  # 2 s before the catch the side is 20
    assert np.isclose(f["recovery"], 225.0 - 100.0)  # side 15 at release
    assert np.isclose(f["recovery_fraction"], 125.0 / 300.0)
    # key (x < -26.9, |y| < 8): the center defender is always in; the two corners at x = -30 - h
    # are in once h < 8 (first at frame 203); the corners at -30 + h never are (h >= 5).
    assert f["def_in_key_ref"] == 1 and f["def_in_key_max"] == 3
    assert np.isclose(f["def_in_key_max_t_catch"], 3 / 25)
    assert f["key_collapse"] == 2 and f["key_recovery"] == 0 and f["def_in_key_at_trough"] == 3


def test_small_collapse_gives_null_fraction() -> None:
    ser = shape.shape_series(SHOTS, _windows())
    ser["def_hull"] = 200.0 + np.linspace(0, 1, len(ser))  # nearly flat
    f = shape.shape_features(ser, SHOTS).iloc[0]
    assert f["collapse"] < shape.MIN_COLLAPSE and np.isnan(f["recovery_fraction"])


def test_missing_defender_nulls_the_frame() -> None:
    ser = shape.shape_series(SHOTS, _windows(drop_defender_at=210))
    r = ser[ser["frameIdx"] == 210].iloc[0]
    assert np.isnan(r["def_hull"]) and np.isnan(r["def_in_key"]) and np.isnan(r["def_spread"])
    assert np.isfinite(r["off_hull"])
    assert np.isfinite(ser.loc[ser["frameIdx"] == 211, "def_hull"].iloc[0])
