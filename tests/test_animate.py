"""Play selection and court geometry for the animations. Runs without the SkillCorner data."""

import numpy as np
import pandas as pd

from analytics_cup import animate as an
from analytics_cup import geometry
from analytics_cup import tracking as tr

M = 1 / 0.3048


def test_robust_scale_uses_mad() -> None:
    x = pd.Series([1.0, 2.0, 3.0, 4.0, 10.0])
    assert np.isclose(an.robust_scale(x), 1.4826 * 1.0)  # median 3, absolute deviations 2,1,0,1,7


def test_robust_scale_falls_back_to_iqr_when_mad_is_zero() -> None:
    x = pd.Series([5.0] * 6 + [8.0, 9.0, 10.0, 11.0])  # six equal values at the bottom: MAD zero, upper quartile above
    assert np.isclose(np.median(np.abs(x - x.median())), 0.0)
    iqr = x.quantile(0.75) - x.quantile(0.25)
    assert iqr > 0 and np.isclose(an.robust_scale(x), iqr / 1.349)


def test_robust_scale_last_resort_is_one() -> None:
    assert an.robust_scale(pd.Series([5.0] * 6 + [1.0, 2.0, 8.0, 9.0])) == 1.0  # both MAD and IQR are zero


def test_selection_uses_population_medians_and_robust_units() -> None:
    pop = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d", "e", "f", "g"],
            "gap_catch": [10.0, 11.0, 12.0, 13.0, 14.0, 20.0, 21.0],
            "hold_time": [0.8, 0.8, 0.8, 0.9, 0.8, 0.8, 0.8],
        }
    )
    eligible = pd.Series([False, True, False, True, False, True, True])
    best, info = an.select_representative(pop, eligible)
    assert np.isclose(info["medians"]["gap_catch"], 13.0) and info["population"] == 7 and info["eligible"] == 4
    # among eligible b, d, f, g: d sits on the gap median but 0.1 s off the hold median; the hold scale falls back to
    # the IQR because most holds are equal, so d is still nearer than b (2 ft off the gap median)
    assert best["id"] == "d"
    # the eligible-only gap median (16.5) would have favored f; the population median does not
    assert best["id"] != "f"


def test_selection_ties_go_to_the_lowest_id() -> None:
    pop = pd.DataFrame({"id": ["z", "y", "x"], "gap_catch": [9.0, 11.0, 10.0], "hold_time": [1.0, 1.0, 1.0]})
    best, _ = an.select_representative(pop, pd.Series([True, True, False]))
    assert best["id"] == "y"  # z and y are equally far from the median 10; y sorts first


def test_court_constants_match_fiba() -> None:
    c = an.COURT
    assert np.isclose(c.baseline_x, -14 * M) and np.isclose(c.half_width, 7.5 * M)
    assert np.isclose(c.hoop_x, tr.OFFENSE_HOOP[0], atol=0.01)
    assert np.isclose(c.key_end_x, geometry.KEY_X_MAX, atol=0.01)
    assert np.isclose(c.three_corner_y, 6.6 * M)
    # the straight corner line ends on the 6.75 m arc
    assert np.isclose(np.hypot(c.three_corner_end_x - c.hoop_x, c.three_corner_y), 6.75 * M)
    assert np.isclose(c.three_corner_end_x - c.hoop_x, np.sqrt(6.75**2 - 6.6**2) * M)


def test_ball_marker_area_mapping() -> None:
    assert an.ball_marker_area(0.0) == 16.0 and an.ball_marker_area(10.0) == 52.0 and an.ball_marker_area(30.0) == 90.0
    assert an.ball_marker_area(float("nan")) == 16.0


def test_rim_arrival_is_the_first_frame_near_the_hoop_after_release() -> None:
    hx, hy = tr.OFFENSE_HOOP
    frames = np.arange(100, 110)
    ball = [(hx + 10.0 - i, hy) for i in range(10)]  # 10 ft out, closing 1 ft per frame
    play = an.Play("s", frames, catch=100, release=103, pass_release=95, offense=[], defense=[], ball=ball, shooter=1, gap=np.zeros(10))
    assert an.rim_arrival(play) == 108  # first frame within 2 ft is 8 frames in; the release comes earlier
    ball[2] = (hx, hy)  # near the hoop before the release does not count
    assert an.rim_arrival(play) == 108
