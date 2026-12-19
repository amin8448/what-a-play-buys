"""Contest dynamics on synthetic gap series. Runs without the SkillCorner data."""

import numpy as np
import pandas as pd

from analytics_cup import contest as ct

FPS = ct.FPS


def closing_series(start: float, end: float, n: int) -> np.ndarray:
    return np.linspace(start, end, n)


def test_first_crossing_and_censoring() -> None:
    g = closing_series(12.0, 2.0, 51)  # 0.2 ft per frame
    assert ct.first_crossing(g, 0, 5.0) == 35  # 12 - 0.2 * 35 = 5.0
    assert ct.first_crossing(g, 0, 3.0) == 45
    assert ct.first_crossing(g, 40, 5.0) == 40  # already covered at the start index
    assert ct.first_crossing(np.full(20, 8.0), 0, 5.0) == -1


def test_nan_frames_are_skipped() -> None:
    g = np.array([9.0, np.nan, np.nan, 4.0, 3.0])
    assert ct.first_crossing(g, 0, 5.0) == 3


def test_last_run_start_differs_from_first_crossing() -> None:
    g = np.array([4.0, 4.0, 8.0, 9.0, 6.0, 4.5, 3.0, 2.0])  # covered, separated by a screen, recovered
    assert ct.first_crossing(g, 0, 5.0) == 0
    assert ct.last_run_start(g, 0, 5.0) == 5
    assert ct.last_run_start(np.array([4.0, 6.0]), 0, 5.0) == -1  # open at release: censored
    assert ct.last_run_start(np.array([4.0, 4.0, 4.0]), 1, 5.0) == 1  # clipped at the catch


def test_slope_and_closing_speed() -> None:
    t = np.arange(11) / FPS
    y = 6.0 - 10.0 * t  # closing at 10 ft/s
    assert np.isclose(-ct.slope(y, t), 10.0)
    y_half = y.copy()
    y_half[:6] = np.nan
    assert np.isnan(ct.slope(y_half, t))  # under half the frames live


def test_peak_and_timing() -> None:
    y = np.array([5.0, 7.0, 11.0, 9.0, 6.0])
    assert ct.peak(y) == (11.0, 2)


def _window(gap_fn, frames, catch_frame) -> pd.DataFrame:
    """Shooter at the origin, one defender on the x axis at gap_fn(frame), a second far away."""
    rows = []
    for f in frames:
        rows.append(("s1", f, 1, 10, 0.0, 0.0, True))
        rows.append(("s1", f, 21, 20, gap_fn(f), 0.0, True))
        rows.append(("s1", f, 22, 20, 0.0, 30.0, True))
    return pd.DataFrame(rows, columns=["shot_id", "frameIdx", "playerId", "teamId", "x", "y", "isDetected"]).assign(side="p")


def _shot(catch: float | None) -> pd.DataFrame:
    return pd.DataFrame({"id": ["s1"], "shooterId": [1], "defTeamId": [20], "startFrame": [300], "last_pass_catch_frame": [catch], "leftHoop": [True]})


def test_build_contest_arrival_margin_and_head_start() -> None:
    # catch at 250 with the defender 15 ft away, having drifted out from 10 ft since frame 200;
    # he then closes at 0.25 ft per frame, reaching 5 ft at frame 290.
    def gap(f: int) -> float:
        if f <= 250:
            return 10.0 + 5.0 * (f - 200) / 50
        return 15.0 - 0.25 * (f - 250)

    w = _window(gap, range(150, 313), 250)
    out = ct.build_contest(_shot(250.0), w, pd.Series({"s1": 21})).iloc[0]
    assert np.isclose(out["hold_time"], 2.0)
    assert np.isclose(out["arrival_r5"], 40 / FPS) and not out["censored_r5"]
    assert np.isclose(out["margin_r5"], 2.0 - 40 / FPS) and out["margin_r5"] > 0
    assert out["arrival_def_r5"] == 21 and out["arrival_is_rec_r5"]
    assert not out["censored_r3"] and np.isclose(out["arrival_r3"], 48 / FPS)  # 15 - 0.25 * 48 = 3
    assert np.isclose(out["gap_catch"], 15.0) and np.isclose(out["peak_pre_catch"], 15.0)
    assert np.isclose(out["peak_time_pre_catch"], 0.0) and np.isclose(out["rise_pre_catch"], 5.0)
    assert np.isclose(out["closing_speed"], 0.25 * FPS)
    assert not out["stoppage_in_span"]


def test_censored_when_defender_never_arrives() -> None:
    w = _window(lambda f: 12.0 - 0.02 * max(0, f - 250), range(150, 313), 250)
    out = ct.build_contest(_shot(250.0), w).iloc[0]
    assert out["censored_r5"] and np.isclose(out["arrival_r5"], 2.0) and np.isclose(out["margin_r5"], 0.0)
    assert out["censored_last_r5"] and pd.isna(out["arrival_def_r5"])
    assert out["closer_def"] == 21  # closest at release when censored


def test_no_catch_keeps_release_features_only() -> None:
    w = _window(lambda f: 15.0 - 0.1 * (f - 200), range(200, 313), None)
    out = ct.build_contest(_shot(None), w).iloc[0]
    assert not out["has_catch"] and pd.isna(out.get("arrival_r5"))
    assert np.isclose(out["closing_speed_rel"], 0.1 * FPS)


def test_calibrate_r_toy_labels() -> None:
    gap = pd.Series([1.0, 2.0, 3.0, 4.5, 6.0, 7.0, 8.0, 9.0])
    level = pd.Series(["plus", "plus", "average", "blocked", "open", "light", "open", "open"])
    t = ct.calibrate_r(gap, level, rs=(3, 5, 7))
    assert t.loc[t["chosen"], "r_ft"].item() == 5
    assert np.isclose(t.loc[t["r_ft"] == 5, "balanced_accuracy"].item(), 1.0)


# ---------------------------------------------------------------------------
# Radius sensitivity (design 03, section 7)
# ---------------------------------------------------------------------------
def test_min_gap_rule_matches_first_crossing() -> None:
    gap = np.array([9.0, 7.5, np.nan, 6.2, np.nan, 4.9, 5.4, 3.1])  # NaN = dead frames
    for start in (0, 3, 6):
        for r in (2.0, 3.0, 3.1, 4.5, 4.9, 5.0, 6.0, 9.5):
            contested = ct.span_min(gap[start:]) <= r
            assert contested == (ct.first_crossing(gap, start, r) >= 0)
    assert ct.span_min(np.array([5.0, np.nan, 2.0])) == 2.0  # the release frame (last) counts
    assert np.isnan(ct.span_min(np.array([np.nan, np.nan])))  # dead frames never count


def test_calibrate_r_half_foot_grid_prefers_smaller_on_tie() -> None:
    gap = pd.Series([1.0, 2.2, 4.0, 6.0])
    level = pd.Series(["plus", "average", "open", "light"])
    out = ct.calibrate_r(gap, level, rs=(2.5, 3.0, 3.5))
    assert (out["balanced_accuracy"] == 1.0).all()
    assert out.loc[out["chosen"], "r_ft"].item() == 2.5


def test_choose_r_logo_recovers_known_radius() -> None:
    gaps, levels, games = [], [], []
    for g in (1, 2, 3):
        gaps += [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        levels += ["plus", "average", "blocked", "open", "light", "open"]
        games += [g] * 6
    out = ct.choose_r_logo(pd.Series(gaps), pd.Series(levels), pd.Series(games), rs=(2.0, 3.0, 4.0, 5.0), primary=5.0)
    assert list(out["held_out_game"]) == [1, 2, 3]
    assert (out["r_chosen_ft"] == 3.0).all()
    assert (out["balanced_accuracy_at_chosen"] == 1.0).all()
    assert np.allclose(out["balanced_accuracy_at_5_ft"], (1.0 + 1 / 3) / 2)  # at 5 ft two of three open shots count as contested
    assert (out["shots"] == 6).all()


def test_bootstrap_difference_reproducible_and_brackets_the_estimate() -> None:
    a = np.array([2.0, 4.5, 5.5, 6.0, 7.0, 8.0, 9.0, 12.0])
    b = np.array([1.5, 2.5, 3.0, 4.0, 4.5, 5.2, 6.5, 8.0])
    rs = (3.0, 5.0, 7.0)
    one = ct.bootstrap_difference(a, b, rs, n_boot=300, seed=7)
    two = ct.bootstrap_difference(a, b, rs, n_boot=300, seed=7)
    pd.testing.assert_frame_equal(one, two)
    assert np.allclose(one["difference"], [(a > r).mean() - (b > r).mean() for r in rs])
    assert ((one["ci_low"] <= one["difference"]) & (one["difference"] <= one["ci_high"])).all()
    same = ct.bootstrap_difference(a, a.copy(), rs, n_boot=300, seed=7)
    assert np.allclose(same["difference"], 0.0)
    assert ((same["ci_low"] <= 0) & (same["ci_high"] >= 0)).all()
