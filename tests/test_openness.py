"""Competing-risks helpers on synthetic data. Runs without the SkillCorner data."""

import numpy as np
import pandas as pd
from lifelines import AalenJohansenFitter

from analytics_cup import contest as ct
from analytics_cup import openness as op


def test_aalen_johansen_hand_computed_with_censoring() -> None:
    # t=1 arrival (4 at risk), t=2 censored, t=3 release (2 at risk), t=4 arrival (1 at risk)
    cv = op.aalen_johansen(np.array([1.0, 2.0, 3.0, 4.0]), np.array([1, 0, 2, 1]))
    assert np.allclose(op.cif_at(cv, [1.0, 2.5, 3.5, 4.0]), [0.25, 0.25, 0.25, 0.625])
    assert op.cif_at(cv, [0.5])[0] == 0.0


def test_aalen_johansen_matches_lifelines_without_ties() -> None:
    rng = np.random.default_rng(3)
    t = rng.exponential(1.0, 200)
    e = rng.choice([0, 1, 2], 200, p=[0.1, 0.5, 0.4])
    ours = op.aalen_johansen(t, e)
    aj = AalenJohansenFitter(calculate_variance=False).fit(t, e, event_of_interest=1)
    theirs = aj.cumulative_density_.iloc[:, 0]
    grid = np.array([0.2, 0.5, 1.0, 2.0])
    ref = [theirs.loc[:g].iloc[-1] for g in grid]
    assert np.allclose(op.cif_at(ours, grid), ref, atol=1e-10)


def _window(gap_fn) -> pd.DataFrame:
    rows = []
    for f in range(150, 313):
        rows.append(("s1", f, 1, 10, 0.0, 0.0, True))
        rows.append(("s1", f, 21, 20, gap_fn(f), 0.0, True))
        rows.append(("s1", f, 22, 20, 0.0, 30.0, True))
    return pd.DataFrame(rows, columns=["shot_id", "frameIdx", "playerId", "teamId", "x", "y", "isDetected"]).assign(side="p")


SHOT = pd.DataFrame({"id": ["s1"], "shooterId": [1], "defTeamId": [20], "startFrame": [300], "last_pass_catch_frame": [250.0], "leftHoop": [True]})


def _events(gap_fn, role: str = "third") -> pd.Series:
    k = ct.build_contest(SHOT, _window(gap_fn))
    d = k.rename(columns={"shot_id": "id"}).assign(shooter_role=role)
    return op.event_table(d, 5).iloc[0]


def test_event_coding_arrival_release_and_same_frame() -> None:
    e = _events(lambda f: 15.0 if f <= 250 else 15.0 - 0.25 * (f - 250))  # 5 ft at frame 290
    assert e["event"] == op.ARRIVAL and np.isclose(e["time"], 40 / 25 + op.HALF_FRAME)
    e = _events(lambda f: 12.0)  # never within 5 ft
    assert e["event"] == op.RELEASE and np.isclose(e["time"], 2.0 + op.HALF_FRAME)
    e = _events(lambda f: 15.0 if f < 300 else 5.0)  # reaches 5 ft on the release frame itself
    assert e["event"] == op.ARRIVAL and np.isclose(e["time"], 2.0 + op.HALF_FRAME)
    assert e["population"] == "catch shooters"


def test_handlers_use_the_last_contest_run() -> None:
    # covered at the catch, separated by a screen, re-covered from frame 290
    def gap(f: int) -> float:
        return 4.0 if f <= 260 else (9.0 if f < 290 else 4.0)

    first = _events(gap, role="third")
    last = _events(gap, role="handler")
    assert np.isclose(first["time"], op.HALF_FRAME) and np.isclose(last["time"], 40 / 25 + op.HALF_FRAME)
    assert last["population"] == "handlers"


def test_pool_levels() -> None:
    s = pd.Series(["a"] * 30 + ["b"] * 10 + ["c"] * 5)
    assert set(op.pool_levels(s)) == {"a", "other"}
    assert set(op.pool_levels(s, mapping={"b": "bc", "c": "bc"}, min_n=10)) == {"a", "bc"}
