"""Points accounting, zone-rate lookup and stage 1 of the structural model. Runs without the SkillCorner data."""

import numpy as np
import pandas as pd

from analytics_cup import points as pt


def test_realised_points_make_and_one_and_fouled_misses() -> None:
    outcome = pd.Series([True, True, False, False, False])
    three = pd.Series([False, True, False, True, False])
    fouled = pd.Series([False, True, True, True, False])
    ft_made = pd.Series([0, 1, 2, 3, 0])
    got = pt.realised_points(outcome, three, fouled, ft_made).to_numpy()
    assert np.allclose(got, [2, 4, 2, 3, 0])  # make, and-one three, fouled miss at 2 and at 3, plain miss


def test_expected_points() -> None:
    assert np.isclose(pt.expected_points_made(np.array([3.0]), np.array([1.0]), np.array([0.1]), 0.8)[0], 3.08)
    assert np.isclose(pt.expected_points_made(np.array([2.0]), np.array([0.5]), np.array([0.0]), 0.8)[0], 1.0)
    assert np.allclose(pt.expected_points_foul(np.array([False, True]), 0.75), [1.5, 2.25])


def _aggregate() -> pd.DataFrame:
    rows = []
    for pid, (ra_att, ra_made) in {1: (100, 70), 2: (25, 20), 3: (10, 9)}.items():
        row = {"player_id": pid, "team_name": "t", "is_total_row": False, "zone_restricted_area_attempts": ra_att, "zone_restricted_area_mades": ra_made}
        for z in ("zone_paint_non_ra", "zone_mid_range", "three"):
            row[f"{z}_attempts"], row[f"{z}_mades"] = 50, 20
        rows.append(row)
    return pd.DataFrame(rows)


def _ten_game_shots() -> pd.DataFrame:
    # player 2 took 10 rim attempts (8 made) in the ten games, leaving 15 net: below the 20-attempt floor
    return pd.DataFrame(
        {"id": range(10), "is_fga": True, "region": "ra", "outcome": [True] * 8 + [False] * 2, "shooter_canon": 2}
    )


def test_zone_rate_lookup_with_fallback() -> None:
    no_aliases = pd.DataFrame({"player_id": pd.Series(dtype=int), "canonical_player_id": pd.Series(dtype=int)})
    zr = pt.zone_rates(_aggregate(), _ten_game_shots(), aliases=no_aliases)
    league = (70 + 12 + 9) / (100 + 15 + 10)  # net of player 2's ten-game attempts
    assert np.isclose(zr.league["rim"], league)
    rate, fell = zr.lookup(pd.Series(["rim", "rim", "rim", "rim"]), pd.Series([1, 2, 3, 99]))
    assert np.isclose(rate[0], 0.7) and not fell[0]
    assert fell[1] and np.isclose(rate[1], league)  # 15 net attempts
    assert fell[2] and fell[3]  # 10 attempts; unknown player
    assert zr.negative["rim"] == 0


def test_stage1_recovers_a_synthetic_closing_relation() -> None:
    rng = np.random.default_rng(7)
    n = 400
    fam = rng.choice(pt.SHOT_FAMILIES, n)
    gap_catch = rng.uniform(4, 18, n)
    hold = rng.uniform(0.3, 2.0, n)
    shift = pd.Series(fam).map({"three": 0.0, "rim": -2.0, "paint": -1.5, "mid": -1.0}).to_numpy()
    gap_rel = 2.0 + 0.3 * gap_catch - 1.2 * hold + shift + rng.normal(0, 0.2, n)
    d = pd.DataFrame({"family": fam, "gap_catch_x": gap_catch, "hold_x": hold, "gap_rel": gap_rel, "no_catch": 0.0})
    res = pt.fit_stage1(d)
    assert np.isclose(res.params["gap_catch"], 0.3, atol=0.02)
    assert np.isclose(res.params["hold"], -1.2, atol=0.1)
    assert np.isclose(res.params["fam[rim]"], -2.0, atol=0.15)
