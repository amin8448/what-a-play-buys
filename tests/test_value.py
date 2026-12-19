"""The value decomposition identity on synthetic tables. Runs without the SkillCorner data."""

import numpy as np
import pandas as pd

from analytics_cup import points as pt
from analytics_cup import value as vl


def test_three_part_decomposition_adds_up_exactly() -> None:
    rng = np.random.default_rng(11)
    d = pd.DataFrame(
        {
            "chain_coarse": ["a"] * 40 + ["b"] * 60,
            "outcome5": list(rng.choice(pt.OUTCOMES, 40, p=[0.6, 0.1, 0.1, 0.1, 0.1])) + list(rng.choice(pt.OUTCOMES, 60, p=[0.2, 0.3, 0.3, 0.1, 0.1])),
        }
    )
    idx = ["a", "b", "pooled"]
    own = pd.DataFrame(rng.uniform(0.6, 1.4, (3, 5)), index=idx, columns=pt.OUTCOMES)
    std = pd.DataFrame(rng.uniform(0.6, 1.4, (3, 5)), index=idx, columns=pt.OUTCOMES)
    tables = {"own": own, "std": std}
    vt = vl.value_table(d, tables, ["a", "b"])
    for chain, ref in (("a", "pooled"), ("b", "pooled"), ("a", "b")):
        p = vl.decompose(d, tables, vt, chain, ref)
        assert np.isclose(p["mix"] + p["openness"] + p["other"], p["total"], atol=1e-12)
        assert np.isclose(p["mix"] + p["openness"], vt.loc[chain, "V_std"] - vt.loc[ref, "V_std"], atol=1e-12)


def test_same_shares_give_no_mix_part() -> None:
    d = pd.DataFrame({"chain_coarse": ["a"] * 5 + ["b"] * 5, "outcome5": pt.OUTCOMES * 2})
    tables = {k: pd.DataFrame(np.arange(15.0).reshape(3, 5), index=["a", "b", "pooled"], columns=pt.OUTCOMES) for k in ("own", "std")}
    vt = vl.value_table(d, tables, ["a", "b"])
    assert abs(vl.decompose(d, tables, vt, "a", "b")["mix"]) < 1e-12


# ---------------------------------------------------------------------------
# Robustness of the value split (design 06, section I)
# ---------------------------------------------------------------------------
def _sample(n: int = 300, seed: int = 20261001) -> pd.DataFrame:
    """A random value sample with make-model features (as in tests/test_value_model.py)."""
    rng = np.random.default_rng(seed)
    fam = rng.choice(pt.SHOT_FAMILIES, n)
    has_catch = rng.random(n) < 0.6
    d = pd.DataFrame(
        {
            "family": fam,
            "shooter_canon": rng.integers(1, 30, n),
            "distance": np.where(fam == "three", 24.0, 8.0) + rng.normal(0, 2, n),
            "shotClock": rng.uniform(1, 24, n),
            "closestDefDist": rng.uniform(1, 12, n),
            "gap_catch": np.where(has_catch, rng.uniform(2, 15, n), np.nan),
            "hold_time": np.where(has_catch, rng.uniform(0.2, 3, n), np.nan),
            "chain_coarse": rng.choice(["pick", "drive", "pick_kick"], n),
            "outcome": rng.random(n) < 0.45,
            "fouled": rng.random(n) < 0.05,
            "three": fam == "three",
        }
    )
    d["outcome5"] = np.where(rng.random(n) < 0.07, "foul drawn", fam)
    league = {"three": 0.35, "rim": 0.65, "paint": 0.5, "mid": 0.4}
    zr = pt.ZoneRates({f: pd.Series(rng.uniform(r - 0.1, r + 0.1, 29), index=range(1, 30)) for f, r in league.items()}, league, {}, {})
    return pt.add_features(d, zr)[0]


def test_two_part_split_adds_up_and_vanishes_when_equal() -> None:
    rng = np.random.default_rng(3)
    idx = ["a", "b", "pooled"]
    P = pd.DataFrame(rng.uniform(0.6, 1.5, (3, 5)), index=idx, columns=pt.OUTCOMES)
    S = pd.DataFrame(rng.dirichlet(np.ones(5), 3), index=idx, columns=pt.OUTCOMES)
    out = vl.two_part_split(P, S, ["a", "b"]).set_index("chain")
    assert np.allclose(out["mix"] + out["within"], out["total"], atol=1e-12)
    same_s = S.copy()
    same_s.loc["a"] = same_s.loc["pooled"]
    assert abs(vl.two_part_split(P, same_s, ["a"]).set_index("chain").loc["a", "mix"]) < 1e-12
    same_p = P.copy()
    same_p.loc["a"] = same_p.loc["pooled"]
    assert abs(vl.two_part_split(same_p, S, ["a"]).set_index("chain").loc["a", "within"]) < 1e-12


def test_own_tables_pool_small_cells_and_shares_sum_to_one() -> None:
    d = pd.DataFrame({"chain_coarse": ["a"] * 23 + ["b"] * 20, "outcome5": ["three"] * 20 + ["rim"] * 3 + ["three"] * 10 + ["rim"] * 10})
    ep = pd.Series(np.where(d["outcome5"] == "three", 1.0, 1.3) + np.arange(len(d)) * 1e-3)
    P, S = vl.own_tables(d, ep, ["a", "b"])
    assert P.loc["a", "rim"] == P.loc["pooled", "rim"]  # 3 rim shots: under MIN_CELL_SHOTS
    assert P.loc["b", "rim"] == ep[(d["chain_coarse"] == "b") & (d["outcome5"] == "rim")].mean()
    assert np.allclose(S.sum(axis=1), 1.0)


def test_recalibration_matches_family_make_rates_and_keeps_the_ranking() -> None:
    d = _sample()
    prob = np.random.default_rng(1).uniform(0, 1, len(d))
    prob[:3] = [0.0, 1.0, 0.5]  # extremes are clipped, not lost
    cal = vl.recalibrate_within_family(d, prob)
    att = d["outcome5"] != "foul drawn"
    assert cal[~att].isna().all()
    for f in pt.SHOT_FAMILIES:
        m = att & (d["family"] == f)
        assert abs(cal[m].mean() - d.loc[m, "outcome"].mean()) < 1e-9
        order = np.argsort(np.clip(prob[m.to_numpy()], 0.005, 0.995), kind="stable")
        assert np.all(np.diff(cal[m].to_numpy()[order]) >= -1e-15)


def test_price_with_probability_matches_points_functions() -> None:
    d = pd.DataFrame({"outcome5": ["three", "rim", "foul drawn", "foul drawn"], "family": ["three", "rim", "three", "rim"], "value": [3.0, 2.0, 3.0, 2.0], "three": [True, False, True, False]})
    andone = {"three": 0.02, "rim": 0.12, "paint": 0.07, "mid": 0.06}
    ep = vl.price_with_probability(d, [0.4, 0.6, np.nan, np.nan], andone, 0.75)
    assert np.allclose(ep[:2], pt.expected_points_made(np.array([3.0, 2.0]), np.array([0.4, 0.6]), np.array([0.02, 0.12]), 0.75))
    assert np.allclose(ep[2:], pt.expected_points_foul(np.array([True, False]), 0.75))


def test_bootstrap_p_correction_symmetry_and_floor() -> None:
    draws = np.linspace(0.01, 1.0, 99)
    assert vl.bootstrap_p(draws) == 2 / 100  # the floor 2 / (B + 1)
    mixed = np.concatenate([np.linspace(-1, -0.01, 20), np.linspace(0.01, 1, 79)])
    assert vl.bootstrap_p(mixed) == vl.bootstrap_p(-mixed) == 2 * 21 / 100


def test_benjamini_hochberg_matches_statsmodels() -> None:
    from statsmodels.stats.multitest import multipletests

    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    rej, adj = vl.benjamini_hochberg(p, 0.05)
    ref = multipletests(p, alpha=0.05, method="fdr_bh")
    assert (rej == ref[0]).all()
    assert np.allclose(adj, ref[1])
    assert list(rej) == [True, True] + [False] * 8  # by hand: 0.008 <= 0.05 * 2 / 10, 0.039 > 0.05 * 3 / 10


def test_tost_decision_and_p_value() -> None:
    inside = np.random.default_rng(2).normal(0.0, 0.01, 500)
    p, eq = vl.tost(inside, 0.05)
    assert eq and p == 1 / 501
    wide = np.random.default_rng(2).normal(0.03, 0.04, 500)
    p, eq = vl.tost(wide, 0.05)
    assert not eq
    assert p == max(((wide <= -0.05).sum() + 1) / 501, ((wide >= 0.05).sum() + 1) / 501)


def test_bootstrap_indices_resample_within_chain_and_are_reproducible() -> None:
    d = pd.DataFrame({"chain_coarse": ["b"] * 4 + ["a"] * 3 + ["b"] * 2})
    one, two = vl.bootstrap_indices(d, 5, seed=9), vl.bootstrap_indices(d, 5, seed=9)
    assert all((x == y).all() for x, y in zip(one, two))
    groups = {k: set(g.index) for k, g in d.groupby("chain_coarse")}
    for ix in one:
        assert len(ix) == len(d)
        assert set(ix[:3]) <= groups["a"] and set(ix[3:]) <= groups["b"]  # chains in sorted order, each resampled within itself


def test_bootstrap_indices_reproduce_bootstrap_draws() -> None:
    d = _sample(360, seed=11)
    chains = ["drive", "pick", "pick_kick"]
    andone = pt.and_one_rates(d[d["outcome5"] != "foul drawn"])
    v_draws, _, failed = vl.bootstrap(d, pt.PRIMARY_SPEC, chains, 0.75, andone, n_boot=4, seed=5)
    assert failed == 0
    for b, ix in enumerate(vl.bootstrap_indices(d, 4, seed=5)):
        vt, _, _ = vl.run(d.loc[ix].reset_index(drop=True), pt.PRIMARY_SPEC, chains, 0.75, andone)
        got = v_draws[v_draws["draw"] == b].set_index("chain")
        assert np.array_equal(got.loc[vt.index, "V_own"].to_numpy(), vt["V_own"].to_numpy())
