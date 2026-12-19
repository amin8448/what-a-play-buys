"""Shot-mix model on synthetic data. Runs without the SkillCorner data."""

import numpy as np
import pandas as pd
from scipy.stats import beta

from analytics_cup import mix


def _two_chain_data() -> pd.DataFrame:
    """pick: 3 rim, 7 three; drive: 6 rim, 4 three; every control at its reference level."""
    fam = ["rim"] * 3 + ["three"] * 7 + ["rim"] * 6 + ["three"] * 4
    chain = ["pick"] * 10 + ["drive"] * 10
    return pd.DataFrame({"id": range(20), "family": fam, "chain_coarse": chain, "coverage": "no pick", "clock": "7-14", "start": "live"})


def test_two_category_case_matches_hand_computed_shares() -> None:
    d = _two_chain_data()
    lv = mix.factor_levels(d)
    res = mix.fit(d, lv)
    p = mix.predict(res, d, lv)
    assert np.allclose(p.sum(axis=1), 1.0)
    # saturated binary logit: fitted shares equal the observed ones
    assert np.allclose(p[:10, 1], 0.3, atol=1e-6) and np.allclose(p[10:, 1], 0.6, atol=1e-6)
    adj = mix.adjusted_shares(res, d, lv, ["pick", "drive"]).set_index("chain_coarse")
    assert np.isclose(adj.loc["pick", "rim"], 0.3, atol=1e-6) and np.isclose(adj.loc["drive", "three"], 0.4, atol=1e-6)
    assert np.allclose(adj[mix.FAMILIES].sum(axis=1), 1.0)


def test_adjusted_shares_standardize_over_the_pooled_controls() -> None:
    # rim share depends only on start type: 80% after an ORB, 20% otherwise. pick has all ORB
    # starts, drive none; standardized to the pooled mix (half ORB) both chains get 50%.
    rows = []
    for ch, start in (("pick", "orb"), ("drive", "live")):
        rim = 8 if start == "orb" else 2
        rows += [{"family": "rim", "chain_coarse": ch, "start": start}] * rim
        rows += [{"family": "three", "chain_coarse": ch, "start": start}] * (10 - rim)
    d = pd.DataFrame(rows).assign(coverage="no pick", clock="7-14")
    d.insert(0, "id", range(len(d)))
    d["chain_coarse"] = d["chain_coarse"].where(d.index % 10 != 0, np.where(d["chain_coarse"] == "pick", "drive", "pick"))  # break perfect collinearity
    lv = mix.factor_levels(d)
    res = mix.fit(d, lv)
    adj = mix.adjusted_shares(res, d, lv, ["pick", "drive"]).set_index("chain_coarse")
    raw = d.groupby("chain_coarse")["family"].apply(lambda f: (f == "rim").mean())
    assert abs(adj.loc["pick", "rim"] - adj.loc["drive", "rim"]) < abs(raw["pick"] - raw["drive"])


def test_jeffreys_interval_matches_beta_marginals() -> None:
    lo, hi = mix.jeffreys_interval(np.array([3, 7, 0]))
    assert np.isclose(lo[0], beta.ppf(0.025, 3.5, 8.0)) and np.isclose(hi[1], beta.ppf(0.975, 7.5, 4.0))
    assert lo[2] == 0.0 or lo[2] < 1e-3


def test_raw_shares_sum_to_one() -> None:
    t = mix.raw_shares(_two_chain_data(), "chain_coarse")
    assert np.allclose(t.groupby("chain_coarse")["share"].sum(), 1.0)
    seen = t[t["count"] > 0]  # a Jeffreys interval for a zero count starts just above zero
    assert (seen["ci_low"] <= seen["share"]).all() and (seen["share"] <= seen["ci_high"]).all()
