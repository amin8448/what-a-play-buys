"""The stored value model: JSON round trip, the packaged file against a fresh fit, and design 06 reproduced."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from analytics_cup import api, cli
from analytics_cup import points as pt
from analytics_cup import tracking as tr
from analytics_cup import value as vl
from analytics_cup.paths import DATA_DIR, GAME_IDS, REPORTS_DIR

HAVE_DATA = DATA_DIR.exists() and all(tr.cache_path(g).exists() for g in GAME_IDS)
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="SkillCorner data or tracking cache not present")


def synthetic_model() -> tuple[api.ValueModel, pd.DataFrame]:
    """A value model fitted on 400 random shots, and its scored sample."""
    rng = np.random.default_rng(20261001)
    n = 400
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
    d, means = pt.add_features(d, zr)
    att = d[d["outcome5"] != "foul drawn"]
    make = pt.fit_make(att, pt.PRIMARY_SPEC)
    andone = pt.and_one_rates(att)
    a, f = vl.scored(make, d, 0.75, andone)
    model = api.ValueModel(make, means, zr.league, 0.75, andone, vl.reference_from(a, f, 0.75, andone), {"games": []})
    values = pd.concat([a, f]).rename(columns={"_ep": "expected_points", "_a": "lp_rest", "_b": "lp_open"})
    return model, values


def test_json_round_trip(tmp_path) -> None:
    model, values = synthetic_model()
    path = tmp_path / "model.json"
    model.to_json(path)
    back = api.ValueModel.from_json(path)
    assert back.to_dict() == model.to_dict()
    att = values[values["outcome5"] != "foul drawn"]
    np.testing.assert_allclose(back.make.predict(att), model.make.predict(att), rtol=1e-14, atol=0)


def test_chain_value_warns_on_thin_samples(caplog) -> None:
    model, values = synthetic_model()
    with caplog.at_level(logging.WARNING, logger="analytics_cup"):
        out = api.chain_value(values.iloc[:250], model)
    assert api.THIN_SAMPLE_MESSAGE in caplog.text
    assert list(out["chain"]) == ["pick", "drive", "pick_kick", "pooled (model reference)"]
    parts = out.iloc[:-1]
    np.testing.assert_allclose(parts["mix"] + parts["openness"] + parts["other"], parts["total"], atol=1e-12)


def test_cli_arguments() -> None:
    a = cli.parse_args(["some/game", "--out", "o", "--cache", "c", "--data-root", "d"])
    assert (str(a.game_folder), str(a.out), str(a.cache), str(a.data_root)) == ("some/game", "o", "c", "d")
    assert cli.parse_args(["g"]).out is None


@needs_data
def test_packaged_model_equals_a_fresh_fit() -> None:
    fresh = api.fit_value_model(DATA_DIR, cache_dir=tr.CACHE_DIR)
    assert fresh.to_dict() == api.load_value_model().to_dict()


@needs_data
def test_chain_value_reproduces_design_06() -> None:
    """The packaged model on all ten games, one game at a time, gives design 06's decomposition against the pooled half court."""
    rates = api.shooter_rates(DATA_DIR)
    values = []
    for g in sorted(GAME_IDS):
        game = api.load_game(DATA_DIR / "matches" / str(g))
        c = api.label_chains(game)
        k = api.contest_timing(c, api.tracking_windows(game, c, tr.CACHE_DIR))
        values.append(api.shot_values(c, k, rates=rates))
    cv = api.chain_value(pd.concat(values, ignore_index=True)).set_index("chain")
    ref = pd.read_csv(REPORTS_DIR / "design_06_value.csv")
    ref = ref[ref["reference"] == "pooled"].pivot(index="chain", columns="part", values="value")
    assert len(ref) == 11
    for part in ("total", "mix", "openness", "other"):
        np.testing.assert_allclose(cv.loc[ref.index, part], ref[part], rtol=0, atol=1e-5, err_msg=part)
    assert int(cv.loc["pooled (model reference)", "shots"]) == 1130
