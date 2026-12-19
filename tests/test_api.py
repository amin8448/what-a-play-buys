"""The public API on one game folder, against the full ten-game pipeline (needs the data and the cache)."""

from __future__ import annotations

import pandas as pd
import pytest

from analytics_cup import api, contest, geometry, io, shape
from analytics_cup import chains as ch
from analytics_cup import shots as sh
from analytics_cup import tracking as tr
from analytics_cup.paths import GAME_IDS, MATCHES_DIR

HELD_OUT = 191313
HAVE_DATA = (MATCHES_DIR / str(HELD_OUT)).exists() and all(tr.cache_path(g).exists() for g in GAME_IDS)
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="SkillCorner data or tracking cache not present")
ALIAS_COLUMNS = ["shooter_canon", "closest_def_canon"]  # the API leaves ids uncanonicalized


def _sorted(df: pd.DataFrame, key: str) -> pd.DataFrame:
    return df.sort_values(key).reset_index(drop=True)


@pytest.fixture(scope="module")
def full_pipeline() -> dict[str, pd.DataFrame]:
    """The reports' pipeline on all ten games (designs 01 to 04), restricted to the held-out game afterwards."""
    ev = io.load_all_games()
    base = sh.build_shot_table(ev)
    c, _ = ch.build_chains(base[base["usable_b"]].reset_index(drop=True), ev)
    windows = tr.load_windows()
    geo = geometry.build_geometry(c, windows, ev["matchups"], ev["chances"])
    k = contest.build_contest(c, windows, geo.set_index("shot_id")["rec_def"])
    catch = c[c["last_pass_catch_frame"].notna()]
    feats = shape.shape_features(shape.shape_series(catch, windows), catch)
    ids = set(c.loc[c["gameId"] == HELD_OUT, "id"])
    return {
        "chains": _sorted(c[c["id"].isin(ids)], "id"),
        "geometry": _sorted(geo[geo["shot_id"].isin(ids)], "shot_id"),
        "contest": _sorted(k[k["shot_id"].isin(ids)], "shot_id"),
        "shape": _sorted(feats[feats["shot_id"].isin(ids)], "shot_id"),
    }


@pytest.fixture(scope="module")
def from_folder(tmp_path_factory: pytest.TempPathFactory) -> dict[str, pd.DataFrame]:
    """The API on a folder that holds only the held-out game's three files, with no cache."""
    folder = tmp_path_factory.mktemp("new_game")
    for f in (MATCHES_DIR / str(HELD_OUT)).iterdir():
        (folder / f.name).symlink_to(f)
    game = api.load_game(folder)
    c = api.label_chains(game)
    windows = api.tracking_windows(game, c)
    geo = api.catch_geometry(game, c, windows)
    return {
        "chains": _sorted(c[c["usable_b"]], "id"),
        "geometry": _sorted(geo, "shot_id"),
        "contest": _sorted(api.contest_timing(c, windows, geo), "shot_id"),
        "shape": _sorted(api.shape_features(c, windows), "shot_id"),
    }


@needs_data
def test_chain_labels_match(full_pipeline, from_folder) -> None:
    a = from_folder["chains"].drop(columns=ALIAS_COLUMNS)
    b = full_pipeline["chains"].drop(columns=ALIAS_COLUMNS)
    assert len(a) > 100
    pd.testing.assert_frame_equal(a, b, check_exact=True)


@needs_data
@pytest.mark.parametrize("table", ["geometry", "contest", "shape"])
def test_tracking_features_match(full_pipeline, from_folder, table: str) -> None:
    assert len(from_folder[table]) > 50
    pd.testing.assert_frame_equal(from_folder[table], full_pipeline[table], check_exact=True)


def test_load_game_rejects_mixed_ids(tmp_path) -> None:
    for name in ("1_dynamic_events.json", "2_game_data.json", "1_tracking_data.jsonl.gz"):
        (tmp_path / name).write_text("{}")
    with pytest.raises(ValueError, match="one numeric game id"):
        api.load_game(tmp_path)


def test_load_game_needs_every_file(tmp_path) -> None:
    (tmp_path / "1_dynamic_events.json").write_text("{}")
    with pytest.raises(FileNotFoundError):
        api.load_game(tmp_path)
