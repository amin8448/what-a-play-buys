"""Smoke tests for the loaders. They skip when the data repo is not present."""

import pytest

from analytics_cup import io
from analytics_cup.paths import EVENT_TABLES, GAME_IDS, dynamic_events_path

pytestmark = pytest.mark.skipif(
    not dynamic_events_path(GAME_IDS[0]).exists(), reason="SkillCorner data not fetched"
)


def test_one_game_loads_all_tables() -> None:
    tables = io.load_dynamic_events(GAME_IDS[0])
    assert set(tables) == set(EVENT_TABLES)
    assert len(tables["shots"]) > 0
    assert tables["closeouts"]["touchWallClock"].dtype == "Int64"


def test_aliases_are_idempotent() -> None:
    aliases = io.load_player_aliases()
    canon = io.canonical_player_id(aliases["player_id"], aliases)
    assert set(canon) == set(aliases["canonical_player_id"])
