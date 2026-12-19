"""Locations of the SkillCorner data and the list of published games."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Override with ANALYTICS_CUP_DATA_DIR if the data repo is cloned elsewhere.
DATA_DIR = Path(
    os.environ.get(
        "ANALYTICS_CUP_DATA_DIR",
        PROJECT_ROOT / "data" / "opendata-basketball" / "data",
    )
)
MATCHES_DIR = DATA_DIR / "matches"
AGGREGATES_DIR = DATA_DIR / "aggregates"
REPORTS_DIR = PROJECT_ROOT / "reports"

# The 10 games with per-game event and tracking files, in date order.
GAME_IDS: tuple[int, ...] = (
    114243,
    114234,
    114169,
    114099,
    114086,
    178442,
    179612,
    184439,
    188630,
    191313,
)

# Keys of the dynamic events JSON, as listed in docs/data_dictionary/README.md.
EVENT_TABLES: tuple[str, ...] = (
    "possessions",
    "chances",
    "chance_players",
    "matchups",
    "shots",
    "free_throws",
    "rebounds",
    "turnovers",
    "fouls",
    "timeouts",
    "passes",
    "touches",
    "dribbles",
    "picks",
    "handoffs",
    "off_ball_screens",
    "drives",
    "isolations",
    "posts",
    "closeouts",
)


def game_data_path(game_id: int) -> Path:
    """Path to the game metadata JSON for one game."""
    return MATCHES_DIR / str(game_id) / f"{game_id}_game_data.json"


def dynamic_events_path(game_id: int) -> Path:
    """Path to the dynamic events JSON for one game."""
    return MATCHES_DIR / str(game_id) / f"{game_id}_dynamic_events.json"


def tracking_path(game_id: int) -> Path:
    """Path to the gzipped tracking JSON Lines file for one game."""
    return MATCHES_DIR / str(game_id) / f"{game_id}_tracking_data.jsonl.gz"
