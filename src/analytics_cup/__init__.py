"""Shot quality on SkillCorner ACB broadcast tracking data.

Chain labels, catch geometry, contest timing, defensive shape and created-shot
value for one game folder of the SkillCorner basketball open data
(`analyze_game`, or the command line `analytics-cup GAME_FOLDER`). Every
column of the six output tables, with its unit and source, is described in
`analytics_cup.columns` and listed in docs/output_columns.md.
"""

from analytics_cup.api import (
    Game,
    GameResult,
    ValueModel,
    analyze_game,
    catch_geometry,
    chain_value,
    contest_timing,
    fit_value_model,
    label_chains,
    load_game,
    load_value_model,
    shape_features,
    shooter_rates,
    shot_values,
    tracking_windows,
)
from analytics_cup.cli import main
from analytics_cup.paths import DATA_DIR, GAME_IDS

__all__ = [
    "DATA_DIR",
    "GAME_IDS",
    "Game",
    "GameResult",
    "ValueModel",
    "analyze_game",
    "catch_geometry",
    "chain_value",
    "contest_timing",
    "fit_value_model",
    "label_chains",
    "load_game",
    "load_value_model",
    "main",
    "shape_features",
    "shooter_rates",
    "shot_values",
    "tracking_windows",
]
