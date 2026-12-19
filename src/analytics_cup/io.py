"""Loaders for the SkillCorner event, metadata and aggregate files.

Tracking data is deliberately not loaded here; it gets its own module once
the event audit is done.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd

from analytics_cup.paths import (
    AGGREGATES_DIR,
    DATA_DIR,
    EVENT_TABLES,
    GAME_IDS,
    dynamic_events_path,
    game_data_path,
)

AGGREGATE_FILES = {
    "shots": "acb_shotsaggregates_20252026.csv",
    "drives": "acb_drivesaggregates_20252026.csv",
    "picks": "acb_picksaggregates_20252026.csv",
}


def load_game_data(game_id: int) -> dict[str, Any]:
    """Return the raw game metadata object (rosters, ids, tip-off)."""
    return read_game_data(game_data_path(game_id))


def read_game_data(path: Path) -> dict[str, Any]:
    """Read one `{gameId}_game_data.json` file from any location."""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def load_matches() -> pd.DataFrame:
    """Return data/matches.json as one row per game with flat team columns."""
    with open(DATA_DIR / "matches.json", encoding="utf-8") as fh:
        rows = json.load(fh)
    out = pd.json_normalize(rows)
    return out.rename(columns={"id": "gameId"})


def load_dynamic_events(game_id: int) -> dict[str, pd.DataFrame]:
    """Return every event table for one game as a DataFrame keyed by table name.

    Type fixes applied on load, all documented in the data dictionary:
    `closeouts.touchWallClock` arrives as a string and is cast to int.
    Missing tables are returned as empty DataFrames so callers can concatenate.
    """
    return read_dynamic_events(dynamic_events_path(game_id))


def read_dynamic_events(path: Path) -> dict[str, pd.DataFrame]:
    """Read one `{gameId}_dynamic_events.json` file from any location (see `load_dynamic_events`)."""
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    tables: dict[str, pd.DataFrame] = {}
    for name in EVENT_TABLES:
        df = pd.DataFrame(raw.get(name, []))
        if name == "closeouts" and "touchWallClock" in df.columns:
            df["touchWallClock"] = pd.to_numeric(df["touchWallClock"]).astype("Int64")
        tables[name] = df
    unexpected = set(raw) - set(EVENT_TABLES)
    if unexpected:
        raise ValueError(f"{path.name} has undocumented event keys: {sorted(unexpected)}")
    return tables


def load_all_events(
    table: str, game_ids: Iterable[int] = GAME_IDS
) -> pd.DataFrame:
    """Concatenate one event table across games."""
    frames = [load_dynamic_events(g)[table] for g in game_ids]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def load_all_games(
    game_ids: Iterable[int] = GAME_IDS,
) -> dict[str, pd.DataFrame]:
    """Load every event table for every game in one pass, concatenated per table."""
    per_game = {g: load_dynamic_events(g) for g in game_ids}
    out: dict[str, pd.DataFrame] = {}
    for name in EVENT_TABLES:
        frames = [t[name] for t in per_game.values() if not t[name].empty]
        out[name] = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return out


def load_aggregates(kind: str, data_root: Path | None = None) -> pd.DataFrame:
    """Load one season aggregate CSV: 'shots', 'drives' or 'picks'.

    Rows are per player-team-season. Players who changed teams have an extra
    row with `team_name == 'total'` and empty `team_id`; the loader marks it
    in `is_total_row` so callers never sum both. `data_root` overrides the
    configured data directory (the folder holding `aggregates/`).
    """
    directory = AGGREGATES_DIR if data_root is None else Path(data_root) / "aggregates"
    df = pd.read_csv(directory / AGGREGATE_FILES[kind])
    # 684-column CSVs trip the pandas fragmentation warning on any column insert.
    return pd.concat([df, df["team_name"].eq("total").rename("is_total_row")], axis=1)


def load_player_aliases(data_root: Path | None = None) -> pd.DataFrame:
    """Load the duplicate player id map (`player_id` -> `canonical_player_id`)."""
    return pd.read_csv((DATA_DIR if data_root is None else Path(data_root)) / "player_id_aliases.csv")


NO_ALIASES = pd.DataFrame({"player_id": pd.Series(dtype="int64"), "canonical_player_id": pd.Series(dtype="int64")})


def canonical_player_id(ids: pd.Series, aliases: pd.DataFrame | None = None) -> pd.Series:
    """Map player ids to their canonical id; ids without an alias pass through."""
    if aliases is None:
        aliases = load_player_aliases()
    mapping = dict(zip(aliases["player_id"], aliases["canonical_player_id"]))
    return ids.map(lambda x: mapping.get(x, x))


def roster_names(game_ids: Iterable[int] = GAME_IDS) -> pd.DataFrame:
    """Player id to name for every player on a roster in the given games."""
    rows = []
    for g in game_ids:
        gd = load_game_data(g)
        for side in ("homeTeam", "awayTeam"):
            for p in gd[side]["players"]:
                rows.append(
                    {
                        "playerId": p["playerId"],
                        "name": f"{p['firstName']} {p['lastName']}".strip(),
                        "teamId": gd[side]["teamId"],
                    }
                )
    return pd.DataFrame(rows).drop_duplicates("playerId").reset_index(drop=True)
