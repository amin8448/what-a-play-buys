"""Public interface: run the pipeline on one game folder of the SkillCorner basketball open data.

A game folder holds the three files the open-data repository ships per game:
`{gameId}_game_data.json`, `{gameId}_dynamic_events.json` and
`{gameId}_tracking_data.jsonl.gz`. Nothing here reads the configured data
directory or the list of the ten published games, so a folder copied anywhere
works on its own.

    game = load_game("data/opendata-basketball/data/matches/191313")
    c = label_chains(game)
    windows = tracking_windows(game, c)
    geo = catch_geometry(game, c, windows)
    k = contest_timing(c, windows, geo)
    shp = shape_features(c, windows)

`label_chains` returns the usable attempts plus the fouled misses (the value
sample universe, flag `usable_b` marks the attempts); the tracking features
are computed on the usable attempts, as in the reports.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analytics_cup import chains as ch
from analytics_cup import contest, geometry, io
from analytics_cup import points as pt
from analytics_cup import shape as shp
from analytics_cup import shots as sh
from analytics_cup import tracking as tr
from analytics_cup import value as vl

EVENTS_SUFFIX = "_dynamic_events.json"
GAME_DATA_SUFFIX = "_game_data.json"
TRACKING_SUFFIX = "_tracking_data.jsonl.gz"


@dataclass(frozen=True, eq=False)
class Game:
    """One game loaded from its folder: metadata, the 20 event tables and the tracking file path."""

    game_id: int
    folder: Path
    meta: dict[str, Any]
    events: dict[str, pd.DataFrame]
    home_team_id: int
    away_team_id: int
    tracking_file: Path


def _one(folder: Path, suffix: str) -> Path:
    found = sorted(folder.glob(f"*{suffix}"))
    if len(found) != 1:
        raise FileNotFoundError(f"expected one *{suffix} file in {folder}, found {len(found)}")
    return found[0]


def load_game(folder: str | Path) -> Game:
    """Load one game from a folder holding its game data, dynamic events and tracking files.

    The game id is read from the file names, which must agree. The tracking
    file is only located here; it is streamed by `tracking_windows`.
    """
    folder = Path(folder)
    files = {s: _one(folder, s) for s in (EVENTS_SUFFIX, GAME_DATA_SUFFIX, TRACKING_SUFFIX)}
    ids = {p.name[: -len(s)] for s, p in files.items()}
    if len(ids) != 1 or not next(iter(ids)).isdigit():
        raise ValueError(f"game files in {folder} do not share one numeric game id: {sorted(p.name for p in files.values())}")
    meta = io.read_game_data(files[GAME_DATA_SUFFIX])
    return Game(
        game_id=int(ids.pop()),
        folder=folder,
        meta=meta,
        events=io.read_dynamic_events(files[EVENTS_SUFFIX]),
        home_team_id=int(meta["homeTeam"]["teamId"]),
        away_team_id=int(meta["awayTeam"]["teamId"]),
        tracking_file=files[TRACKING_SUFFIX],
    )


def label_chains(game: Game) -> pd.DataFrame:
    """One row per usable attempt or fouled miss, with its chain, coverage group, shooter role and last pass.

    Columns are those of `chains.build_chains` on the `shots.build_shot_table`
    output. Player ids are not canonicalized here (`shooter_canon` equals
    `shooterId`); `shot_values` applies the alias map carried by the shooter
    rates.
    """
    s = sh.build_shot_table(game.events, aliases=io.NO_ALIASES)
    c, _ = ch.build_chains(pt.extended_sample(s), game.events)
    return c


def _usable(chains: pd.DataFrame) -> pd.DataFrame:
    return chains[chains["usable_b"]].reset_index(drop=True)


def tracking_windows(game: Game, chains: pd.DataFrame, cache_dir: str | Path | None = None) -> pd.DataFrame:
    """Tracking frames around every usable attempt, streamed once from the game's tracking file.

    Windows as in `tracking.shot_windows`, raw camera coordinates. With
    `cache_dir`, a parquet file `tracking_windows_{gameId}.parquet` is read
    when it covers every shot and written otherwise (the same format as the
    reports' cache, so that cache directory can be passed here).
    """
    w = tr.shot_windows(_usable(chains), game.events["closeouts"])
    path = Path(cache_dir) / f"tracking_windows_{game.game_id}.parquet" if cache_dir is not None else None
    if path is not None and path.exists():
        cached = pd.read_parquet(path)
        if set(w["shot_id"]) <= set(cached["shot_id"]):
            return cached[cached["shot_id"].isin(w["shot_id"])].reset_index(drop=True)
    long, _ = tr.extract_game_windows(game.game_id, w, game.home_team_id, game.away_team_id, path=game.tracking_file)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        long.to_parquet(path, index=False)
    return long


def catch_geometry(game: Game, chains: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """Defender geometry at the pass release, the catch and the shot release, one row per usable attempt."""
    return geometry.build_geometry(_usable(chains), windows, game.events["matchups"], game.events["chances"])


def contest_timing(chains: pd.DataFrame, windows: pd.DataFrame, geometry_df: pd.DataFrame | None = None, radius: float = 5.0) -> pd.DataFrame:
    """Contest arrival, margin, head start and closing features, one row per usable attempt.

    `geometry_df` (from `catch_geometry`) supplies the recovery defender; the
    features that name it are missing without it. `radius` is the primary
    contest radius in feet.
    """
    rec = geometry_df.set_index("shot_id")["rec_def"] if geometry_df is not None else None
    return contest.build_contest(_usable(chains), windows, rec, primary_r=radius)


def shape_features(chains: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """Defensive and offensive hull, key counts, trough and recovery, one row per usable attempt with a catch."""
    u = _usable(chains)
    catch = u[u["last_pass_catch_frame"].notna()]
    return shp.shape_features(shp.shape_series(catch, windows), catch)


# ---------------------------------------------------------------------------
# Value
# ---------------------------------------------------------------------------
VALUE_MODEL_FILE = "value_model.json"
THIN_SAMPLE_SHOTS = 300
THIN_SAMPLE_MESSAGE = "most chain-by-family cells fall back to the pooled value; the result is mostly mix"
log = logging.getLogger("analytics_cup")


@dataclass(eq=False)
class ValueModel:
    """Everything `shot_values` and `chain_value` need: the fitted primary make model and its context.

    `family_mean_distance` fixes the distance centering of the fit sample;
    `league_zone_rates` are the league make rates per shot family, net of the
    fit games (per-player rates are not stored; see `shooter_rates`);
    `reference` is the pooled half court of the fit sample.
    """

    make: pt.MakeModel
    family_mean_distance: dict[str, float]
    league_zone_rates: dict[str, float]
    ft_rate: float
    and_one: dict[str, float]
    reference: vl.Reference
    meta: dict[str, Any]

    def league_rates(self) -> pt.ZoneRates:
        """Shooter rates with every shooter at the league rate."""
        return pt.ZoneRates.league_only(self.league_zone_rates)

    def to_dict(self) -> dict[str, Any]:
        r = self.reference
        return {
            "meta": self.meta,
            "make_model": self.make.to_dict(),
            "family_mean_distance": self.family_mean_distance,
            "league_zone_rates": self.league_zone_rates,
            "free_throw_rate": self.ft_rate,
            "and_one_rates": self.and_one,
            "reference": {
                "shots": r.shots,
                "shares": r.shares,
                "count": r.count,
                "own": r.own,
                "std": r.std,
                "rest_linear_predictor": {f: [float(v) for v in a] for f, a in r.rest.items()},
            },
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ValueModel:
        r = d["reference"]
        ref = vl.Reference(
            rest={f: np.array(v, dtype=float) for f, v in r["rest_linear_predictor"].items()},
            own=r["own"],
            std=r["std"],
            count=r["count"],
            shares=r["shares"],
            shots=r["shots"],
        )
        return cls(
            pt.MakeModel.from_dict(d["make_model"]),
            d["family_mean_distance"],
            d["league_zone_rates"],
            d["free_throw_rate"],
            d["and_one_rates"],
            ref,
            d["meta"],
        )

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1) + "\n", encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> ValueModel:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def load_value_model(path: str | Path | None = None) -> ValueModel:
    """The value model shipped with the package (fitted on the ten open-data games), or one saved at `path`."""
    if path is None:
        return ValueModel.from_dict(json.loads(resources.files("analytics_cup").joinpath(VALUE_MODEL_FILE).read_text(encoding="utf-8")))
    return ValueModel.from_json(path)


def _games_under(data_root: Path) -> list[Game]:
    return [load_game(p) for p in sorted((Path(data_root) / "matches").iterdir()) if p.is_dir()]


def shooter_rates(data_root: str | Path) -> pt.ZoneRates:
    """Per-shooter zone make rates from the season aggregates under `data_root`, net of its games.

    `data_root` is the open-data `data` folder (holding `aggregates/`,
    `matches/` and `player_id_aliases.csv`). Each shooter's season rate in the
    zone matching the shot family has the attempts and makes of every game
    under `matches/` removed, with the league rate below 20 net attempts.
    Remaining gap: a game that is inside the season aggregates but not under
    `matches/` has its own shots counted in its shooters' rates.
    """
    aliases = io.load_player_aliases(data_root)
    s = pd.concat([sh.build_shot_table(g.events, aliases=aliases) for g in _games_under(data_root)], ignore_index=True)
    zr = pt.zone_rates(io.load_aggregates("shots", data_root), s, aliases=aliases)
    zr.aliases = aliases
    return zr


def _with_contest(chains: pd.DataFrame, contest_df: pd.DataFrame) -> pd.DataFrame:
    k = contest_df[["shot_id", "gap_catch", "stoppage_in_span"]].rename(columns={"shot_id": "id"})
    return chains.merge(k, on="id", how="left")


def fit_value_model(data_root: str | Path, cache_dir: str | Path | None = None) -> ValueModel:
    """Refit the value model on every game under `data_root` (the design 06 fit, primary specification).

    Streams each game's tracking file unless `cache_dir` holds its windows.
    """
    aliases = io.load_player_aliases(data_root)
    games = _games_under(data_root)
    shots_all, labeled, free_throws = [], [], []
    for g in games:
        s = sh.build_shot_table(g.events, aliases=aliases)
        c, _ = ch.build_chains(pt.extended_sample(s), g.events)
        k = contest.build_contest(_usable(c), tracking_windows(g, c, cache_dir))
        shots_all.append(s)
        labeled.append(_with_contest(c, k))
        free_throws.append(g.events["free_throws"])
    zr = pt.zone_rates(io.load_aggregates("shots", data_root), pd.concat(shots_all, ignore_index=True), aliases=aliases)
    ft_rate, _, _ = pt.free_throw_rate(pd.concat(free_throws, ignore_index=True))
    d = pt.value_sample(pd.concat(labeled, ignore_index=True), zr)
    means = d.groupby("family")["distance"].mean().to_dict()
    att = d[d["outcome5"] != "foul drawn"]
    andone = pt.and_one_rates(att)
    make = pt.fit_make(att, pt.PRIMARY_SPEC)
    a, f = vl.scored(make, d, ft_rate, andone)
    meta = {
        "description": "Primary make model (structural, pooled slopes) and pooled half-court reference, design 06.",
        "games": [g.game_id for g in games],
        "attempts": len(att),
        "fouled_misses": int((d["outcome5"] == "foul drawn").sum()),
        "min_cell_shots": vl.MIN_CELL_SHOTS,
    }
    return ValueModel(make, {k: float(v) for k, v in means.items()}, dict(zr.league), float(ft_rate), dict(andone), vl.reference_from(a, f, ft_rate, andone), meta)


def shot_values(chains: pd.DataFrame, contest_df: pd.DataFrame, model: ValueModel | None = None, rates: pt.ZoneRates | None = None) -> pd.DataFrame:
    """Make probability and expected points per shot in the value sample (half court).

    `chains` from `label_chains` and `contest_df` from `contest_timing` (one
    game or several concatenated). `model` defaults to the packaged model and
    `rates` to the league rates (`shooter_rates` for per-shooter rates).
    Fouled misses have no make probability; their expected points are the
    free throws. `closest_def_dist_sc` is SkillCorner's `closestDefDist` at
    the release, the observed release gap of the make model; the tracking
    release gap is `gap_rel` in `contest_timing`.
    """
    model = model or load_value_model()
    rates = rates or model.league_rates()
    c = _with_contest(chains, contest_df)
    if rates.aliases is not None:
        c["shooter_canon"] = io.canonical_player_id(c["shooterId"], rates.aliases)
    d = pt.value_sample(c, rates, model.family_mean_distance)
    att, fouls = vl.scored(model.make, d, model.ft_rate, model.and_one)
    att = att.assign(p_make=1 / (1 + np.exp(-(att["_a"] + att["_b"]))))
    out = pd.concat([att, fouls]).sort_index()
    keep = ["id", "gameId", "chain_coarse", "coverage_group", "shooter_role", "outcome5", "family", "distance", "gap_catch", "gap_rel", "zone_rate", "zone_fallback"]
    renamed = {"gap_rel": "closest_def_dist_sc", "_ep": "expected_points", "_a": "lp_rest", "_b": "lp_open"}
    return out[keep + ["p_make", "_ep", "_a", "_b"]].rename(columns=renamed).reset_index(drop=True)


def chain_value(values: pd.DataFrame, model: ValueModel | None = None) -> pd.DataFrame:
    """Created-shot value per chain and its mix, openness and other parts against the model's pooled half court.

    `values` from `shot_values`. One row per chain present, plus the reference
    row `pooled (model reference)`. `cells_pooled` counts the chain's outcomes
    whose cell has fewer than `value.MIN_CELL_SHOTS` shots and takes the pooled
    value. Below 300 shots a warning is logged: most cells then fall back to the
    pooled value and the result is mostly mix.
    """
    model = model or load_value_model()
    if len(values) < THIN_SAMPLE_SHOTS:
        log.warning("chain_value: %d shots (under %d): %s", len(values), THIN_SAMPLE_SHOTS, THIN_SAMPLE_MESSAGE)
    d = values.rename(columns={"expected_points": "_ep", "lp_rest": "_a", "lp_open": "_b"})
    att, fouls = d[d["outcome5"] != "foul drawn"], d[d["outcome5"] == "foul drawn"]
    chains = [c for c in vl.CHAIN_ORDER if c in set(d["chain_coarse"])]
    ref = model.reference
    tables = vl.chain_tables(att, fouls, chains, ref, model.ft_rate, model.and_one)
    vt = vl.value_table(d, tables, chains, ref)
    parts = pd.DataFrame([vl.decompose(d, tables, vt, c, "pooled", ref.shares) for c in chains], index=chains)
    small = (tables["count"].loc[chains, pt.OUTCOMES] < vl.MIN_CELL_SHOTS).sum(axis=1).rename("cells_pooled")
    out = vt.join(parts).join(small)
    out["cells_pooled"] = out["cells_pooled"].astype("Int64")
    return out.rename(index={"pooled": "pooled (model reference)"}).rename_axis("chain").reset_index()


@dataclass(eq=False)
class GameResult:
    """Every table `analyze_game` produces for one game."""

    game: Game
    chains: pd.DataFrame
    geometry: pd.DataFrame
    contest: pd.DataFrame
    shape: pd.DataFrame
    shot_values: pd.DataFrame
    chain_value: pd.DataFrame


def analyze_game(folder: str | Path, model: ValueModel | None = None, rates: pt.ZoneRates | None = None, cache_dir: str | Path | None = None) -> GameResult:
    """Run the whole pipeline on one game folder; see the module docstring for each step."""
    game = load_game(folder)
    c = label_chains(game)
    windows = tracking_windows(game, c, cache_dir)
    geo = catch_geometry(game, c, windows)
    k = contest_timing(c, windows, geo)
    sv = shot_values(c, k, model, rates)
    return GameResult(game, c, geo, k, shape_features(c, windows), sv, chain_value(sv, model))
