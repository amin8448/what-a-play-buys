"""Command line: `analytics-cup GAME_FOLDER` runs the pipeline on one game and writes one CSV per table.

The columns of each CSV, with units and sources, are described in
`analytics_cup.columns` and listed in docs/output_columns.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from analytics_cup import api
from analytics_cup import points as pt

TABLES = ("chains", "geometry", "contest", "shape", "shot_values", "chain_value")
MIN_PARTS_SHOTS = 10  # a chain with fewer shots in the game prints n/a for mix, openness and other
COLUMNS_NOTE = (
    "Every column of the six CSVs, with its unit and source, is described in docs/output_columns.md "
    "(generated from the module analytics_cup.columns)."
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="analytics-cup",
        description="Chain labels, catch geometry, contest timing, defensive shape and created-shot value for one game "
        "of the SkillCorner basketball open data. Writes " + ", ".join(f"{t}.csv" for t in TABLES) + ".",
        epilog=COLUMNS_NOTE,
    )
    p.add_argument("game_folder", type=Path, help="folder with {gameId}_game_data.json, _dynamic_events.json and _tracking_data.jsonl.gz")
    p.add_argument("--out", type=Path, default=None, help="output folder (default: ./analytics_cup_{gameId})")
    p.add_argument("--cache", type=Path, default=None, help="folder for the tracking window parquet (read if present, written otherwise)")
    p.add_argument("--data-root", type=Path, default=None, help="open-data `data` folder; per-shooter zone rates from its season aggregates (league rates otherwise)")
    return p.parse_args(argv)


def value_summary(cv: pd.DataFrame) -> pd.DataFrame:
    """The created-shot value table as printed: V, its three parts and the pooled cells per chain (`chain_value` output).

    A chain with fewer than `MIN_PARTS_SHOTS` shots shows n/a for mix,
    openness and other. A chain whose five outcome cells all take the pooled
    value shows `pooled` for openness and other: only its mix is estimated.
    """
    show = pd.DataFrame({"chain": cv["chain"], "shots": cv["shots"], "V": cv["V_own"].map("{:.3f}".format)})
    all_pooled = (cv["cells_pooled"] == len(pt.OUTCOMES)).fillna(False).to_numpy()
    few = (cv["shots"] < MIN_PARTS_SHOTS).to_numpy()
    for col in ("mix", "openness", "other"):
        show[col] = cv[col].map(lambda v: "" if pd.isna(v) else f"{(v if abs(v) >= 5e-4 else 0.0):+.3f}")
        if col != "mix":
            show.loc[all_pooled, col] = "pooled"
        show.loc[few, col] = "n/a"
    show["cells pooled"] = cv["cells_pooled"].map(lambda v: "" if pd.isna(v) else f"{int(v)} of {len(pt.OUTCOMES)}")
    return show


def summary(res: api.GameResult, rates_note: str) -> str:
    """Plain-text summary of one game's results."""
    g, c, cv = res.game, res.chains, res.chain_value
    lines = [
        f"game {g.game_id}: {g.meta['homeTeam']['teamName']} v {g.meta['awayTeam']['teamName']}, {g.meta.get('date', '')[:10]}",
        f"shots: {int(c['usable_b'].sum())} usable attempts, {int((~c['usable_b']).sum())} fouled misses; value sample {len(res.shot_values)} (half court)",
        f"shooter rates: {rates_note}",
        "created-shot value, points per shot, parts against the ten-game half-court reference:",
    ]
    lines.append(value_summary(cv).to_string(index=False))
    if (cv["shots"] < MIN_PARTS_SHOTS).any():
        lines.append(f"n/a: fewer than {MIN_PARTS_SHOTS} shots of the chain in this game, too few to split its value into parts.")
    if len(res.shot_values) < api.THIN_SAMPLE_SHOTS:
        lines.append(f"warning: {len(res.shot_values)} shots (under {api.THIN_SAMPLE_SHOTS}): {api.THIN_SAMPLE_MESSAGE}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """Entry point registered in pyproject as `analytics-cup`."""
    args = parse_args(argv)
    rates = api.shooter_rates(args.data_root) if args.data_root else None
    res = api.analyze_game(args.game_folder, rates=rates, cache_dir=args.cache)
    out = args.out or Path(f"analytics_cup_{res.game.game_id}")
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name in TABLES:
        df: pd.DataFrame = getattr(res, name)
        df.to_csv(out / f"{name}.csv", index=False)
        written.append(f"{name}.csv ({len(df)})")
    note = f"per shooter, from {args.data_root}" if args.data_root else "league rates for every shooter (pass --data-root for per-shooter rates)"
    print(summary(res, note))
    print(f"wrote {out}/: " + ", ".join(written))


if __name__ == "__main__":
    main()
