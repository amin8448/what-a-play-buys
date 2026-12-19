"""Write docs/output_columns.md: every column of the six command-line CSVs, with unit and source.

The descriptions live in `analytics_cup.columns`. This script runs the pipeline
on one game (tracking windows from data/cache when present), checks that the
tables have exactly the described columns in that order, and renders the
descriptions with the pandas types observed in the run.

Run: uv run python scripts/write_output_columns.py
"""

from __future__ import annotations

from analytics_cup import api, columns
from analytics_cup import tracking as tr
from analytics_cup.paths import MATCHES_DIR, PROJECT_ROOT

GAME_ID = 191313
OUT_PATH = PROJECT_ROOT / "docs" / "output_columns.md"


def main() -> None:
    res = api.analyze_game(MATCHES_DIR / str(GAME_ID), cache_dir=tr.CACHE_DIR)
    frames = columns.frames_of(res)
    problems = columns.mismatches(frames)
    if problems:
        raise SystemExit("columns differ from analytics_cup.columns:\n" + "\n".join(problems))
    OUT_PATH.write_text(columns.render_markdown(columns.dtypes_of(frames), GAME_ID), encoding="utf-8")
    print(f"wrote {OUT_PATH} ({sum(len(t.columns) for t in columns.TABLES.values())} columns in {len(columns.TABLES)} tables)")


if __name__ == "__main__":
    main()
