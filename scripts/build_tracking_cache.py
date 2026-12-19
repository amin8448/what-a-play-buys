"""Build the tracking window cache for the usable_b shot sample.

Streams each game's tracking file once and writes data/cache/tracking_windows_{gameId}.parquet.
Safe to rerun: games already cached are skipped unless --force is given.

Run: uv run python scripts/build_tracking_cache.py [--force]
"""

from __future__ import annotations

import sys

from analytics_cup import chains, io
from analytics_cup import shots as sh
from analytics_cup import tracking as tr


def usable_shots() -> tuple:
    """Return (usable_b shots, closeouts, rosters) from the event files."""
    ev = io.load_all_games()
    s = sh.build_shot_table(ev)
    s = s[s["usable_b"]].reset_index(drop=True)
    s, _ = chains.build_chains(s, ev)  # adds last_pass_frame for the window start
    rosters = {}
    for g in tr.GAME_IDS:
        gd = io.load_game_data(g)
        rosters[g] = (gd["homeTeam"]["teamId"], gd["awayTeam"]["teamId"])
    return s, ev["closeouts"], rosters


def main() -> None:
    force = "--force" in sys.argv
    s, closeouts, rosters = usable_shots()
    stats = tr.build_cache(s, closeouts, rosters, force=force)
    print(stats.to_string(index=False))
    print(f"total rows {int(stats['rows'].sum())}, total MB {stats['bytes'].sum() / 1e6:.1f}")


if __name__ == "__main__":
    main()
