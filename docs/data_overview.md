# Data overview

The SkillCorner basketball open data, organized the way the repository is, with what each part means, how the parts connect, and what this project builds on top. Counts are for the 10 published games unless stated; they come from reports/audit_01_events.md and reports/audit_02_tracking.md.

## The files

```
data/
  aggregates/                       3 CSVs, season roll-ups per player, 293 games
  matches.json                      the 10 games: ids, teams, dates, scores
  player_id_aliases.csv             9 players who appear under two ids
  matches/<gameId>/
    <gameId>_game_data.json         rosters and game metadata (2 KB)
    <gameId>_dynamic_events.json    every event of the game (3.5 MB)
    <gameId>_tracking_data.jsonl.gz positions at 25 fps (30 to 46 MB, Git LFS)
docs/                               primer, known issues, data dictionary (one page per table)
```

Ten games, one folder each. Everything downstream comes from those three files per game plus the aggregates.

## Layer 1: tracking (`tracking_data.jsonl.gz`)

One line per video frame, 25 per second, about 147,000 lines per game. Each line holds the frame index, the wall clock in milliseconds, the game clock, the shot clock, the period, two lists of five players (home and away) and the ball. Each player has an `xyz` position in feet with the origin at center court, a speed, a jersey, a `playerId`, `isDetected` (1 if the camera saw him, 0 if his position is extrapolated) and `predError` (a 90% error bound in feet: about 0.9 ft when detected, 4.4 to 5.2 ft when not).

Two things to know. About half the frames are dead time (timeouts, free throws, breaks) and carry empty player lists. And the coordinates are in the camera's frame: x runs left to right across the broadcast picture. The events use a different convention, the offense's hoop always at negative x, and `possessions.leftHoop` tells you which way to rotate. The rotation was verified to within 0.3 ft on every shot (audit 02).

Tracking error. `predError` is SkillCorner's per-position bound: in 90% of cases the position is within `predError` feet of ground truth. The figures this project uses, about 0.9 ft for detected positions and 4.4 to 5.2 ft for extrapolated ones, are SkillCorner's own summaries of that field over the 10 games, as given in the data dictionary (`docs/data_dictionary/tracking_data.md`) and the repository README: across all positions the mean is 1.5 to 1.9 ft per game, with a 95th percentile of 4.9 to 6.3 ft. They are averages of a 90% bound, not mean errors. Audit 02 summarizes the same field on the shot windows (reports/audit_02_tracking.md, section 4). The tracking gives one point per player (x and y; z is always 0) and one for the ball, so the data has no hand or pose information.

## Layer 2: events (`dynamic_events.json`)

One JSON object with 20 keys, each a list of records. Four kinds of table.

Structure. `possessions` (one team has the ball; 1,564 in the 10 games) contain `chances` (one scoring opportunity; 2,055; an offensive rebound starts a new chance in the same possession). Chances carry the lineups on court, how the chance started (inbound, rebound, turnover), how it ended, the transition flag, and the quality flags `qualityIndex` (0 to 5) and `usable`. `chance_players` has a row per player per chance with his position at the shot, at the rim and at the rebound. `matchups` says who guarded whom as time intervals within a chance, including switches.

Ball movement. `touches` (6,662): every time a player holds the ball, with start and end, dribbles, the defender assigned to him, and what the touch ended in. `passes` (4,786) and `dribbles` (13,962) sit inside touches.

Outcomes. `shots` (1,459), `free_throws`, `rebounds`, `turnovers`, `fouls`, `timeouts`. A shot carries the shooter, location and region, distance, shot type, whether it was a catch-and-shoot, the closest defender's id and distance at release, the contest level, the release time, SkillCorner's own `shotQuality` score, and the outcome.

Action markings. These are what make the dataset unusual. SkillCorner's models have detected `picks` (1,520), `handoffs` (417), `off_ball_screens` (1,103), `drives` (660), `isolations` (180), `posts` (105) and `closeouts` (601). Each names the players involved and their defenders, and for screens the coverage the defense used (over, under, switch, blitz, ice on the handler; show, soft, switch on the screener). Drives say whether the handler blew by his man and how the drive ended. Closeouts give the defender's distance at the pass, at the start of his closeout and at its end.

How they join. Every record carries `gameId`, `chanceId` and `possessionId`. Most actions also carry a `touchId`, the touch during which they happened, which is how a pick is tied to a shot when the same player shoots. There is no direct key from a shot to the pick or drive that produced it; that link is rebuilt from the chance and the frame order in `src/analytics_cup/chains.py`.

Quirks. Fouled misses are recorded as shots but are not field goal attempts. `contestLevel = blocked` is decided by the outcome. `passes.toReceiverId` holds the defender who intercepted, not the receiver. `closeouts.touchWallClock` is a string. Nine players have two ids (`player_id_aliases.csv`). Details in the data repository's docs/KNOWN_ISSUES.md.

## Layer 3: season aggregates (`data/aggregates/`)

Three CSVs, one row per player per team per season, offense only, 293 of the 327 games. Shots: attempts and makes by contest level, by zone, by 14 shot types, catch-and-shoot versus off the dribble. Drives: by how they started and ended. Picks: handler and screener production by coverage faced, direct picks only. Traded players have an extra "total" row, so never sum both. The 10 event games are inside the 293. This layer gives shooter skill with real sample sizes; the 10 games cannot (nine players have 15 or more usable shots).

## One play through all three layers

The Steinbergs three from game 114243. In `chances`: `chance-114243-1-8`, started from a dead-ball inbound, ended `FGM3`, quality 5. In the events, in frame order: Obasohan's touch and dribbles, a pick at frame 5902 with coverage over on the handler and show on the screener, a pass to Perez, Perez's pass to Steinbergs at 5962, a closeout by Steinbergs' defender starting at that same frame from 13.9 ft, Steinbergs' touch at 5982, the shot at 6005 with `closestDefDist` 5.0 and contest level average. In the tracking, frames 5900 to 6005 show the defender leaving the paint, the pass in the air for 0.8 s, and the gap closing from 14 ft to 5 ft. In the aggregates, Steinbergs' season three-point rate. The labeller reads the play as `pick_kick`, third-player shooter, coverage over-show, hold time 0.92 s.

## What this project builds on top

- `chains.py` turns the events into one row per shot with the ordered chain of actions, the coverage, the shooter's role and the last pass (reports/design_01_chains.md).
- `geometry.py` reads the tracking at three moments, pass release, catch and shot release, for the shooter and his defenders (reports/design_02_geometry.md).
- `contest.py` measures when a defender arrives after the catch, censored at the release (reports/design_03_contest.md).
- `shape.py` measures the defense's convex hull and key occupancy through the play (reports/design_04_shape.md).
- `tracking.py` caches the tracking windows around each shot under data/cache/ (not committed).
