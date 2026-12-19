"""Rebuild everything: the tracking cache, the audits, the design reports, the packaged value model, every figure and animation.

Steps run in dependency order, each in its own process, with BLAS threads
pinned to one (the bootstraps refit many small models, where multithreading
only adds contention). A timing line is printed per step and the run stops at
the first failure.

Requires the SkillCorner open data under data/opendata-basketball (see the
README). The tracking cache under data/cache is reused if present; delete it
to rebuild from the raw tracking files.

Run: uv run python scripts/run_all.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

STEPS: list[tuple[str, list[str]]] = [
    ("tracking cache", ["scripts/build_tracking_cache.py"]),
    ("audit 01, events", ["scripts/audit_01_events.py"]),
    ("audit 02, tracking", ["scripts/audit_02_tracking.py"]),
    ("design 01, chains", ["scripts/design_01_chains.py"]),
    ("design 02, geometry", ["scripts/design_02_geometry.py"]),
    ("design 03, contest", ["scripts/design_03_contest.py"]),
    ("design 04, shape", ["scripts/design_04_shape.py"]),
    ("design 05, components", ["scripts/design_05_components.py"]),
    ("design 06, value", ["scripts/design_06_value.py"]),
    ("value model export", ["scripts/export_value_model.py"]),  # packaged src/analytics_cup/value_model.json
    ("figure: closing defender", ["scripts/fig_closing_defender.py"]),
    ("figure: defensive shape", ["scripts/fig_defensive_shape.py"]),
    ("figure: contest incidence", ["scripts/fig_contest_incidence.py"]),
    (
        "figure: value decomposition",
        ["scripts/fig_value_decomposition.py"],
    ),  # reads design 06 output
    (
        "figure: README 1",
        ["scripts/fig_readme_1.py"],
    ),  # reads the closing-defender series
    ("animations, report captions", ["scripts/anim_play.py", "--mode", "report"]),
    ("animations, video captions", ["scripts/anim_play.py", "--mode", "video"]),
    ("dependency table", ["scripts/write_dependencies.py"]),
    ("output columns", ["scripts/write_output_columns.py"]),  # docs/output_columns.md
]


def main() -> None:
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONWARNINGS": "ignore",
    }
    start = time.perf_counter()
    for name, args in STEPS:
        t0 = time.perf_counter()
        res = subprocess.run(
            [sys.executable, *args],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        dt = time.perf_counter() - t0
        if res.returncode != 0:
            print(
                f"FAILED  {name} after {dt:.1f} s\n{res.stdout[-2000:]}\n{res.stderr[-4000:]}"
            )
            raise SystemExit(res.returncode)
        print(f"{dt:7.1f} s  {name}", flush=True)
        for line in res.stdout.splitlines():
            if line.startswith("ffmpeg:"):  # anim_play.py says whether the MP4s were written or skipped
                print(f"{'':11}{line}", flush=True)
    print(f"{time.perf_counter() - start:7.1f} s  total")


if __name__ == "__main__":
    main()
