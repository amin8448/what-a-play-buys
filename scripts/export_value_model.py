"""Fit the primary value model on the ten open-data games and write it into the package.

Writes src/analytics_cup/value_model.json, the model `analytics_cup.load_value_model()`
returns by default: make-model coefficients, stage-1 coefficients, distance
centering, league zone rates, free-throw and and-one rates, and the pooled
half-court reference. No per-player rates are stored.

Run: uv run python scripts/export_value_model.py
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from pathlib import Path

from analytics_cup import api
from analytics_cup import tracking as tr
from analytics_cup.paths import DATA_DIR

OUT = Path(api.__file__).with_name(api.VALUE_MODEL_FILE)


def main() -> None:
    model = api.fit_value_model(DATA_DIR, cache_dir=tr.CACHE_DIR)
    model.to_json(OUT)
    m = model.meta
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.1f} kB): {len(m['games'])} games, {m['attempts']} attempts, {m['fouled_misses']} fouled misses")


if __name__ == "__main__":
    main()
