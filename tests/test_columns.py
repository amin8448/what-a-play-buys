"""The column registry against the pipeline's output, docs/output_columns.md, and the command-line summary."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analytics_cup import api, cli, columns
from analytics_cup import tracking as tr
from analytics_cup.paths import GAME_IDS, MATCHES_DIR, PROJECT_ROOT

HELD_OUT = 191313  # the game scripts/write_output_columns.py runs on
DOC = PROJECT_ROOT / "docs" / "output_columns.md"
HAVE_DATA = (MATCHES_DIR / str(HELD_OUT)).exists() and all(tr.cache_path(g).exists() for g in GAME_IDS)
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="SkillCorner data or tracking cache not present")


def test_registry_covers_the_cli_tables() -> None:
    assert tuple(columns.TABLES) == cli.TABLES


def test_every_column_has_unit_source_and_meaning() -> None:
    for name, t in columns.TABLES.items():
        assert t.grain and t.function and hasattr(api, t.function), name
        for col, spec in t.columns.items():
            assert spec.unit and spec.source and spec.meaning, f"{name}.{col}"
            assert "|" not in spec.meaning + spec.source + spec.unit, f"{name}.{col} would break the Markdown table"


def test_mismatches_reports_new_and_missing_columns() -> None:
    frames = {name: pd.DataFrame(columns=list(t.columns)) for name, t in columns.TABLES.items()}
    assert columns.mismatches(frames) == []
    frames["contest"] = frames["contest"].assign(extra=1).drop(columns="gap_catch")
    (msg,) = columns.mismatches(frames)
    assert msg.startswith("contest:") and "extra" in msg and "gap_catch" in msg


@pytest.fixture(scope="module")
def held_out() -> api.GameResult:
    return api.analyze_game(MATCHES_DIR / str(HELD_OUT), cache_dir=tr.CACHE_DIR)


@needs_data
def test_pipeline_writes_the_described_columns(held_out) -> None:
    assert columns.mismatches(columns.frames_of(held_out)) == []


@needs_data
def test_doc_is_current(held_out) -> None:
    frames = columns.frames_of(held_out)
    assert DOC.read_text(encoding="utf-8") == columns.render_markdown(columns.dtypes_of(frames), HELD_OUT), "rerun scripts/write_output_columns.py"


@needs_data
def test_shot_values_release_gap_is_skillcorner(held_out) -> None:
    """shot_values carries SkillCorner's closestDefDist; contest.gap_rel is the tracking release gap."""
    sv = held_out.shot_values.set_index("id")
    assert "gap_rel" not in sv.columns
    sc = held_out.chains.set_index("id").loc[sv.index, "closestDefDist"]
    np.testing.assert_array_equal(sv["closest_def_dist_sc"].to_numpy(), sc.to_numpy())
    k = held_out.contest.set_index("shot_id")
    shared = sv.index.intersection(k.index)
    assert len(shared) > 50
    assert (sv.loc[shared, "closest_def_dist_sc"] - k.loc[shared, "gap_rel"]).abs().median() < 0.01


def test_summary_prints_na_for_thin_chains() -> None:
    cv = pd.DataFrame(
        {
            "chain": ["pick", "handoff", "pass_other", "pooled (model reference)"],
            "shots": [40, 12, 9, 1130],
            "V_own": [1.05, 0.98, 1.10, 1.06],
            "mix": [0.01, -0.02, 0.03, np.nan],
            "openness": [-0.004, 0.002, 0.01, np.nan],
            "other": [0.0001, -0.01, -0.02, np.nan],
            "cells_pooled": pd.array([2, 5, 5, pd.NA], dtype="Int64"),
        }
    )
    show = cli.value_summary(cv).set_index("chain")
    assert list(show.loc["pass_other", ["mix", "openness", "other"]]) == ["n/a", "n/a", "n/a"]
    assert list(show.loc["handoff", ["mix", "openness", "other"]]) == ["-0.020", "pooled", "pooled"]
    assert list(show.loc["pick", ["mix", "openness", "other"]]) == ["+0.010", "-0.004", "+0.000"]
    assert list(show.loc["pooled (model reference)", ["mix", "openness", "other"]]) == ["", "", ""]
    assert show.loc["pass_other", "V"] == "1.100"
