"""Cross-check against Vagdevi's original outputs (results/REAL_UCI/reference_vagdevi/, copied from
her 8002_AirDrift-main.zip). Agreement checks (the ported scripts are
her own code and the H1 splits were written to follow her spec_check.py, so only the usable-row and
persistence agreement compares separately written implementations):
  * her persistence tables / spec checks vs the ported scripts on the shared exact-join table;
  * her H1 answer key (spec_check_h1.csv) vs the splits actually used by src/experiments_h1.py.
"""
from __future__ import annotations

import pandas as pd
import pytest

from src.utils import load_config, results_dir

REF_FILES = ["persistence_by_period.csv", "persistence_by_station.csv", "persistence_by_month.csv",
             "persistence_by_season.csv", "persistence_by_hour.csv", "persistence_by_pm25_level.csv",
             "persistence_by_recent_change.csv", "spec_check_h1.csv", "spec_check_h2_b1.csv",
             "spec_check_h2_b2_cells.csv", "shift_summary_stats.csv", "shift_wasserstein.csv"]


@pytest.fixture(scope="module")
def out():
    return results_dir(load_config())


@pytest.mark.parametrize("name", REF_FILES)
def test_ported_outputs_match_vagdevi_originals(out, name):
    ref, mine = out / "reference_vagdevi" / name, out / name
    if not ref.exists() or not mine.exists():
        pytest.skip(f"{name} not generated yet")
    pd.testing.assert_frame_equal(pd.read_csv(ref), pd.read_csv(mine))


def test_usable_example_counts_match_her_persistence_counts(real_table, out):
    ref = out / "reference_vagdevi" / "persistence_by_period.csv"
    if not ref.exists():
        pytest.skip("reference missing")
    r = pd.read_csv(ref).set_index("period")["n"]
    ok = real_table["ok_primary"]
    assert int((ok & (real_table.partition == "development")).sum()) == r["development"]
    assert int((ok & (real_table.partition == "final_validation")).sum()) == r["validation"]


def test_h1_run_matches_her_answer_key(out):
    ref, log = out / "reference_vagdevi" / "spec_check_h1.csv", out / "h1_purge_log.csv"
    if not ref.exists() or not log.exists():
        pytest.skip("H1 not run yet")
    key = pd.read_csv(ref).rename(columns={"n_validation": "n_validation_available"})
    mine = pd.read_csv(log)
    key_r = key[key.protocol == "R"].merge(mine[mine.protocol == "R"], on=["origin", "protocol", "seed"], suffixes=("_k", ""))
    key_c = key[key.protocol == "C"].drop(columns="seed").merge(mine[mine.protocol == "C"], on=["origin", "protocol"], suffixes=("_k", ""))
    both = pd.concat([key_r, key_c])
    assert len(both) == len(mine)
    for c in ("validation_weeks", "n_validation_available", "n_train_pool", "n_purged", "n_refit_pool", "n_future"):
        assert (both[f"{c}_k"] == both[c]).all(), c
