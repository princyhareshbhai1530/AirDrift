"""Shared fixtures. Synthetic data live in pytest tmp dirs; real-data tests read the processed
pre-test model table (never locked-test rows) and are skipped if it has not been built."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src import features as F
from src.utils import load_config


@pytest.fixture
def tmp_cfg(tmp_path):
    """Default config with every output path redirected into a temp dir."""
    cfg = load_config(overrides={"paths": {
        "raw_dir": str(tmp_path / "raw"), "processed_dir": str(tmp_path / "processed"),
        "results_dir": str(tmp_path / "results"), "freeze_file": str(tmp_path / "experiment_freeze.json"),
        "experiment_log": str(tmp_path / "EXPERIMENT_LOG.md")}})
    return cfg


def synthetic_raw(cfg, start="2014-01-06 00:00", hours=24 * 21, stations=("A", "B"), drop=()):
    """Raw rows whose PM2.5 encodes (station, hour index): A -> 1000 + i, B -> 5000 + i.
    `drop` = list of (station, timestamp) rows to delete (missing-hour cases)."""
    times = pd.date_range(start, periods=hours, freq="h")
    rows = []
    for si, st in enumerate(stations):
        base = 1000 + 4000 * si
        for i, t in enumerate(times):
            r = {"station": st, "time": t}
            for v in cfg["features"]["current_numeric"]:
                r[v] = float(base + i)
            r["wd"] = "N" if i % 2 else "S"
            rows.append(r)
    raw = pd.DataFrame(rows)
    raw["station"] = raw["station"].astype("str")
    raw["wd"] = raw["wd"].astype("str")
    for st, t in drop:
        raw = raw.loc[~((raw["station"] == st) & (raw["time"] == pd.Timestamp(t)))]
    return raw.reset_index(drop=True)


def decode(v, station):
    base = 1000 if station == "A" else 5000
    return v - base  # hour index


@pytest.fixture(scope="session")
def real_cfg():
    return load_config()


@pytest.fixture(scope="session")
def real_table(real_cfg):
    p = F.processed_table_path(real_cfg)
    if not p.exists():
        pytest.skip("processed model table not built (run python -m src.features)")
    return pd.read_pickle(p)


def write_freeze(path, signers):
    path.write_text(json.dumps({"signed_off_by": signers}), encoding="utf-8")
