"""Target and lag construction: exact timestamps, same station, no row-shift leakage."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import features as F
from tests.conftest import decode, synthetic_raw

H = pd.Timedelta(hours=1)


def _build(cfg, raw):
    a = raw["time"].min() + H
    b = raw["time"].max() + H
    return F.construct_examples(raw, cfg, a, b)


# ---------------------------------------------------------------- synthetic
def test_station_hour_uniqueness_synthetic(tmp_cfg):
    ex = _build(tmp_cfg, synthetic_raw(tmp_cfg))
    assert not ex.duplicated(["station", "origin_time"]).any()


def test_duplicate_raw_keys_rejected(tmp_cfg):
    raw = synthetic_raw(tmp_cfg)
    raw = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
    try:
        _build(tmp_cfg, raw)
    except ValueError as e:
        assert "duplicate" in str(e)
    else:
        raise AssertionError("duplicate keys were not rejected")


def test_target_is_exactly_one_hour_ahead_synthetic(tmp_cfg):
    ex = _build(tmp_cfg, synthetic_raw(tmp_cfg))
    kept = ex[ex["has_target_value"]]
    assert ((kept["target_time"] - kept["origin_time"]) == H).all()
    # value encodes the target hour => the joined value really is PM2.5 at t+1
    for st in ("A", "B"):
        k = kept[kept["station"] == st]
        t0 = k["origin_time"].min()
        idx_target = ((k["target_time"] - pd.Timestamp("2014-01-06")) / H).astype(int)
        assert (decode(k["y"], st) == idx_target).all()


def test_lag_timestamps_and_station_match_names_synthetic(tmp_cfg):
    ex = _build(tmp_cfg, synthetic_raw(tmp_cfg))
    pm = tmp_cfg["features"]["pm25"]
    for k in F.pm25_offsets(tmp_cfg):
        col, tcol = F.fname(pm, k), F.srctime(k)
        sub = ex[ex[tcol].notna()]
        assert ((sub["origin_time"] - sub[tcol]) == k * H).all(), k
        for st in ("A", "B"):
            s = sub[sub["station"] == st]
            idx_src = ((s[tcol] - pd.Timestamp("2014-01-06")) / H).astype(int)
            # value decodes to this station's own hour index (wrong station would be off by 4000)
            assert (decode(s[col], st) == idx_src).all(), (k, st)


def test_missing_hour_has_no_target_not_next_value(tmp_cfg):
    """Station A has 14:00 and 16:00 but no 15:00: the 14:00 example must have NO target
    (not 16:00's value), and 16:00's 1-hour lag must be missing (not 14:00's value)."""
    gap = pd.Timestamp("2014-01-08 15:00")
    raw = synthetic_raw(tmp_cfg, drop=[("A", gap)])
    ex = _build(tmp_cfg, raw)
    pm = tmp_cfg["features"]["pm25"]
    row14 = ex[(ex["station"] == "A") & (ex["origin_time"] == gap - H)].iloc[0]
    assert not row14["has_target_record"] and pd.isna(row14["y"])
    row16 = ex[(ex["station"] == "A") & (ex["origin_time"] == gap + H)].iloc[0]
    assert pd.isna(row16[F.fname(pm, 1)])
    assert row16[F.fname(pm, 0)] == raw.loc[(raw.station == "A") & (raw.time == gap + H), pm].iloc[0]
    # station B is unaffected
    rowB = ex[(ex["station"] == "B") & (ex["origin_time"] == gap - H)].iloc[0]
    assert rowB["has_target_value"] and decode(rowB["y"], "B") == (gap - pd.Timestamp("2014-01-06")) / H
    # a blind shift(-1) would have produced 16:00's value; prove we did not
    blind = raw[raw.station == "A"].sort_values("time")[pm].shift(-1)
    blind_val = blind[raw[raw.station == "A"].sort_values("time")["time"] == gap - H].iloc[0]
    assert not np.isnan(blind_val)  # the trap exists...
    assert pd.isna(row14["y"])  # ...and we avoided it


def test_missing_target_value_excluded_not_imputed(tmp_cfg):
    raw = synthetic_raw(tmp_cfg)
    t = pd.Timestamp("2014-01-09 10:00")
    raw.loc[(raw.station == "A") & (raw.time == t), "PM2.5"] = np.nan
    ex = _build(tmp_cfg, raw)
    r = ex[(ex.station == "A") & (ex.origin_time == t - H)].iloc[0]
    assert r["has_target_record"] and not r["has_target_value"]
    assert not r[F.eligibility_col("primary")] and not r[F.eligibility_col("strict_latency")]


def test_strict_latency_uses_no_current_hour_measurements(tmp_cfg):
    cols = F.feature_columns(tmp_cfg, "strict_latency")
    measured = [c for c in cols["numeric"] + cols["categorical"] if "__t" in c]
    assert measured and all(not c.endswith("__t0") for c in measured)
    assert cols["persistence"] == "PM2.5__t-1"
    assert {"PM2.5__t-2", "PM2.5__t-4", "PM2.5__t-25"} <= set(cols["numeric"])
    prim = F.feature_columns(tmp_cfg, "primary")
    assert prim["persistence"] == "PM2.5__t0"
    assert {"PM2.5__t-1", "PM2.5__t-3", "PM2.5__t-24"} <= set(prim["numeric"])


# ---------------------------------------------------------------- real data (pre-test table)
def test_real_station_hour_uniqueness(real_table):
    assert not real_table.duplicated(["station", "origin_time"]).any()


def test_real_target_offset_exactly_one_hour(real_table):
    kept = real_table[real_table["has_target_value"]]
    assert len(kept) > 0
    assert ((kept["target_time"] - kept["origin_time"]) == H).all()


def test_real_lag_timestamps_match_names(real_table, real_cfg):
    for k in F.pm25_offsets(real_cfg):
        t = real_table[F.srctime(k)]
        sub = real_table[t.notna()]
        assert ((sub["origin_time"] - sub[F.srctime(k)]) == k * H).all(), k


def test_real_table_has_no_locked_test_targets(real_table, real_cfg):
    lt0 = pd.Timestamp(real_cfg["partitions"]["locked_test"][0])
    assert real_table["target_time"].dropna().max() < lt0
    assert (real_table["origin_time"] + H).max() < lt0
    assert not (real_table["partition"] == "locked_test").any()


def test_real_partitions_by_target_time(real_table, real_cfg):
    kept = real_table[real_table["has_target_value"]]
    for name, (a, b) in real_cfg["partitions"].items():
        part = kept[kept["partition"] == name]
        if len(part):
            assert (part["target_time"] >= pd.Timestamp(a)).all() and (part["target_time"] < pd.Timestamp(b)).all()


def test_real_station_unchanged_across_offsets(real_table, real_cfg):
    """Spot-check against the raw CSVs: joined lag/target values equal the same station's raw
    reading at the named timestamp."""
    raw = F.load_raw(real_cfg)
    key = raw.set_index(["station", "time"])["PM2.5"]
    sample = real_table[real_table["has_target_value"]].sample(2000, random_state=0)
    assert np.allclose(key.reindex(list(zip(sample.station, sample.target_time))).to_numpy(),
                       sample["y"].to_numpy(), equal_nan=True)
    for k in (1, 24):
        exp = key.reindex(list(zip(sample.station, sample.origin_time - k * H))).to_numpy()
        assert np.allclose(exp, sample[F.fname("PM2.5", k)].to_numpy(), equal_nan=True)
