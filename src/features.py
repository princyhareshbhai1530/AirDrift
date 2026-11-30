"""Raw loading, hourly grid, exact-timestamp targets/lags, exclusions and partitions.

Leakage rules implemented here
  * Every example is (station s, origin hour t) on a complete hourly grid.
  * Target y = PM2.5 observed at exactly t+1 for the same station (merge on (station, time)),
    never `shift()`. Missing targets are excluded, never imputed.
  * Lags/offset features come from merges on (station, time + k hours); the source timestamp
    of every joined row is kept (`srctime__t-k`) so tests can verify it.
  * No statistic is fitted here: imputation/encoding/scaling live in training-only pipelines.
  * Locked-test rows (target >= 2016-07-01) are only produced by `build_test_table`, which
    calls the locked-test guard.

    python -m src.features         # builds data/processed/model_table.pkl (pre-test only)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .locked_test_guard import assert_test_access_allowed, test_start
from .utils import (interval, load_config, log, path, results_dir, run_metadata, season_of_month,
                    setup_logging, write_csv, write_json)

HOUR = pd.Timedelta(hours=1)


# ----------------------------------------------------------------------------- naming
def fname(var: str, k: int) -> str:
    """Feature column for variable `var` observed k hours before the forecast origin."""
    return f"{var}__t0" if k == 0 else f"{var}__t-{k}"


def srctime(k: int) -> str:
    return "srctime__t0" if k == 0 else f"srctime__t-{k}"


def measured_vars(cfg: dict) -> list[str]:
    return list(cfg["features"]["current_numeric"]) + [cfg["features"]["wind_direction"]]


def info_offsets(cfg: dict) -> list[int]:
    return sorted({int(s["info_offset"]) for s in cfg["settings"].values()})


def pm25_offsets(cfg: dict) -> list[int]:
    lags = cfg["features"]["pm25_lags_hours"]
    return sorted({o + k for o in info_offsets(cfg) for k in [0, *lags]})


def feature_columns(cfg: dict, setting: str) -> dict:
    """Model inputs for a setting. Returns numeric, categorical and persistence column names."""
    o = int(cfg["settings"][setting]["info_offset"])
    f = cfg["features"]
    pm = f["pm25"]
    numeric = [fname(v, o) for v in f["current_numeric"]]
    numeric += [fname(pm, o + k) for k in f["pm25_lags_hours"]]
    categorical = []
    enc = f.get("wind_encoding", "sincos")
    if enc == "sincos":
        numeric += [fname("wd_sin", o), fname("wd_cos", o)]
    elif enc == "onehot":
        categorical.append(fname(f["wind_direction"], o))
    # enc == "none": wind direction not used (exploratory feature-set study only)
    if f.get("cyclical", True):
        numeric += ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]
    if f.get("station_feature", True):
        categorical.append("station")
    # PM2.5 inputs that must be observed for a row to be usable (never imputed)
    required = [fname(pm, o)] + [fname(pm, o + k) for k in f["pm25_lags_hours"]]
    return {"numeric": numeric, "categorical": categorical, "persistence": fname(pm, o),
            "required_pm25": required, "info_offset": o}


# 16-point compass -> angle in degrees (N = 0, clockwise)
COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
           "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
COMPASS_DEG = {d: 22.5 * i for i, d in enumerate(COMPASS)}


def eligibility_col(setting: str) -> str:
    return f"ok_{setting}"


# ----------------------------------------------------------------------------- raw data
def station_files(cfg: dict) -> list[Path]:
    root = path(cfg, "raw_dir")
    files = sorted(p for p in root.rglob(cfg["data"]["csv_glob"]) if "__MACOSX" not in p.parts)
    return files


def add_time(df: pd.DataFrame) -> pd.DataFrame:
    df["time"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    return df


def read_station_csv(p: Path, usecols=None) -> pd.DataFrame:
    df = pd.read_csv(p, usecols=usecols, dtype={"wd": "str", "station": "str"})
    return add_time(df)


def load_raw(cfg: dict, include_test: bool = False, final_test: bool = False,
             files: list[Path] | None = None) -> pd.DataFrame:
    """Load all station CSVs as (station, time, measurements).

    Rows at/after the locked-test start are dropped unless include_test=True, which requires
    the signed freeze file and final_test=True (raises LockedTestAccessError otherwise).
    """
    if include_test:
        assert_test_access_allowed(path(cfg, "freeze_file"), final_test)
    files = files if files is not None else station_files(cfg)
    if not files:
        raise FileNotFoundError("no station CSVs found; run `python -m src.data_download` first")
    cols = ["year", "month", "day", "hour", "station", *measured_vars(cfg)]
    frames = []
    cut = test_start(cfg)
    for p in files:
        df = read_station_csv(p, usecols=cols)
        if not include_test:
            df = df.loc[df["time"] < cut]
        frames.append(df[["station", "time", *measured_vars(cfg)]])
    raw = pd.concat(frames, ignore_index=True)
    return raw


# ----------------------------------------------------------------------------- examples
def construct_examples(raw: pd.DataFrame, cfg: dict, target_start: pd.Timestamp,
                       target_end: pd.Timestamp, stations: list[str] | None = None) -> pd.DataFrame:
    """Build one candidate example per station per origin hour t with target t+1 in
    [target_start, target_end). Pure function of `raw` (used directly by the tests).

    Output keeps every grid row (with flags) so exclusions can be counted.
    """
    pm = cfg["features"]["pm25"]
    mvars = measured_vars(cfg)
    if raw.duplicated(["station", "time"]).any():
        raise ValueError("duplicate (station, time) keys in raw data; resolve before building examples")
    stations = stations or sorted(raw["station"].unique())
    origins = pd.date_range(target_start - HOUR, target_end - 2 * HOUR, freq="h")
    grid = pd.MultiIndex.from_product([stations, origins], names=["station", "origin_time"]).to_frame(index=False)
    grid["station"] = grid["station"].astype("str")

    base = raw[["station", "time"]]
    # --- target: observation at exactly t+1, same station
    tgt = raw[["station", "time", pm]].rename(columns={"time": "target_time", pm: "y"})
    tgt["origin_time"] = tgt["target_time"] - HOUR
    ex = grid.merge(tgt, on=["station", "origin_time"], how="left", validate="one_to_one")

    # --- offset features: observation at exactly t-k, same station
    offs_all = set(info_offsets(cfg))
    for k in sorted(offs_all | set(pm25_offsets(cfg))):
        vars_k = mvars if k in offs_all else [pm]
        right = raw[["station", "time", *vars_k]].rename(
            columns={"time": srctime(k), **{v: fname(v, k) for v in vars_k}})
        right["origin_time"] = right[srctime(k)] + k * HOUR
        ex = ex.merge(right, on=["station", "origin_time"], how="left", validate="one_to_one")
    del base

    # --- calendar (known at forecast time)
    t = ex["origin_time"]
    ex["hour"] = t.dt.hour
    doy = t.dt.day_of_year
    ex["hour_sin"] = np.sin(2 * np.pi * ex["hour"] / 24)
    ex["hour_cos"] = np.cos(2 * np.pi * ex["hour"] / 24)
    ex["doy_sin"] = np.sin(2 * np.pi * (doy - 1) / 365.25)
    ex["doy_cos"] = np.cos(2 * np.pi * (doy - 1) / 365.25)
    expected_target = t + HOUR
    ex["month"] = expected_target.dt.month
    ex["year"] = expected_target.dt.year
    ex["season"] = season_of_month(ex["month"], cfg).to_numpy()
    ex["week_start"] = (expected_target.dt.normalize()
                        - pd.to_timedelta(expected_target.dt.day_of_week, unit="D"))
    ex["block6h"] = (expected_target.dt.hour // 6).map({0: "00-05", 1: "06-11", 2: "12-17", 3: "18-23"})

    # --- wind direction as a compass angle (sin, cos); NaN when wd is missing
    wd = cfg["features"]["wind_direction"]
    for k in sorted(offs_all):
        ang = np.deg2rad(ex[fname(wd, k)].map(COMPASS_DEG).astype(float))
        ex[fname("wd_sin", k)] = np.sin(ang)
        ex[fname("wd_cos", k)] = np.cos(ang)

    # --- flags
    ex["has_origin_record"] = ex[srctime(0)].notna()
    ex["has_target_record"] = ex["target_time"].notna()
    ex["has_target_value"] = ex["y"].notna()
    for s in cfg["settings"]:
        cols = feature_columns(cfg, s)
        ok = ex["has_target_value"] & ex[cols["persistence"]].notna()
        if cfg["features"].get("require_complete_pm25_inputs", True):
            ok = ok & ex[cols["required_pm25"]].notna().all(axis=1)
        ex[eligibility_col(s)] = ok
    return ex


def assign_partitions(ex: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    tt = ex["origin_time"] + HOUR  # equals target_time on every kept row
    ex["partition"] = pd.Series(pd.NA, index=ex.index, dtype="str")
    for name, pair in cfg["partitions"].items():
        a, b = interval(pair)
        ex.loc[(tt >= a) & (tt < b), "partition"] = name
    return ex


def exclusion_summary(ex: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Rows dropped at each construction step and why, per setting, plus boundary purges."""
    from .splits import purge_before_mask  # local import to avoid cycle
    rows = []
    pm = cfg["features"]["pm25"]
    n0 = len(ex)
    for s, spec in cfg["settings"].items():
        o = int(spec["info_offset"])
        remaining = n0
        rows.append(dict(setting=s, step=0, rule="candidate origins on complete station-hour grid",
                         dropped=0, remaining=remaining))
        m1 = ex["has_target_record"]
        rows.append(dict(setting=s, step=1, rule="no raw record at exactly t+1 (same station)",
                         dropped=int((~m1).sum()), remaining=int(m1.sum())))
        m2 = m1 & ex["has_target_value"]
        rows.append(dict(setting=s, step=2, rule="raw record at t+1 but PM2.5 missing (targets never imputed)",
                         dropped=int((m1 & ~m2).sum()), remaining=int(m2.sum())))
        cols = feature_columns(cfg, s)
        mp = m2 & ex[cols["persistence"]].notna()
        rows.append(dict(setting=s, step=3,
                         rule=f"persistence input {cols['persistence']} missing",
                         dropped=int((m2 & ~mp).sum()), remaining=int(mp.sum())))
        m3 = ex[eligibility_col(s)]
        lags = [c for c in cols["required_pm25"] if c != cols["persistence"]]
        rows.append(dict(setting=s, step=4,
                         rule=f"any PM2.5 lag missing ({', '.join(lags)}); PM2.5 inputs never imputed",
                         dropped=int((mp & ~m3).sum()), remaining=int(m3.sum())))
        for part in cfg["partitions"]:
            n = int((m3 & (ex["partition"] == part)).sum())
            rows.append(dict(setting=s, step=5, rule=f"usable rows in partition {part}",
                             dropped=0, remaining=n))
        # informational purges at partition boundaries (applied when the earlier block trains)
        fv0 = pd.Timestamp(cfg["partitions"]["final_validation"][0])
        lt0 = pd.Timestamp(cfg["partitions"]["locked_test"][0])
        dev = m3 & (ex["partition"] == "development")
        p1 = purge_before_mask(ex.loc[dev], fv0, cfg["purge_hours"])
        rows.append(dict(setting=s, step=6,
                         rule=f"purge: development rows with target in [{fv0 - cfg['purge_hours']*HOUR}, {fv0}) "
                              "when development trains for final-validation evaluation",
                         dropped=int(p1.sum()), remaining=int(dev.sum() - p1.sum())))
        pre = m3 & ex["partition"].isin(["development", "final_validation"])
        p2 = purge_before_mask(ex.loc[pre], lt0, cfg["purge_hours"])
        rows.append(dict(setting=s, step=7,
                         rule=f"purge: pre-test rows with target in [{lt0 - cfg['purge_hours']*HOUR}, {lt0}) "
                              "when training the frozen model for the locked test",
                         dropped=int(p2.sum()), remaining=int(pre.sum() - p2.sum())))
        # missing predictors that will be imputed inside the pipeline (not dropped)
        for c in cols["numeric"] + cols["categorical"]:
            if c in ex and not c.startswith(("hour_", "doy_")) and c != "station" and c not in cols["required_pm25"]:
                nmiss = int((m3 & ex[c].isna()).sum())
                rows.append(dict(setting=s, step=8, rule=f"kept; predictor {c} missing, imputed (training per-station median)",
                                 dropped=0, remaining=int(m3.sum()), affected=nmiss))
    out = pd.DataFrame(rows)
    out["affected"] = out["affected"].fillna(out["dropped"]).astype(int)
    return out


def processed_table_path(cfg: dict) -> Path:
    return path(cfg, "processed_dir") / "model_table.pkl"


def build_model_table(cfg: dict, raw: pd.DataFrame | None = None) -> pd.DataFrame:
    """Pre-test examples (targets in [first_hour+1h, locked_test start))."""
    raw = load_raw(cfg) if raw is None else raw
    a = pd.Timestamp(cfg["data"]["first_hour"]) + HOUR
    b = test_start(cfg)
    ex = construct_examples(raw, cfg, a, b, stations=list(cfg["data"]["expected_stations"]))
    ex = assign_partitions(ex, cfg)
    assert not (ex["partition"] == "locked_test").any()
    return ex


def build_test_table(cfg: dict, final_test: bool = False) -> pd.DataFrame:
    """Locked-test examples. Guarded: raises unless freeze is signed and final_test=True."""
    assert_test_access_allowed(path(cfg, "freeze_file"), final_test)
    raw = load_raw(cfg, include_test=True, final_test=final_test)
    a, b = interval(cfg["partitions"]["locked_test"])
    ex = construct_examples(raw, cfg, a, b, stations=list(cfg["data"]["expected_stations"]))
    return assign_partitions(ex, cfg)


def load_model_table(cfg: dict, rebuild: bool = False) -> pd.DataFrame:
    p = processed_table_path(cfg)
    if rebuild or not p.exists():
        ex = build_model_table(cfg)
        p.parent.mkdir(parents=True, exist_ok=True)
        ex.to_pickle(p)
    return pd.read_pickle(p)


def eligible(ex: pd.DataFrame, setting: str) -> pd.DataFrame:
    return ex.loc[ex[eligibility_col(setting)]]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    ex = load_model_table(cfg, rebuild=True)
    out = results_dir(cfg)
    summ = exclusion_summary(ex, cfg)
    write_csv(summ, out / "exclusion_summary.csv")
    info = {
        "grid_rows_pre_test": len(ex),
        "eligible_rows": {s: {p: int((ex[eligibility_col(s)] & (ex["partition"] == p)).sum())
                              for p in ["development", "final_validation"]} for s in cfg["settings"]},
        "inner_tuning_rows": {},
        "feature_columns": {s: feature_columns(cfg, s) for s in cfg["settings"]},
        "meta": run_metadata(cfg, "features"),
    }
    for s in cfg["settings"]:
        e = eligible(ex, s)
        for nm in ("inner_train", "inner_validation"):
            a, b = interval(cfg["tuning"][nm])
            info["inner_tuning_rows"].setdefault(s, {})[nm] = int(((e["target_time"] >= a) & (e["target_time"] < b)).sum())
    write_json(info, out / "feature_table_summary.json")
    log.info("model table: %d grid rows; eligible %s", len(ex), info["eligible_rows"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
