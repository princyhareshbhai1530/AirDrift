"""Gate E0 data audit.

Structural checks (file count, schema, station names, date range, row counts, duplicate
station-hour keys, hourly-grid completeness) use the FULL files but read only key columns,
so no locked-test measurement values are loaded. Missing-value counts/percentages are
computed on the pre-test period only (see docs/DECISIONS.md D1).

Outputs: results/REAL_UCI/data_audit.json, results/REAL_UCI/missingness_by_station.csv
    python -m src.data_audit
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from .features import load_raw, measured_vars, read_station_csv, station_files
from .locked_test_guard import test_start
from .utils import load_config, log, results_dir, run_metadata, setup_logging, write_csv, write_json

KEY_COLS = ["No", "year", "month", "day", "hour", "station"]


def audit(cfg: dict) -> tuple[dict, pd.DataFrame]:
    files = station_files(cfg)
    exp_st = list(cfg["data"]["expected_stations"])
    exp_cols = list(cfg["data"]["expected_columns"])
    first, last = pd.Timestamp(cfg["data"]["first_hour"]), pd.Timestamp(cfg["data"]["last_hour"])
    expected_hours = len(pd.date_range(first, last, freq="h"))
    per_file, problems = [], []
    total = 0
    for p in files:
        header = list(pd.read_csv(p, nrows=0).columns)
        df = read_station_csv(p, usecols=KEY_COLS)
        stations = sorted(df["station"].unique())
        dup = int(df.duplicated(["station", "time"]).sum())
        grid = pd.date_range(df["time"].min(), df["time"].max(), freq="h")
        missing_hours = int(len(grid.difference(pd.DatetimeIndex(df["time"]))))
        no_seq_ok = bool((df["No"].diff().dropna() == 1).all())
        rec = {
            "file": p.name, "rows": len(df), "columns_match_expected": header == exp_cols,
            "columns": header, "stations_in_file": stations,
            "min_time": df["time"].min(), "max_time": df["time"].max(),
            "duplicate_station_hour_keys": dup, "missing_hours_in_grid": missing_hours,
            "expected_hours_full_range": expected_hours,
            "No_column_consecutive": no_seq_ok,
            "rows_pre_test": int((df["time"] < test_start(cfg)).sum()),
            "rows_locked_test_period": int((df["time"] >= test_start(cfg)).sum()),
        }
        total += len(df)
        if header != exp_cols:
            problems.append(f"{p.name}: unexpected columns {header}")
        if len(stations) != 1:
            problems.append(f"{p.name}: {len(stations)} station names")
        if dup:
            problems.append(f"{p.name}: {dup} duplicate station-hour keys")
        if rec["min_time"] != first or rec["max_time"] != last:
            problems.append(f"{p.name}: range {rec['min_time']}..{rec['max_time']}")
        if missing_hours:
            problems.append(f"{p.name}: {missing_hours} missing hours in grid")
        per_file.append(rec)

    found = sorted(s for r in per_file for s in r["stations_in_file"])
    # pre-test missingness (guard: load_raw drops locked-test rows)
    raw = load_raw(cfg, files=files)
    mv = measured_vars(cfg)
    g = raw.groupby("station")
    miss = []
    for st, d in g:
        for c in mv:
            n_miss = int(d[c].isna().sum())
            miss.append({"station": st, "column": c, "rows": len(d), "missing": n_miss,
                         "missing_pct": round(100 * n_miss / len(d), 4)})
    for c in mv:
        n_miss = int(raw[c].isna().sum())
        miss.append({"station": "ALL", "column": c, "rows": len(raw), "missing": n_miss,
                     "missing_pct": round(100 * n_miss / len(raw), 4)})
    miss_df = pd.DataFrame(miss)
    wd_levels = sorted(raw["wd"].dropna().unique().tolist())

    result = {
        "n_station_files": len(files),
        "expected_station_files": len(exp_st),
        "stations_found": found,
        "stations_match_expected": found == sorted(exp_st),
        "total_rows_observed": total,
        "published_total_rows": cfg["data"]["published_total_rows"],
        "total_rows_match_published": total == cfg["data"]["published_total_rows"],
        "expected_range": [first, last],
        "duplicate_station_hour_keys_total": sum(r["duplicate_station_hour_keys"] for r in per_file),
        "missing_grid_hours_total": sum(r["missing_hours_in_grid"] for r in per_file),
        "rows_pre_test_total": sum(r["rows_pre_test"] for r in per_file),
        "rows_locked_test_period_total": sum(r["rows_locked_test_period"] for r in per_file),
        "wind_direction_levels_pre_test": wd_levels,
        "missingness_scope": f"pre-test rows only (time < {test_start(cfg)})",
        "missing_pct_all_stations_pre_test": {r["column"]: r["missing_pct"]
                                              for r in miss if r["station"] == "ALL"},
        "per_file": per_file,
        "problems": problems,
        "gate_E0_structural_pass": not problems and len(files) == len(exp_st),
        "meta": run_metadata(cfg, "data_audit"),
    }
    return result, miss_df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    res, miss = audit(cfg)
    out = results_dir(cfg)
    write_json(res, out / "data_audit.json")
    write_csv(miss, out / "missingness_by_station.csv")
    log.info("files=%d rows=%d (published %d) dup=%d missing_hours=%d problems=%d",
             res["n_station_files"], res["total_rows_observed"], res["published_total_rows"],
             res["duplicate_station_hour_keys_total"], res["missing_grid_hours_total"], len(res["problems"]))
    for p in res["problems"]:
        log.warning(p)
    return 0 if res["gate_E0_structural_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
