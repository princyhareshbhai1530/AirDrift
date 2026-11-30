"""AirDrift - feasibility check of the H1 and H2 specifications (owner: Vagdevi).

Counts, on the real data, the rows that the experiments in docs/h1_spec.md and
docs/h2_spec.md will have available, and flags anything that does not fit
(for example a station with too few rows for the station-balanced sample).

The counts are also an "answer key": when Princy's experiment code runs, its
reported row counts should match these.

All periods use the TARGET timestamp (t+1). No model is fitted, and the locked
test period (July 2016 - February 2017) is not used.

Usage (from the repository root):
    python -m src.spec_check      (ported: guarded pre-test loader, outputs in results/REAL_UCI/)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .features import load_raw as _shared_load_raw
from .utils import load_config, results_dir


def load_raw(cfg: dict) -> pd.DataFrame:
    """Shared guarded loader (pre-test rows only), with Vagdevi's column name `timestamp`."""
    return _shared_load_raw(cfg).rename(columns={"time": "timestamp"})

LAGS = (1, 3, 24)
DEV = ("2013-03-01", "2015-12-31 23:00")
VAL = ("2016-01-01", "2016-06-30 23:00")
# Fixed PM2.5 categories (µg/m³), the Chinese air-quality index breakpoints.
# They are set in advance, not chosen from our data.
PM25_BINS = [0, 35, 75, 115, 150, 250, np.inf]
PM25_LABELS = ["0-35 good", "35-75 moderate", "75-115 light", "115-150 medium",
               "150-250 heavy", ">250 severe"]

# Size of the change over the PREVIOUS hour, |PM2.5(t) - PM2.5(t-1)|.
# This is known at forecast time, so it is a fair way to group examples.
CHANGE_BINS = [0, 5, 15, 40, np.inf]
CHANGE_LABELS = ["<5 stable", "5-15 small", "15-40 large", ">40 jump"]

SEASONS = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
           6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}




# Independent reference builder (Vagdevi's original persistence_baseline.build_examples):
# reindexes each station onto a complete hourly grid and shifts on that grid. Kept separate from
# src/features.py on purpose, so the two implementations can cross-check each other.
def build_examples(data: pd.DataFrame) -> pd.DataFrame:
    """One row per usable (station, forecast hour t) with target and persistence prediction."""
    rows = []
    for station, df in data.groupby("station"):
        df = df.drop_duplicates("timestamp").set_index("timestamp").sort_index()
        grid = pd.date_range(df.index.min(), df.index.max(), freq="h")
        pm = df["PM2.5"].reindex(grid)

        ex = pd.DataFrame({
            "station": station,
            "t": grid,
            "target_time": grid + pd.Timedelta(hours=1),
            "pm25_t": pm.values,
            "target": pm.shift(-1).values,          # PM2.5 at t+1
        })
        for lag in LAGS:
            ex[f"pm25_lag{lag}"] = pm.shift(lag).values
        usable = ex[["target", "pm25_t"] + [f"pm25_lag{l}" for l in LAGS]].notna().all(axis=1)
        rows.append(ex[usable])

    ex = pd.concat(rows, ignore_index=True)
    ex["prediction"] = ex["pm25_t"]                 # persistence
    ex["error"] = ex["target"] - ex["prediction"]
    ex["abs_error"] = ex["error"].abs()

    tt = ex["target_time"]
    ex["period"] = np.select(
        [(tt >= DEV[0]) & (tt <= DEV[1]), (tt >= VAL[0]) & (tt <= VAL[1])],
        ["development", "validation"], default="locked test")
    ex["month"] = tt.dt.month
    ex["season"] = ex["month"].map(SEASONS)
    ex["hour"] = ex["t"].dt.hour
    ex["pm25_level"] = pd.cut(ex["pm25_t"], PM25_BINS, labels=PM25_LABELS, right=False)
    ex["recent_change"] = pd.cut((ex["pm25_t"] - ex["pm25_lag1"]).abs(), CHANGE_BINS,
                                 labels=CHANGE_LABELS, right=False)
    return ex



PURGE = pd.Timedelta(hours=25)
WEEK = pd.Timedelta(days=7)
N_STATIONS = 12

# ---- H1 settings (docs/h1_spec.md) ----
ORIGINS = ["2014-07-01", "2014-10-01", "2015-01-01", "2015-04-01", "2015-07-01", "2015-10-01"]
SEEDS = [0, 1, 2, 3, 4]
N_VAL_WEEKS = 4
FUTURE_DAYS = 28
H1_TRAIN_BUDGET = 28_000                     # station-balanced: per station = budget / 12

# ---- H2 settings (docs/h2_spec.md) ----
H2_TRAIN_END = pd.Timestamp("2016-01-01") - PURGE      # targets must be before this
EVAL_PERIOD = ("2016-01-01", "2016-06-30 23:00")
EVAL_ROWS = 20_000
B1_WINDOWS = {"3 months": "2015-10-01", "6 months": "2015-07-01",
              "12 months": "2015-01-01", "full": "2013-03-01"}
B1_CAP = 22_000                              # lowered from 24,000 after the first check
B2_PERIODS = {"older": ("2013-03-01", "2014-02-28 23:00"),
              "newer": ("2015-01-01", None)}              # None = up to H2_TRAIN_END
B2_PER_CELL = 35


def per_station_min(df: pd.DataFrame) -> int:
    counts = df.groupby("station").size().reindex(df["station"].unique() if len(df) else [], fill_value=0)
    return int(counts.min()) if len(counts) == N_STATIONS else 0


def complete_weeks(start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    """Monday-start weeks [ws, ws + 7 days) lying completely inside [start, end)."""
    first = (start + pd.Timedelta(days=(7 - start.weekday()) % 7)).normalize()
    if first < start:
        first += WEEK
    weeks = []
    ws = first
    while ws + WEEK <= end:
        weeks.append(ws)
        ws += WEEK
    return weeks


def purge_mask(target_time: pd.Series, val_weeks: list[pd.Timestamp]) -> pd.Series:
    """True for examples whose target lies inside a validation week or within 25 h of it."""
    mask = pd.Series(False, index=target_time.index)
    for ws in val_weeks:
        mask |= (target_time >= ws - PURGE) & (target_time < ws + WEEK + PURGE)
    return mask


def check_h1(ex: pd.DataFrame) -> pd.DataFrame:
    rows = []
    per_station_needed = int(np.ceil(H1_TRAIN_BUDGET / N_STATIONS))
    first_target = ex["target_time"].min()

    for origin_str in ORIGINS:
        origin = pd.Timestamp(origin_str)
        tt = ex["target_time"]
        history = ex[tt < origin - PURGE]                      # refit pool for both protocols
        future = ex[(tt >= origin) & (tt < origin + pd.Timedelta(days=FUTURE_DAYS))]

        weeks = complete_weeks(first_target, origin)            # weeks ending by the origin
        settings = [("C", None, weeks[-N_VAL_WEEKS:])]
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            chosen = sorted(rng.choice(len(weeks), size=N_VAL_WEEKS, replace=False))
            settings.append(("R", seed, [weeks[i] for i in chosen]))

        for protocol, seed, val_weeks in settings:
            ht = history["target_time"]
            in_val = pd.Series(False, index=history.index)
            for ws in val_weeks:
                in_val |= (ht >= ws) & (ht < ws + WEEK)
            if protocol == "C":
                train = history[ht < val_weeks[0] - PURGE]
            else:
                train = history[~purge_mask(ht, val_weeks)]
            n_purged = len(history) - in_val.sum() - len(train)
            min_station = per_station_min(train)
            rows.append({
                "origin": origin_str, "protocol": protocol, "seed": seed,
                "validation_weeks": " ".join(w.strftime("%Y-%m-%d") for w in val_weeks),
                "n_validation": int(in_val.sum()),
                "n_train_pool": len(train),
                "n_purged": int(n_purged),
                "min_train_rows_per_station": min_station,
                "n_refit_pool": len(history),
                "n_future": len(future),
                "train_budget_ok": min_station >= per_station_needed,
            })
    return pd.DataFrame(rows)


def check_h2(ex: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    tt = ex["target_time"]
    rows = []

    evalp = ex[(tt >= EVAL_PERIOD[0]) & (tt <= EVAL_PERIOD[1])]
    rows.append({"part": "evaluation rows (Jan-Jun 2016)", "n_rows": len(evalp),
                 "min_rows_per_station": per_station_min(evalp),
                 "needed_per_station": int(np.ceil(EVAL_ROWS / N_STATIONS))})

    for name, start in B1_WINDOWS.items():
        w = ex[(tt >= start) & (tt < H2_TRAIN_END)]
        rows.append({"part": f"B1 window: {name}", "n_rows": len(w),
                     "min_rows_per_station": per_station_min(w),
                     "needed_per_station": int(np.ceil(B1_CAP / N_STATIONS))})
    b1 = pd.DataFrame(rows)
    b1["ok"] = b1["min_rows_per_station"] >= b1["needed_per_station"]

    block = (ex["target_time"].dt.hour // 6).map({0: "00-05", 1: "06-11", 2: "12-17", 3: "18-23"})
    ex = ex.assign(cal_month=ex["target_time"].dt.month, block=block)
    counts = {}
    for name, (lo, hi) in B2_PERIODS.items():
        hi_ts = H2_TRAIN_END if hi is None else pd.Timestamp(hi) + pd.Timedelta(hours=1)
        part = ex[(ex["target_time"] >= lo) & (ex["target_time"] < hi_ts)]
        counts[name] = part.groupby(["station", "cal_month", "block"]).size()
    cells = pd.concat(counts, axis=1).fillna(0).astype(int)
    full_index = pd.MultiIndex.from_product(
        [sorted(ex["station"].unique()), range(1, 13), ["00-05", "06-11", "12-17", "18-23"]],
        names=["station", "cal_month", "block"])
    cells = cells.reindex(full_index, fill_value=0)
    cells["drawn_per_sample"] = np.minimum(B2_PER_CELL, cells[["older", "newer"]].min(axis=1))
    return b1, cells.reset_index()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="AirDrift H1/H2 spec feasibility check")
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    args.out_dir = results_dir(cfg)

    ex = build_examples(load_raw(cfg))
    ex = ex[ex["target_time"] < pd.Timestamp("2016-07-01")]     # never touch the locked test

    h1 = check_h1(ex)
    b1, cells = check_h2(ex)
    h1.to_csv(args.out_dir / "spec_check_h1.csv", index=False)
    b1.to_csv(args.out_dir / "spec_check_h2_b1.csv", index=False)
    cells.to_csv(args.out_dir / "spec_check_h2_b2_cells.csv", index=False)

    pd.set_option("display.width", 220)
    print("\n=== H1: protocol C and protocol R (seed 0) per origin ===")
    show = h1[(h1["protocol"] == "C") | (h1["seed"] == 0)]
    print(show[["origin", "protocol", "n_validation", "n_train_pool", "n_purged",
                "min_train_rows_per_station", "n_refit_pool", "n_future",
                "train_budget_ok"]].to_string(index=False))
    print("\nH1 validation rows, C vs R (all seeds) per origin:")
    print(h1.groupby(["origin", "protocol"])["n_validation"].agg(["min", "max"]).to_string())
    print(f"\nH1 budget check: {'PASS' if h1['train_budget_ok'].all() else 'FLAG'} "
          f"(every training pool has >= {int(np.ceil(H1_TRAIN_BUDGET / N_STATIONS))} rows per station)")

    print("\n=== H2: evaluation rows and B1 windows ===")
    print(b1.to_string(index=False))

    short_older = int((cells["older"] < B2_PER_CELL).sum())
    short_newer = int((cells["newer"] < B2_PER_CELL).sum())
    total = int(cells["drawn_per_sample"].sum())
    print("\n=== H2-B2: 576 cells (station x month x 6-hour block) ===")
    print(f"cells with < {B2_PER_CELL} rows: older {short_older}, newer {short_newer}")
    print(f"smallest cell: older {cells['older'].min()}, newer {cells['newer'].min()}")
    print(f"rows per B2 sample: {total:,} (planned {576 * B2_PER_CELL:,})")
    print(f"B2 check: {'PASS' if short_older == short_newer == 0 else 'FLAG'}")
    print(f"\nSaved 3 files to {args.out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
