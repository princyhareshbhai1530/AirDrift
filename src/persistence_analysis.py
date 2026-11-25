"""Persistence baseline and error patterns (owner: Vagdevi; ported into the shared pipeline).

Persistence predicts PM2.5(s, t+1) = PM2.5(s, t). This reports its MAE / RMSE overall and by
station, month, season, hour of day, pollution level at hour t and size of the previous-hour
change |PM2.5(t) - PM2.5(t-1)| (known at forecast time). Groups and bins are Vagdevi's
(fixed in advance). Rows are the shared usable examples (src/features.py, primary setting),
assigned to periods by TARGET timestamp; locked-test rows are never kept or used.

Port note: the original built examples with a reindexed-grid shift; the shared table uses exact
(station, timestamp) joins. Both give identical rows and numbers (checked in
tests/test_vagdevi_crosscheck.py).
    python -m src.persistence_analysis
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from .features import eligible, load_model_table
from .utils import load_config, log, results_dir, setup_logging

PERIODS = {"development": "development", "final_validation": "validation"}
SEASONS = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
           6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}


def build_examples(cfg: dict) -> pd.DataFrame:
    ex = eligible(load_model_table(cfg), "primary")
    ex = ex[ex["partition"].isin(list(PERIODS))]
    pc, rc = cfg["pm25_categories"], cfg["recent_change"]
    out = pd.DataFrame({
        "station": ex["station"], "t": ex["origin_time"], "target_time": ex["target_time"],
        "pm25_t": ex["PM2.5__t0"], "target": ex["y"], "pm25_lag1": ex["PM2.5__t-1"],
        "period": ex["partition"].map(PERIODS)})
    out["prediction"] = out["pm25_t"]
    out["error"] = out["target"] - out["prediction"]
    out["abs_error"] = out["error"].abs()
    out["month"] = out["target_time"].dt.month
    out["season"] = out["month"].map(SEASONS)
    out["hour"] = out["t"].dt.hour
    out["pm25_level"] = pd.cut(out["pm25_t"], list(pc["edges"]) + [np.inf], labels=pc["labels"], right=False)
    out["recent_change"] = pd.cut((out["pm25_t"] - out["pm25_lag1"]).abs(), list(rc["edges"]) + [np.inf],
                                  labels=rc["labels"], right=False)
    return out


def summarize(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = df.groupby(by, observed=True)
    out = pd.DataFrame({
        "n": g.size(),
        "MAE": g["abs_error"].mean(),
        "RMSE": g["error"].apply(lambda e: float(np.sqrt(np.mean(e ** 2)))),
        "median_abs_error": g["abs_error"].median(),
        "mean_error_bias": g["error"].mean(),
    })
    return out.round(3).reset_index()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    ex = build_examples(cfg)
    out = results_dir(cfg)
    tables = {
        "persistence_by_period.csv": ["period"], "persistence_by_station.csv": ["period", "station"],
        "persistence_by_month.csv": ["period", "month"], "persistence_by_season.csv": ["period", "season"],
        "persistence_by_hour.csv": ["period", "hour"], "persistence_by_pm25_level.csv": ["period", "pm25_level"],
        "persistence_by_recent_change.csv": ["period", "recent_change"],
    }
    for name, by in tables.items():
        summarize(ex, by).to_csv(out / name, index=False)
    log.info("persistence analysis: %d usable examples, %d tables", len(ex), len(tables))
    return 0


if __name__ == "__main__":
    sys.exit(main())
