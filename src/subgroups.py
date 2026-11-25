"""Descriptive subgroup errors (no significance-test battery, as the roadmap asks).

MAE per model, and the paired difference against persistence on the same rows, by station,
season, PM2.5 level of the target (config categories) and size of the previous-hour change
|PM2.5(t) - PM2.5(t-1)| (Vagdevi's bins). Sources: H2-B1 natural predictions on the fixed
Jan-Jun 2016 evaluation rows (every window), and the locked-test predictions once they exist.
Output: results/REAL_UCI/subgroup_errors.csv
    python -m src.subgroups
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from .features import load_model_table
from .utils import load_config, log, pm25_category, results_dir, setup_logging, write_csv

MODELS = ["persistence", "ridge", "tree", "knn"]


def add_groups(df: pd.DataFrame, cfg: dict, table: pd.DataFrame | None) -> pd.DataFrame:
    df = df.copy()
    df["target_time"] = pd.to_datetime(df["target_time"])
    lut = {m: s for s, ms in cfg["seasons"].items() for m in ms}
    df["season"] = df["target_time"].dt.month.map(lut)
    df["pm25_level"] = pm25_category(df["y_true"], cfg).astype(str)
    if table is not None:
        k = table[["station", "target_time", "PM2.5__t0", "PM2.5__t-1"]]
        df = df.merge(k, on=["station", "target_time"], how="left")
        rc = cfg["recent_change"]
        df["recent_change"] = pd.cut((df["PM2.5__t0"] - df["PM2.5__t-1"]).abs(),
                                     list(rc["edges"]) + [np.inf], labels=rc["labels"], right=False).astype(str)
    return df


def summarize(df: pd.DataFrame, analysis: str, group_label: str) -> list[dict]:
    rows = []
    for sub in ["all", "station", "season", "pm25_level", "recent_change"]:
        if sub != "all" and sub not in df:
            continue
        groups = [("all", df)] if sub == "all" else list(df.groupby(sub, sort=True))
        for g, d in groups:
            pers = float((d["y_true"] - d["pred_persistence"]).abs().mean())
            for m in MODELS:
                c = f"pred_{m}"
                if c not in d or d[c].isna().all():
                    continue
                mae = float((d["y_true"] - d[c]).abs().mean())
                rows.append(dict(analysis=analysis, source_group=group_label, model=m, subgroup=sub, group=g,
                                 n=len(d), MAE=mae, persistence_MAE=pers, improvement_vs_persistence=pers - mae))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    out = results_dir(cfg)
    table = load_model_table(cfg)
    rows = []
    p = out / "predictions_h2_b1.csv.gz"
    if p.exists():
        pr = pd.read_csv(p, low_memory=False)
        nat = add_groups(pr[pr["version"] == "natural"], cfg, table)
        for win, g in nat.groupby("window", sort=False):
            rows += summarize(g, "final validation (H2-B1 natural)", win)
    p = out / "predictions_final_test.csv.gz"
    if p.exists():  # only after the single frozen locked-test run
        ft = pd.read_csv(p, low_memory=False).drop(columns=["season", "pm25_category"], errors="ignore")
        rows += summarize(add_groups(ft, cfg, None), "locked test", "frozen window")
    write_csv(pd.DataFrame(rows), out / "subgroup_errors.csv")
    log.info("subgroup errors: %d rows", len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
