"""Dependence-aware uncertainty: calendar-block bootstrap of PAIRED loss differences.

For two forecasts A and B of the same station-hours, d_i = |y_i - A_i| - |y_i - B_i|
(negative = A better). Rows are grouped into non-overlapping calendar blocks of `block_days`
days of TARGET time; every station inside a block stays together (cross-station dependence).
Blocks are resampled with replacement (same number of blocks); the statistic is the mean of
d over the resampled rows. We report the point estimate and a percentile 95% interval for each
block length in the config (1, 3, 7 days). The interval describes sampling uncertainty under
this resampling design only; it is not a posterior probability.

Inputs are the per-row prediction files; the locked test is included only if its prediction
file exists (i.e. after the single frozen run).
Output: results/REAL_UCI/bootstrap_paired.csv
    python -m src.bootstrap
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from .utils import derived_seed, load_config, log, results_dir, setup_logging, write_csv

MODELS = ["ridge", "tree", "knn"]


def block_ids(target_time: pd.Series, block_days: int) -> np.ndarray:
    day = pd.to_datetime(target_time).dt.floor("D")
    return ((day - day.min()).dt.days // block_days).to_numpy()


def paired_block_bootstrap(d: np.ndarray, blocks: np.ndarray, n_resamples: int, seed: int) -> dict:
    """Mean of d and percentile 95% CI from resampling whole blocks."""
    uniq, inv = np.unique(blocks, return_inverse=True)
    sums = np.bincount(inv, weights=d)
    counts = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(uniq), size=(n_resamples, len(uniq)))
    stats = sums[draw].sum(axis=1) / counts[draw].sum(axis=1)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return {"estimate": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "n_rows": int(len(d)), "n_blocks": int(len(uniq)), "boot_sd": float(stats.std(ddof=1))}


def _run(rows: list, cfg: dict, df: pd.DataFrame, a: str, b: str, meta: dict) -> None:
    y = df["y_true"].to_numpy(float)
    d = np.abs(y - df[a].to_numpy(float)) - np.abs(y - df[b].to_numpy(float))
    bc = cfg["bootstrap"]
    for L in bc["block_days"]:
        res = paired_block_bootstrap(d, block_ids(df["target_time"], int(L)), int(bc["n_resamples"]),
                                     derived_seed(bc["seed"], *meta.values(), L))
        rows.append({**meta, "block_days": int(L), **res})


def analyses(cfg: dict) -> pd.DataFrame:
    out = results_dir(cfg)
    rows: list = []

    def read(name):
        p = out / name
        return pd.read_csv(p, low_memory=False) if p.exists() else None

    for setting in cfg["tuning"]["settings"]:
        pr = read(f"predictions_tuning_{setting}.csv.gz")
        if pr is None:
            continue
        for seed, g in pr.groupby("seed"):
            for m in MODELS:
                _run(rows, cfg, g, f"pred_{m}", "pred_persistence",
                     dict(analysis="E1 model - persistence (inner validation)", setting=setting, seed=seed,
                          group="", comparison=f"{m} - persistence"))
    pr = read("predictions_h1.csv.gz")
    if pr is not None:
        for seed, g in pr.groupby("seed"):
            _run(rows, cfg, g, "pred_R", "pred_C",
                 dict(analysis="H1 R pick - C pick (all common future blocks)", setting="primary", seed=seed,
                      group="all origins", comparison="R - C"))
            for o, go in g.groupby("origin"):
                _run(rows, cfg, go, "pred_R", "pred_C",
                     dict(analysis="H1 R pick - C pick (one future block)", setting="primary", seed=seed,
                          group=o, comparison="R - C"))
    pr = read("predictions_h2_b1.csv.gz")
    if pr is not None:
        nat = pr[pr["version"] == "natural"]
        for win, g in nat.groupby("window", sort=False):
            for m in MODELS:
                if f"pred_{m}" in g and g[f"pred_{m}"].notna().all():
                    _run(rows, cfg, g, f"pred_{m}", "pred_persistence",
                         dict(analysis="H2-B1 natural model - persistence (final validation)", setting="primary",
                              seed="", group=win, comparison=f"{m} - persistence"))
    pr = read("predictions_h2_b2.csv.gz")
    if pr is not None:
        for seed, g in pr.groupby("seed"):
            for m in MODELS:
                for a, b in cfg["h2"]["b2"]["compare"]:
                    _run(rows, cfg, g, f"pred_{m}_{a}", f"pred_{m}_{b}",
                         dict(analysis="H2-B2 paired recency (final validation)", setting="primary", seed=seed,
                              group=m, comparison=f"{a} - {b}"))
    pr = read("predictions_final_test.csv.gz")
    if pr is not None:
        for m in MODELS:
            if f"pred_{m}" in pr:
                _run(rows, cfg, pr, f"pred_{m}", "pred_persistence",
                     dict(analysis="Locked test model - persistence", setting="primary", seed="",
                          group="", comparison=f"{m} - persistence"))
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    res = analyses(cfg)
    write_csv(res, results_dir(cfg) / "bootstrap_paired.csv")
    log.info("bootstrap: %d estimates", len(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
