"""Model diagnostics: tables and figures only (interpretation is Vagdevi's).

  diag_error_by_delta.csv        MAE per model by |PM2.5(t+1) - PM2.5(t)| bin (inner validation;
                                 note persistence's absolute error equals |delta| by construction)
  diag_spike_vs_stable.csv       MAE per model on spike vs stable hours (threshold = quantile of
                                 |delta| on inner-train rows, predeclared in config)
  diag_ridge_coef_path_alpha.csv standardized Ridge coefficients across alpha (Step 5 samples)
  diag_ridge_coef_by_window.csv  standardized Ridge coefficients across H2-B1 training windows
  diag_tree_complexity.csv       tree train/validation MAE by depth x leaf size (from tuning_log)
  diag_knn_k_sensitivity.csv     k-NN validation MAE by k x weights (from tuning_log)
  diag_knn_distances.csv         mean distance to the k nearest training rows by query period
    python -m src.diagnostics
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from . import splits as S
from .experiments_h2 import selected_params
from .features import eligible, load_model_table
from .models import build_estimator, model_grid
from .tuning import inner_split, tuning_train_idx
from .utils import (append_experiment_log, derived_seed, interval, load_config, log, new_run_id, results_dir,
                    run_metadata, setup_logging, write_csv)

MODELS = ["persistence", "ridge", "tree", "knn"]


def error_by_delta(cfg, ex, setting="primary"):
    out = results_dir(cfg)
    pr = pd.read_csv(out / f"predictions_tuning_{setting}.csv.gz")
    delta = (pr["y_true"] - pr["pred_persistence"]).abs()
    edges = cfg["diagnostics"]["delta_bins"]
    labels = [f"[{a},{b})" if b < 1e5 else f">={a}" for a, b in zip(edges[:-1], edges[1:])]
    pr["delta_bin"] = pd.cut(delta, edges, labels=labels, right=False)
    e, sp, _ = inner_split(cfg, ex, setting)
    tr = e.loc[sp.train_idx]
    thr = float((tr["y"] - tr["PM2.5__t0"]).abs().quantile(cfg["diagnostics"]["spike_quantile"]))
    pr["regime"] = np.where(delta >= thr, "spike", "stable")
    rows, rows2 = [], []
    for m in MODELS:
        ae = (pr["y_true"] - pr[f"pred_{m}"]).abs()
        for b, g in ae.groupby(pr["delta_bin"], observed=False):
            rows.append(dict(setting=setting, model=m, delta_bin=b, mae=g.mean(), n_rows_pooled_over_seeds=len(g),
                             n_seeds=pr["seed"].nunique()))
        for reg, g in ae.groupby(pr["regime"]):
            per_seed = g.groupby(pr.loc[g.index, "seed"]).mean()
            rows2.append(dict(setting=setting, model=m, regime=reg, threshold_abs_delta=thr,
                              threshold_quantile=cfg["diagnostics"]["spike_quantile"],
                              mae_mean=per_seed.mean(), mae_sd=per_seed.std(),
                              n_rows_per_seed=int(len(g) / pr["seed"].nunique())))
    write_csv(pd.DataFrame(rows), out / "diag_error_by_delta.csv")
    write_csv(pd.DataFrame(rows2), out / "diag_spike_vs_stable.csv")


def _ridge_coefs(cfg, setting, alpha, tr):
    est = build_estimator(cfg, setting, "ridge", {"alpha": alpha}).fit(tr, tr["y"])
    names = est.named_steps["pre"].get_feature_names_out()
    return dict(zip(names, est.named_steps["model"].coef_))


def ridge_paths(cfg, ex, setting="primary"):
    out = results_dir(cfg)
    e, sp, _ = inner_split(cfg, ex, setting)
    rows = []
    for seed in cfg["tuning"]["seeds"]:
        tr = e.loc[tuning_train_idx(cfg, sp, setting, seed)]
        for p in model_grid(cfg, "ridge"):
            for f, c in _ridge_coefs(cfg, setting, p["alpha"], tr).items():
                rows.append(dict(seed=seed, alpha=p["alpha"], feature=f, coef=c))
    d = pd.DataFrame(rows).groupby(["alpha", "feature"])["coef"].agg(coef="mean", coef_sd="std").reset_index()
    d.insert(0, "setting", setting)
    write_csv(d, out / "diag_ridge_coef_path_alpha.csv")
    # across H2-B1 windows, selected alpha
    alpha = selected_params(cfg)[setting]["ridge"]["alpha"]
    end = pd.Timestamp(cfg["h2"]["window_end"])
    dev0 = pd.Timestamp(cfg["partitions"]["development"][0])
    ee = eligible(ex, setting)
    rows = []
    for w in cfg["h2"]["b1"]["window_months"]:
        start = dev0 if w == "full" else max(dev0, end - pd.DateOffset(months=int(w)))
        m = S.in_interval(ee, start, end) & ~S.purge_before_mask(ee, end, cfg["purge_hours"])
        tr = ee[m]
        for f, c in _ridge_coefs(cfg, setting, alpha, tr).items():
            rows.append(dict(setting=setting, window=f"{w}m" if w != "full" else "full", alpha=alpha,
                             train_rows=len(tr), feature=f, coef=c))
    write_csv(pd.DataFrame(rows), out / "diag_ridge_coef_by_window.csv")


def from_tuning_log(cfg, setting="primary"):
    out = results_dir(cfg)
    tl = pd.read_csv(out / "tuning_log.csv")
    tl = tl[(tl.experiment == "tuning_primary_comparison") & (tl.setting == setting)]
    t = tl[tl.model == "tree"].copy()
    t["max_depth"] = t["params"].map(lambda s: json.loads(s)["max_depth"])
    t["min_samples_leaf"] = t["params"].map(lambda s: json.loads(s)["min_samples_leaf"])
    tc = t.groupby(["max_depth", "min_samples_leaf"]).agg(train_mae_mean=("train_mae", "mean"),
                                                        train_mae_sd=("train_mae", "std"),
                                                        val_mae_mean=("mae", "mean"), val_mae_sd=("mae", "std")).reset_index()
    tc.insert(0, "setting", setting)
    write_csv(tc, out / "diag_tree_complexity.csv")
    k = tl[tl.model == "knn"].copy()
    k["n_neighbors"] = k["params"].map(lambda s: json.loads(s)["n_neighbors"])
    k["weights"] = k["params"].map(lambda s: json.loads(s)["weights"])
    kc = k.groupby(["n_neighbors", "weights"]).agg(val_mae_mean=("mae", "mean"), val_mae_sd=("mae", "std"),
                                                 train_mae_mean=("train_mae", "mean"),
                                                 predict_time_mean_s=("predict_time_s", "mean")).reset_index()
    kc.insert(0, "setting", setting)
    write_csv(kc, out / "diag_knn_k_sensitivity.csv")


def knn_distances(cfg, ex, setting="primary"):
    out = results_dir(cfg)
    sel = selected_params(cfg)[setting]["knn"]
    e, sp, _ = inner_split(cfg, ex, setting)
    ee = eligible(ex, setting)
    nq = cfg["diagnostics"]["knn_distance_query_rows"]
    rows = []
    for seed in cfg["tuning"]["seeds"]:
        tr_idx = tuning_train_idx(cfg, sp, setting, seed)
        tr = e.loc[tr_idx]
        est = build_estimator(cfg, setting, "knn", sel).fit(tr, tr["y"])
        pre, knn = est[:-1], est.named_steps["model"]  # imputer + preprocessor, fitted on training rows
        for name, pair in cfg["diagnostics"]["knn_distance_periods"].items():
            a, b = interval(pair)
            cand = ee[S.in_interval(ee, a, b)]
            if name == "inner_train_holdout":
                cand = e.loc[np.setdiff1d(sp.train_idx, tr_idx)]  # inner-train rows not used to fit
            q = cand.loc[S.sample_idx(cand.index.to_numpy(), nq, derived_seed("knn_dist", name, seed))]
            dist, _ = knn.kneighbors(pre.transform(q))
            rows.append(dict(setting=setting, seed=seed, period=name, query_rows=len(q), k=knn.n_neighbors,
                             mean_dist_1nn=float(dist[:, 0].mean()), mean_dist_k=float(dist.mean()),
                             median_dist_k=float(np.median(dist.mean(axis=1))),
                             p90_dist_k=float(np.quantile(dist.mean(axis=1), 0.9))))
    write_csv(pd.DataFrame(rows), out / "diag_knn_distances.csv")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    ex = load_model_table(cfg)
    run_id = new_run_id("DIAG")
    for f in (lambda: error_by_delta(cfg, ex), lambda: ridge_paths(cfg, ex), lambda: from_tuning_log(cfg),
              lambda: knn_distances(cfg, ex)):
        f()
    log.info("diagnostics written")
    append_experiment_log(cfg, [{"run_id": run_id, "utc_time": run_metadata(cfg, "x")["utc_time"],
                                 "step": "Diagnostics", "period": "inner validation / B1 windows / final validation (k-NN distance)",
                                 "model": "all", "params": "selected_params.json", "seeds": cfg["tuning"]["seeds"],
                                 "outputs": "diag_*.csv, figures/diag_*.png", "note": "tables/figures only; interpretation by Vagdevi"}])
    from .figures import diagnostics_figures
    diagnostics_figures(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
