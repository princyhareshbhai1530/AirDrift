"""POST-FREEZE EXPLORATORY ANALYSES (development / inner-validation data only).

These were run after the locked test, to explain an unexpected outcome (k-NN's large error).
They use only the Step 5 inner split (train Mar 2013-Jun 2015, validation Jul-Dec 2015), never
the locked test, and they were NOT used to change any frozen setting or reported test result.

E-A  Residual target ("learn the change"): every learned model is refit to predict
     d = PM2.5(t+1) - PM2.5(t) and the forecast is PM2.5(t) + d_hat. If k-NN fails because it
     averages neighbours' LEVELS, this should shrink its error most.
E-B  k-NN feature sets (curse of dimensionality / irrelevant features): all inputs vs the four
     PM2.5 inputs only vs PM2.5 + weather; same k and weighting as Step 5.
E-C  Distance concentration: relative contrast (d_max - d_min) / d_min of query-to-training
     distances for each feature set (lower = distances less informative).
Same rows as Step 5: 28,000 station-balanced training rows per seed (seeds 0-4) and the common
10,000-row evaluation subset.  Outputs: exploratory_residual_target.csv,
exploratory_knn_features.csv, exploratory_distance_contrast.csv
    python -m src.exploratory
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, RegressorMixin, clone

from .experiments_h2 import selected_params
from .features import feature_columns, load_model_table
from .models import build_estimator, fit_predict, mae, rmse
from .tuning import inner_split, tuning_train_idx
from .utils import (append_experiment_log, load_config, log, new_run_id, results_dir, run_metadata, setup_logging,
                    write_csv)


class ResidualOnPersistence(RegressorMixin, BaseEstimator):
    """Fit `base` to y - X[offset]; predict X[offset] + base(X)."""

    def __init__(self, base=None, offset: str = "PM2.5__t0"):
        self.base = base
        self.offset = offset

    def fit(self, X, y):
        self.base_ = clone(self.base).fit(X, np.asarray(y, float) - X[self.offset].to_numpy(float))
        return self

    def predict(self, X):
        return X[self.offset].to_numpy(float) + self.base_.predict(X)


def feature_set_cfg(cfg: dict, name: str) -> dict:
    """Config copy whose primary feature list is restricted for the k-NN feature-set study."""
    c = {**cfg, "features": dict(cfg["features"])}
    if name == "pm25_only":
        c["features"].update(current_numeric=["PM2.5"], cyclical=False, station_feature=False, wind_encoding="none")
    elif name == "pm25_weather":
        c["features"].update(current_numeric=["PM2.5", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"],
                             station_feature=False)
    return c


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    setting = "primary"
    ex = load_model_table(cfg)
    sel = selected_params(cfg)[setting]
    e, sp, eval_idx = inner_split(cfg, ex, setting)
    ev = e.loc[eval_idx]
    y = ev["y"].to_numpy(float)
    pcol = feature_columns(cfg, setting)["persistence"]
    pers = mae(y, ev[pcol])
    run_id = new_run_id("EXPL")
    A, B, C = [], [], []
    for seed in cfg["tuning"]["seeds"]:
        tr = e.loc[tuning_train_idx(cfg, sp, setting, seed)]
        for m in ("ridge", "tree", "knn"):
            for target in ("level", "change"):
                est = build_estimator(cfg, setting, m, sel[m], seed)
                if target == "change":
                    est = ResidualOnPersistence(est, offset=pcol)
                est.fit(tr, tr["y"].to_numpy(float))
                p = est.predict(ev)
                A.append(dict(run_id=run_id, seed=seed, model=m, target=target, params=str(sel[m]),
                              mae=mae(y, p), rmse=rmse(y, p), persistence_mae=pers,
                              improvement_vs_persistence=pers - mae(y, p)))
        for fs in ("all_inputs", "pm25_weather", "pm25_only"):
            c = cfg if fs == "all_inputs" else feature_set_cfg(cfg, fs)
            for target in ("level", "change"):
                est = build_estimator(c, setting, "knn", sel["knn"], seed)
                if target == "change":
                    est = ResidualOnPersistence(est, offset=pcol)
                est.fit(tr, tr["y"].to_numpy(float))
                p = est.predict(ev)
                n_dim = len(feature_columns(c, setting)["numeric"])
                B.append(dict(run_id=run_id, seed=seed, feature_set=fs, target=target, n_numeric_inputs=n_dim,
                              mae=mae(y, p), persistence_mae=pers, improvement_vs_persistence=pers - mae(y, p)))
            if seed == cfg["tuning"]["seeds"][0]:
                base = build_estimator(c, setting, "knn", sel["knn"], seed).fit(tr, tr["y"])
                Z_tr = np.asarray(base[:-1].transform(tr.sample(3000, random_state=seed)), float)
                Z_q = np.asarray(base[:-1].transform(ev.sample(500, random_state=seed)), float)
                d = cdist(Z_q, Z_tr)
                dmin = np.maximum(d.min(1), 1e-12)
                C.append(dict(run_id=run_id, feature_set=fs, n_model_inputs=Z_tr.shape[1],
                              relative_contrast_median=float(np.median((d.max(1) - dmin) / dmin)),
                              nn_to_median_distance_ratio=float(np.median(d.min(1) / np.median(d, 1)))))
        log.info("exploratory seed %s done", seed)
    out = results_dir(cfg)
    write_csv(pd.DataFrame(A), out / "exploratory_residual_target.csv")
    write_csv(pd.DataFrame(B), out / "exploratory_knn_features.csv")
    write_csv(pd.DataFrame(C), out / "exploratory_distance_contrast.csv")
    append_experiment_log(cfg, [{"run_id": run_id, "utc_time": run_metadata(cfg, "x")["utc_time"],
                                 "step": "POST-FREEZE exploratory", "period": "inner split (development only)",
                                 "model": "ridge/tree/knn residual target; knn feature sets", "params": "Step 5",
                                 "seeds": cfg["tuning"]["seeds"],
                                 "outputs": "exploratory_*.csv", "note": "explains k-NN failure; no frozen setting changed"}])
    return 0


if __name__ == "__main__":
    sys.exit(main())
