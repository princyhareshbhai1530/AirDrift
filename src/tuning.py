"""Gate E1: primary four-model comparison and hyperparameter tuning inside development.

Inner development split (by target time, 25 h purge): train Mar 2013-Jun 2015, validation
Jul-Dec 2015 (configs/default.yaml `tuning`). Per seed, all candidates train on the SAME
28,000 sampled rows and are scored on ONE common evaluation subset (fixed eval_seed).

Outputs (results/REAL_UCI/):
  tuning_log.csv                    every candidate x seed x setting (+ supplementary runs)
  tuning_summary_<setting>.csv      mean/SD per candidate across seeds
  model_comparison_<setting>.csv    selected config per model family vs persistence
  selection_by_seed_<setting>.csv   per-seed winners (selection stability)
  supplementary_full_size_<setting>.csv   Ridge/tree on ALL inner-train rows (separate table)
  selected_params.json              chosen hyperparameters per setting
  selected_models_metadata.json     fitted-model metadata (features, coefficients, tree size)
  predictions_tuning_<setting>.csv.gz   per-row predictions of the selected configs
    python -m src.tuning
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from . import splits as S
from .features import eligible, feature_columns, load_model_table
from .models import MODEL_ORDER, candidate_id, candidate_pool, fit_predict, mae, params_key, rmse, select_best
from .utils import (append_experiment_log, derived_seed, interval, load_config, log, new_run_id,
                    results_dir, run_metadata, setup_logging, write_csv, write_json)

PRED_KEYS = ["station", "origin_time", "target_time", "y"]


def inner_split(cfg: dict, ex: pd.DataFrame, setting: str):
    e = eligible(ex, setting)
    e = e[e["partition"] == "development"]
    sp = S.chronological_split(e, interval(cfg["tuning"]["inner_train"]),
                               interval(cfg["tuning"]["inner_validation"]), cfg["purge_hours"])
    sp.info["_frame"] = e
    eval_idx = S.station_balanced_idx(e, sp.val_idx, cfg["tuning"]["eval_rows"], cfg["tuning"]["eval_seed"])
    return e, sp, eval_idx


def tuning_train_idx(cfg: dict, sp, setting: str, seed: int) -> np.ndarray:
    e = sp.info["_frame"]
    return S.station_balanced_idx(e, sp.train_idx, cfg["tuning"]["train_rows"], seed)


def model_metadata(est, model: str) -> dict:
    if model == "persistence":
        return {"column": est.column}
    pre, m = est.named_steps["pre"], est.named_steps["model"]
    names = list(pre.get_feature_names_out())
    md = {"n_features_after_preprocessing": len(names), "feature_names": names}
    if model == "ridge":
        md["coef"] = dict(zip(names, map(float, m.coef_)))
        md["intercept"] = float(m.intercept_)
    elif model == "tree":
        md.update(depth=int(m.get_depth()), n_leaves=int(m.get_n_leaves()))
    elif model == "knn":
        md.update(n_samples_fit=int(m.n_samples_fit_), effective_metric=str(m.effective_metric_))
    return md


def run_setting(cfg: dict, ex: pd.DataFrame, setting: str, run_id: str):
    tc = cfg["tuning"]
    e, sp, eval_idx = inner_split(cfg, ex, setting)
    ev = e.loc[eval_idx]
    pcol = feature_columns(cfg, setting)["persistence"]
    y_ev = ev["y"].to_numpy(float)
    pers_mae = mae(y_ev, ev[pcol])
    pool = candidate_pool(cfg)
    log.info("[%s] inner-train %d rows (purged %d), inner-val %d rows, eval subset %d",
             setting, len(sp.train_idx), sp.info["purged_rows"], len(sp.val_idx), len(eval_idx))
    rows, preds, meta = [], {}, {}
    for seed in tc["seeds"]:
        tr_idx = tuning_train_idx(cfg, sp, setting, seed)
        tr = e.loc[tr_idx]
        for model, params in pool:
            r = fit_predict(cfg, setting, model, params, seed, tr, {"eval": ev}, train_score=True)
            p = r["pred"]["eval"]
            cid = candidate_id(model, params)
            preds[(seed, cid)] = p
            meta[(seed, cid)] = r["estimator"]
            rows.append(dict(run_id=run_id, experiment="tuning_primary_comparison", setting=setting,
                             model=model, candidate=cid, params=params_key(params), seed=seed,
                             train_period="|".join(tc["inner_train"]), eval_period="|".join(tc["inner_validation"]),
                             train_rows=len(tr), eval_rows=len(ev),
                             mae=mae(y_ev, p), rmse=rmse(y_ev, p),
                             train_mae=mae(tr["y"], r["pred"]["__train__"]),
                             persistence_mae_same_rows=pers_mae,
                             improvement_vs_persistence=pers_mae - mae(y_ev, p),
                             fit_time_s=r["fit_s"], predict_time_s=r["predict_s"]["eval"]))
        log.info("[%s] seed %s done", setting, seed)
    logdf = pd.DataFrame(rows)

    # aggregate across seeds (sampling variability)
    g = logdf.groupby(["model", "candidate", "params"], sort=False)
    summ = g.agg(mae_mean=("mae", "mean"), mae_sd=("mae", "std"), rmse_mean=("rmse", "mean"),
                 rmse_sd=("rmse", "std"), train_mae_mean=("train_mae", "mean"),
                 improvement_mean=("improvement_vs_persistence", "mean"),
                 improvement_sd=("improvement_vs_persistence", "std"),
                 fit_time_mean_s=("fit_time_s", "mean"), predict_time_mean_s=("predict_time_s", "mean"),
                 n_seeds=("seed", "nunique")).reset_index()
    summ.insert(0, "setting", setting)
    selected, comp = {}, []
    for m in MODEL_ORDER:
        sm = summ[summ["model"] == m]
        best = sm.loc[select_best(sm, "mae_mean")]
        selected[m] = json.loads(best["params"])
        comp.append(best)
    comp = pd.DataFrame(comp).reset_index(drop=True)
    comp["persistence_mae_same_rows"] = pers_mae
    comp["train_rows_per_seed"] = tc["train_rows"]
    comp["eval_rows"] = len(ev)
    comp["variability_label"] = "mean +/- SD across sampling seeds (training-sample variability)"

    by_seed = (logdf.loc[[select_best(g, "mae") for _, g in logdf.groupby(["model", "seed"])],
                         ["setting", "model", "seed", "candidate", "mae"]].sort_values(["model", "seed"]))

    # row identifiers of every training sample and of the common evaluation subset
    ids = [ev[["station", "target_time"]].assign(setting=setting, role="eval", seed="all")]
    for seed in tc["seeds"]:
        ids.append(e.loc[tuning_train_idx(cfg, sp, setting, seed), ["station", "target_time"]]
                   .assign(setting=setting, role="train", seed=seed))
    ids = pd.concat(ids, ignore_index=True)

    # per-row predictions of the selected configurations
    pr = []
    for seed in tc["seeds"]:
        d = ev[PRED_KEYS].copy()
        d.insert(0, "seed", seed)
        d.insert(0, "setting", setting)
        d.insert(0, "experiment", "tuning_primary_comparison")
        for m in MODEL_ORDER:
            d[f"pred_{m}"] = preds[(seed, candidate_id(m, selected[m]))]
        pr.append(d)
    pr = pd.concat(pr, ignore_index=True).rename(columns={"y": "y_true"})

    # fitted-model metadata (first seed) for selected configs
    s0 = tc["seeds"][0]
    md = {m: {"candidate": candidate_id(m, selected[m]), "seed": s0,
              **model_metadata(meta[(s0, candidate_id(m, selected[m]))], m)} for m in MODEL_ORDER}

    # supplementary: larger Ridge/tree runs on ALL inner-train rows (never mixed with the primary ranking)
    sup = []
    tr_all = e.loc[sp.train_idx]
    for m in tc.get("supplementary_full_size", []):
        r = fit_predict(cfg, setting, m, selected[m], tc["seeds"][0], tr_all, {"eval": ev}, train_score=True)
        p = r["pred"]["eval"]
        sup.append(dict(run_id=run_id, experiment="supplementary_full_size", setting=setting, model=m,
                        candidate=candidate_id(m, selected[m]), params=params_key(selected[m]),
                        seed=tc["seeds"][0], train_period="|".join(tc["inner_train"]),
                        eval_period="|".join(tc["inner_validation"]), train_rows=len(tr_all), eval_rows=len(ev),
                        mae=mae(y_ev, p), rmse=rmse(y_ev, p), train_mae=mae(tr_all["y"], r["pred"]["__train__"]),
                        persistence_mae_same_rows=pers_mae, improvement_vs_persistence=pers_mae - mae(y_ev, p),
                        fit_time_s=r["fit_s"], predict_time_s=r["predict_s"]["eval"]))
    sup = pd.DataFrame(sup)
    split_info = {"inner_train_rows_after_purge": len(sp.train_idx), "purged_rows": sp.info["purged_rows"],
                  "sampling": "station-balanced",
                  "inner_validation_rows": len(sp.val_idx), "eval_subset_rows": len(ev),
                  "eval_seed": tc["eval_seed"]}
    return logdf, summ, comp, by_seed, pr, selected, md, sup, split_info, ids


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--settings", nargs="*", default=None)
    args = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    out = results_dir(cfg)
    ex = load_model_table(cfg)
    run_id = new_run_id("E1")
    logs, selected_all, md_all, info_all = [], {}, {}, {}
    for setting in args.settings or cfg["tuning"]["settings"]:
        logdf, summ, comp, by_seed, pr, sel, md, sup, info, ids = run_setting(cfg, ex, setting, run_id)
        write_csv(ids, out / f"row_ids_tuning_{setting}.csv.gz")
        logs += [logdf, sup]
        selected_all[setting], md_all[setting], info_all[setting] = sel, md, info
        write_csv(summ, out / f"tuning_summary_{setting}.csv")
        write_csv(comp, out / f"model_comparison_{setting}.csv")
        write_csv(by_seed, out / f"selection_by_seed_{setting}.csv")
        write_csv(sup, out / f"supplementary_full_size_{setting}.csv")
        write_csv(pr, out / f"predictions_tuning_{setting}.csv.gz")
    write_csv(pd.concat(logs, ignore_index=True), out / "tuning_log.csv")
    write_json({"run_id": run_id, "selection_rule": "lowest mean validation MAE across seeds within each model family; exact ties -> simpler setting",
                "selected": selected_all, "split": info_all, "tuning_config": cfg["tuning"],
                "meta": run_metadata(cfg, "tuning")}, out / "selected_params.json")
    write_json(md_all, out / "selected_models_metadata.json")
    append_experiment_log(cfg, [{
        "run_id": run_id, "utc_time": run_metadata(cfg, "x")["utc_time"], "step": "E1 tuning",
        "period": f"train {cfg['tuning']['inner_train']} / val {cfg['tuning']['inner_validation']}",
        "model": "persistence, ridge, tree, knn (full grids)", "params": f"selected: {selected_all}",
        "seeds": cfg["tuning"]["seeds"], "outputs": "tuning_log.csv, model_comparison_*.csv, selected_params.json",
        "note": "primary 28k-row matched comparison + supplementary full-size Ridge/tree"}])
    log.info("selected: %s", selected_all)
    return 0


if __name__ == "__main__":
    sys.exit(main())
