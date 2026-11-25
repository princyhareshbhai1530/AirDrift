"""H1: does blocked-random (R) vs chronological (C) validation change the selected model, and
how do those selections score on the SAME next future block?   Spec: docs/h1_spec.md (Vagdevi).

At each forecast origin O (inside development) and seed s:
  history / refit pool = usable rows with target in [development start, O - 25 h)
  validation weeks     = complete Monday-Sunday weeks of target time in [first target, O)
  Protocol R           = 4 weeks drawn with numpy default_rng(s); training = rest of the pool
                         minus 25 h purges around each week (may be later than validation)
  Protocol C           = the latest 4 weeks; training = pool rows before them minus 25 h purge
  Budgets              = 28,000 station-balanced training rows (same seed) for R, C and the
                         refit; validation = all usable rows, subsampled to the smaller of the
                         R and C counts
  Selection            = lowest validation MAE, exact ties -> simpler setting
  Refit + future       = EVERY candidate refit on one common 28,000-row station-balanced sample
                         of the pool and scored on every usable row of [O, O + 28 days)
  Regret               = future MAE(selected) - best future MAE in the pool (descriptive only)

Outputs (results/REAL_UCI/):
  h1_candidates.csv            one row per origin x seed x protocol x candidate (spec section 9)
  h1_selections.csv            one row per origin x seed x protocol (overall selection, spec section 9)
  h1_selections_by_family.csv  same, selecting within each model family (hyperparameter choice)
  h1_purge_log.csv             origin, seed, protocol, n_purged (+ pool/validation sizes)
  h1_splits.csv                validation weeks per origin x seed x protocol (timeline figure)
  predictions_h1.csv.gz        per-row future predictions of both selections and persistence
    python -m src.experiments_h1
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from . import splits as S
from .features import eligible, load_model_table
from .models import MODEL_ORDER, candidate_id, candidate_pool, fit_predict, mae, params_key, rmse, select_best
from .utils import (append_experiment_log, derived_seed, interval, load_config, log, new_run_id, pm25_category,
                    results_dir, run_metadata, setup_logging, write_csv, write_json)

DAY = pd.Timedelta(days=1)
H = pd.Timedelta(hours=1)


def mix(df: pd.DataFrame, cfg: dict, prefix: str) -> dict:
    """Season and PM2.5-level composition of a block (alternative explanations, spec section 10)."""
    out = {f"{prefix}_pm25_mean": float(df["y"].mean()), f"{prefix}_pm25_median": float(df["y"].median())}
    for s in cfg["seasons"]:
        out[f"{prefix}_share_{s}"] = float((df["season"] == s).mean())
    cats = pm25_category(df["y"], cfg).value_counts(normalize=True)
    for c in cfg["pm25_categories"]["labels"]:
        out[f"{prefix}_share_pm25_{c}"] = float(cats.get(c, 0.0))
    return out


def run_origin(cfg: dict, e: pd.DataFrame, origin: str, seed: int, setting: str, run_id: str):
    hc = cfg["h1"]
    O = pd.Timestamp(origin)
    dev0, dev1 = interval(cfg["partitions"]["development"])
    hours = cfg["purge_hours"]
    pool = (dev0, O - hours * H)
    weeks_range = (e["target_time"].min(), O)
    fut = (O, O + hc["future_block_days"] * DAY)
    if fut[1] > dev1:
        raise ValueError(f"future block for origin {origin} leaves the development period")
    nw = hc["n_validation_weeks"]
    sp = {"R": S.protocol_r_split(e, pool, nw, hours, seed=seed, week_range=weeks_range),
          "C": S.protocol_c_split(e, pool, nw, hours, week_range=weeks_range)}
    n_va = min(len(sp["R"].val_idx), len(sp["C"].val_idx))
    if hc.get("validation_rows"):
        n_va = min(n_va, int(hc["validation_rows"]))
    sets = {p: (S.station_balanced_idx(e, sp[p].train_idx, hc["train_rows"], seed),
                S.sample_idx(sp[p].val_idx, n_va, derived_seed("h1_val", p, origin, seed)))
            for p in ("R", "C")}
    pool_idx = e.index[S.in_interval(e, *pool)].to_numpy()
    refit_idx = S.station_balanced_idx(e, pool_idx, hc["train_rows"], seed)
    fut_idx = e.index[S.in_interval(e, *fut)].to_numpy()
    fut_idx = S.sample_idx(fut_idx, hc.get("future_rows"), derived_seed("h1_future", origin))
    F_df = e.loc[fut_idx]
    y_f = F_df["y"].to_numpy(float)

    models = MODEL_ORDER if hc.get("include_persistence_in_pool", True) else MODEL_ORDER[1:]
    rows, fut_pred = [], {}
    for model, params in candidate_pool(cfg, models):
        cid = candidate_id(model, params)
        r = fit_predict(cfg, setting, model, params, seed, e.loc[refit_idx], {"future": F_df})
        fut_pred[cid] = r["pred"]["future"]
        f_mae, f_rmse = mae(y_f, fut_pred[cid]), rmse(y_f, fut_pred[cid])
        for proto, (tr_i, va_i) in sets.items():
            va = e.loc[va_i]
            rv = fit_predict(cfg, setting, model, params, seed, e.loc[tr_i], {"val": va})
            rows.append(dict(run_id=run_id, setting=setting, origin=origin, seed=seed, protocol=proto,
                             model=model, candidate=cid, params=params_key(params),
                             validation_MAE=mae(va["y"], rv["pred"]["val"]),
                             validation_RMSE=rmse(va["y"], rv["pred"]["val"]),
                             future_MAE=f_mae, future_RMSE=f_rmse,
                             n_train=len(tr_i), n_validation=len(va_i), n_future=len(F_df), n_refit=len(refit_idx),
                             fit_seconds=rv["fit_s"], predict_seconds=rv["predict_s"]["val"],
                             refit_seconds=r["fit_s"], future_predict_seconds=r["predict_s"]["future"]))
    cand = pd.DataFrame(rows)

    fmix = mix(F_df, cfg, "future")
    vmix = {p: mix(e.loc[sets[p][1]], cfg, "val") for p in ("R", "C")}
    weeks_str = {p: " ".join(pd.Timestamp(w).strftime("%Y-%m-%d") for w in sp[p].info["val_weeks"]) for p in sp}
    pers = cand.loc[(cand.model == "persistence") & (cand.protocol == "R"), "future_MAE"]
    sel_rows = {"overall": [], "family": []}
    for scope in ["overall", *[m for m in models if m != "persistence"]]:
        picks = {}
        for proto in ("R", "C"):
            cs = cand[cand.protocol == proto]
            if scope != "overall":
                cs = cs[cs.model == scope]
            pick = cs.loc[select_best(cs, "validation_MAE")]
            best_f = cs.loc[select_best(cs, "future_MAE")]
            picks[proto] = pick["candidate"]
            rec = dict(run_id=run_id, setting=setting, origin=origin, seed=seed, protocol=proto, scope=scope,
                       selected_model=pick["model"], selected_candidate=pick["candidate"],
                       selected_params=pick["params"], validation_MAE=pick["validation_MAE"],
                       validation_RMSE=pick["validation_RMSE"], future_MAE=pick["future_MAE"],
                       future_RMSE=pick["future_RMSE"], best_possible_candidate=best_f["candidate"],
                       best_possible_future_MAE=best_f["future_MAE"],
                       regret=pick["future_MAE"] - best_f["future_MAE"],
                       optimism_gap=pick["future_MAE"] - pick["validation_MAE"],
                       persistence_future_MAE=float(pers.iloc[0]) if len(pers) else np.nan,
                       validation_weeks=weeks_str[proto], n_train=len(sets[proto][0]),
                       n_validation=n_va, n_future=len(F_df), **vmix[proto], **fmix)
            sel_rows["overall" if scope == "overall" else "family"].append(rec)
        for r in sel_rows["overall" if scope == "overall" else "family"][-2:]:
            r["protocols_agree"] = picks["R"] == picks["C"]

    purge = [dict(origin=origin, seed=seed, protocol=p, n_purged=sp[p].info["purged_rows"],
                  n_train_pool=len(sp[p].train_idx), n_validation_available=len(sp[p].val_idx),
                  n_refit_pool=len(pool_idx), n_future=len(F_df), validation_weeks=weeks_str[p]) for p in sp]
    splits = [dict(origin=origin, seed=seed, protocol=p, val_week_start=a, val_week_end=b,
                   pool_start=pool[0], pool_end=pool[1], future_start=fut[0], future_end=fut[1])
              for p in sp for a, b in sp[p].val_blocks]
    pr = F_df[["station", "origin_time", "target_time", "y"]].rename(columns={"y": "y_true"}).copy()
    pr.insert(0, "seed", seed); pr.insert(0, "origin", origin); pr.insert(0, "setting", setting)
    for r in sel_rows["overall"]:
        pr[f"selected_{r['protocol']}"] = r["selected_candidate"]
        pr[f"pred_{r['protocol']}"] = fut_pred[r["selected_candidate"]]
    if "persistence" in fut_pred:
        pr["pred_persistence"] = fut_pred["persistence"]
    return (cand, pd.DataFrame(sel_rows["overall"]), pd.DataFrame(sel_rows["family"]),
            pd.DataFrame(purge), pd.DataFrame(splits), pr)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--origins", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--settings", nargs="*", default=None, help="e.g. strict_latency (sensitivity check)")
    args = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    out = results_dir(cfg)
    ex = load_model_table(cfg)
    run_id = new_run_id("H1")
    if args.settings:
        cfg["h1"]["settings"] = args.settings
    hc = cfg["h1"]
    origins = args.origins or hc["origins"]
    seeds = args.seeds if args.seeds is not None else hc["seeds"]
    parts = {k: [] for k in ("cand", "sel", "fam", "purge", "splits", "pred")}
    for setting in hc["settings"]:
        e = eligible(ex, setting)
        e = e[e["partition"] == "development"]
        for o in origins:
            for s in seeds:
                res = run_origin(cfg, e, o, s, setting, run_id)
                for k, v in zip(parts, res):
                    parts[k].append(v)
                sel = res[1].set_index("protocol")
                log.info("[%s] origin %s seed %s: R->%s C->%s", setting, o, s,
                         sel.loc["R", "selected_candidate"], sel.loc["C", "selected_candidate"])
    sfx = "" if hc["settings"] == ["primary"] else "_" + "_".join(hc["settings"])
    names = {"cand": "h1_candidates", "sel": "h1_selections", "fam": "h1_selections_by_family",
             "purge": "h1_purge_log", "splits": "h1_splits"}
    for k, n in names.items():
        write_csv(pd.concat(parts[k], ignore_index=True), out / f"{n}{sfx}.csv")
    write_csv(pd.concat(parts["pred"], ignore_index=True), out / f"predictions_h1{sfx}.csv.gz")
    write_json({"run_id": run_id, "h1_config": hc, "meta": run_metadata(cfg, "h1")}, out / f"h1_run{sfx}.json")
    append_experiment_log(cfg, [{
        "run_id": run_id, "utc_time": run_metadata(cfg, "x")["utc_time"], "step": "H1 validation protocol",
        "period": f"origins {origins}, future {hc['future_block_days']} d",
        "model": "23-candidate pool", "params": "grids in configs/default.yaml", "seeds": seeds,
        "outputs": "h1_candidates.csv, h1_selections.csv, h1_selections_by_family.csv, h1_purge_log.csv",
        "note": "docs/h1_spec.md: station-balanced budgets, refit on common pool sample, common future block"}])
    try:
        from .figures import h1_figures
        h1_figures(cfg)
    except Exception as exc:
        log.warning("H1 figures failed: %s", exc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
