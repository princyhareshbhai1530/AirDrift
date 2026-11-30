"""H2: training-history recency.   Spec: docs/h2_spec.md (Vagdevi).

Common setup: training rows = usable development rows with target before 2016-01-01 minus the
25 h purge; evaluation = ONE fixed set of 20,000 station-balanced Jan-Jun 2016 rows (seed 0,
saved to h2_eval_rows.csv); hyperparameters fixed to the Step 5 selections; seeds 0-4.

B1 (practical windows, 3/6/12 months/full, all ending 2016-01-01):
    natural = every usable row of the window (one run; tree random_state = seed 0). The spec
              lists Ridge/tree only; k-NN is also run because it proved fast enough.
    capped  = 22,000 station-balanced rows per window, 5 seeds, all four models.
B2 (controlled recency): one-year samples older (Mar 2013-Feb 2014), middle (Mar 2014-Feb 2015,
    optional in the spec) and newer (Jan-Dec 2015). Every sample draws the same number of rows in
    each of the 576 station x target-month x 6-hour-block cells (35, or the smallest available
    count across samples), so size and station/month/time-of-day mix are identical.

Outputs: h2_eval_rows.csv, h2_b1_windows.csv, h2_b2_recency.csv, h2_b2_paired.csv,
         h2_b2_cells.csv, h2_balance.csv, h2_b2_imbalance_note.md,
         predictions_h2_b1.csv.gz, predictions_h2_b2.csv.gz
    python -m src.experiments_h2 [--part b1|b2|both]
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from . import splits as S
from .features import eligible, feature_columns, load_model_table
from .models import MODEL_ORDER, candidate_id, fit_predict, mae, params_key, rmse
from .utils import (append_experiment_log, derived_seed, interval, load_config, log, new_run_id, read_json,
                    results_dir, run_metadata, setup_logging, write_csv, write_json)

BAL_NUM = ["PM2.5__t0", "y", "TEMP__t0", "DEWP__t0", "PRES__t0", "WSPM__t0"]
MISS = ["PM10__t0", "SO2__t0", "NO2__t0", "CO__t0", "O3__t0", "TEMP__t0", "PRES__t0", "DEWP__t0",
        "RAIN__t0", "WSPM__t0", "wd__t0"]
SMD_VARS = ["y", "PM2.5__t0", "PM10__t0", "SO2__t0", "NO2__t0", "CO__t0", "O3__t0",
            "TEMP__t0", "PRES__t0", "DEWP__t0", "RAIN__t0", "WSPM__t0"]


def selected_params(cfg: dict) -> dict:
    p = results_dir(cfg) / "selected_params.json"
    if not p.exists():
        raise FileNotFoundError("run `python -m src.tuning` first (H2 uses the Step 5 selections)")
    return read_json(p)["selected"]


def common_setup(cfg: dict, ex: pd.DataFrame, setting: str):
    hc = cfg["h2"]
    e = eligible(ex, setting)
    end = pd.Timestamp(hc["window_end"])
    dev = e[(e["partition"] == "development")]
    purge = S.purge_before_mask(dev, end, cfg["purge_hours"])
    dev = dev[~purge]
    fv = e[e["partition"] == "final_validation"]
    ev = fv.loc[S.station_balanced_idx(fv, fv.index.to_numpy(), hc["eval_rows"], hc["eval_seed"])]
    return dev, ev, int(purge.sum())


def balance_rows(df: pd.DataFrame, group: str, label: str, seed) -> list[dict]:
    out = [dict(group=group, sample_or_window=label, seed=seed, statistic="rows", value=len(df))]
    for col, name in (("station", "station"), ("month", "month"), ("block6h", "block6h")):
        for k, v in df[col].value_counts().sort_index().items():
            out.append(dict(group=group, sample_or_window=label, seed=seed, statistic=f"rows_{name}_{k}", value=int(v)))
    for v in BAL_NUM:
        nm = "target" if v == "y" else v.replace("__t0", "")
        if v in ("PM2.5__t0", "y"):
            for st, val in (("mean", df[v].mean()), ("median", df[v].median()), ("p90", df[v].quantile(0.9))):
                out.append(dict(group=group, sample_or_window=label, seed=seed, statistic=f"{nm}_{st}", value=float(val)))
        else:
            out.append(dict(group=group, sample_or_window=label, seed=seed, statistic=f"{nm}_mean", value=float(df[v].mean())))
    for v in MISS:
        out.append(dict(group=group, sample_or_window=label, seed=seed,
                        statistic=f"missing_pct_{v.replace('__t0', '')}", value=float(100 * df[v].isna().mean())))
    return out


def _fit_eval(cfg, setting, model, params, seed, tr, ev, y_v, pers):
    r = fit_predict(cfg, setting, model, params, seed, tr, {"val": ev})
    p = r["pred"]["val"]
    return p, dict(model=model, candidate=candidate_id(model, params), params=params_key(params), n_train=len(tr),
                   n_eval=len(ev), eval_MAE=mae(y_v, p), eval_RMSE=rmse(y_v, p),
                   improvement_vs_persistence=pers - mae(y_v, p), fit_seconds=r["fit_s"],
                   predict_seconds=r["predict_s"]["val"])


def run_b1(cfg: dict, ex: pd.DataFrame, run_id: str):
    hc, bc = cfg["h2"], cfg["h2"]["b1"]
    sel = selected_params(cfg)
    end = pd.Timestamp(hc["window_end"])
    dev0 = pd.Timestamp(cfg["partitions"]["development"][0])
    W, B, P, IDS = [], [], [], []
    for setting in hc["settings"]:
        dev, ev, n_purged = common_setup(cfg, ex, setting)
        IDS.append(ev[["station", "target_time"]].assign(setting=setting))
        y_v = ev["y"].to_numpy(float)
        pers = mae(y_v, ev[feature_columns(cfg, setting)["persistence"]])
        B += balance_rows(ev, "evaluation", "Jan-Jun 2016 evaluation rows", "")
        for w in bc["window_months"]:
            start = dev0 if w == "full" else max(dev0, end - pd.DateOffset(months=int(w)))
            label = f"{w}m" if w != "full" else "full"
            win = dev[S.in_interval(dev, start, end)]
            B += balance_rows(win, "B1 natural", label, "")
            runs = [("natural", None, win)]
            for seed in hc["seeds"]:
                cap = win.loc[S.station_balanced_idx(win, win.index.to_numpy(), bc["capped_rows"], seed)]
                runs.append(("capped", seed, cap))
                if seed == hc["seeds"][0]:
                    B += balance_rows(cap, "B1 capped", label, seed)
            for version, seed, tr in runs:
                pr = ev[["station", "origin_time", "target_time", "y"]].rename(columns={"y": "y_true"}).copy()
                pr.insert(0, "seed", "" if seed is None else seed)
                pr.insert(0, "version", version); pr.insert(0, "window", label); pr.insert(0, "setting", setting)
                models = bc["natural_models"] if version == "natural" else MODEL_ORDER
                for m in models:
                    p, rec = _fit_eval(cfg, setting, m, sel[setting][m], seed if seed is not None else hc["seeds"][0],
                                       tr, ev, y_v, pers)
                    pr[f"pred_{m}"] = p
                    W.append(dict(run_id=run_id, setting=setting, window=label, version=version,
                                  seed="" if seed is None else seed, window_start=start, window_end=end,
                                  purged_rows_before_end=n_purged, persistence_MAE_same_rows=pers, **rec))
                P.append(pr)
                log.info("[B1 %s] %s %s seed=%s n=%d", setting, label, version, seed, len(tr))
    return pd.DataFrame(W), B, pd.concat(P, ignore_index=True), pd.concat(IDS, ignore_index=True)


def b2_cell_quota(samples: dict[str, pd.DataFrame], cells: list[str], per_cell: int) -> pd.DataFrame:
    """Rows available per cell in each sample and the common quota min(per_cell, all counts)."""
    counts = pd.concat({k: d.groupby(cells).size() for k, d in samples.items()}, axis=1).fillna(0).astype(int)
    counts["quota"] = np.minimum(per_cell, counts.min(axis=1))
    return counts


def draw_cells(df: pd.DataFrame, cells: list[str], quota: pd.Series, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = []
    for key, idx in sorted(df.groupby(cells).indices.items()):
        q = int(quota.get(key, 0))
        if q:
            out.append(rng.choice(df.index[idx], size=q, replace=False))
    return np.sort(np.concatenate(out))


def smd_rows(first: pd.DataFrame, second: pd.DataFrame) -> list[dict]:
    """Standardized mean difference (first - second) / pooled SD for each variable."""
    rows = []
    for v in SMD_VARS:
        sd = np.sqrt((first[v].var() + second[v].var()) / 2)
        rows.append(dict(variable=v, mean_first=first[v].mean(), mean_second=second[v].mean(),
                         smd=(first[v].mean() - second[v].mean()) / sd if sd > 0 else 0.0))
    return rows


def run_b2(cfg: dict, ex: pd.DataFrame, run_id: str):
    hc, bc = cfg["h2"], cfg["h2"]["b2"]
    sel = selected_params(cfg)
    cells = ["station", "month", "block6h"]  # month = calendar month of the target
    R, PAIR, B, P, CELLS, SMD = [], [], [], [], [], []
    for setting in hc["settings"]:
        dev, ev, _ = common_setup(cfg, ex, setting)
        y_v = ev["y"].to_numpy(float)
        pers_abs = np.abs(y_v - ev[feature_columns(cfg, setting)["persistence"]].to_numpy(float))
        pers = float(pers_abs.mean())
        samples = {k: dev[S.in_interval(dev, *interval(v))] for k, v in bc["samples"].items()}
        quota_df = b2_cell_quota(samples, cells, bc["rows_per_cell"])
        CELLS.append(quota_df.reset_index().assign(setting=setting))
        for seed in hc["seeds"]:
            drawn = {k: d.loc[draw_cells(d, cells, quota_df["quota"], derived_seed("b2", k, seed))]
                     for k, d in samples.items()}
            for k, d in drawn.items():
                B += balance_rows(d, "B2", k, seed)
            for a, b in bc["compare"]:
                for r in smd_rows(drawn[a], drawn[b]):
                    SMD.append(dict(setting=setting, seed=seed, comparison=f"{a} vs {b}", **r))
            pr = ev[["station", "origin_time", "target_time", "y"]].rename(columns={"y": "y_true"}).copy()
            pr.insert(0, "seed", seed); pr.insert(0, "setting", setting)
            abs_err = {}
            for m in MODEL_ORDER:
                for k, d in drawn.items():
                    p, rec = _fit_eval(cfg, setting, m, sel[setting][m], seed, d, ev, y_v, pers)
                    pr[f"pred_{m}_{k}"] = p
                    abs_err[(m, k)] = np.abs(y_v - p)
                    R.append(dict(run_id=run_id, setting=setting, seed=seed, sample=k,
                                  period="|".join(bc["samples"][k]), **rec))
                for a, b in bc["compare"]:
                    d = abs_err[(m, a)] - abs_err[(m, b)]
                    PAIR.append(dict(run_id=run_id, setting=setting, seed=seed, model=m, comparison=f"{a} - {b}",
                                     n_train_each=len(drawn[a]), n_eval=len(ev),
                                     mae_a=float(abs_err[(m, a)].mean()), mae_b=float(abs_err[(m, b)].mean()),
                                     paired_diff_mean=float(d.mean()), share_rows_a_better=float((d < 0).mean())))
            P.append(pr)
            log.info("[B2 %s] seed %s rows/sample=%s", setting, seed, {k: len(v) for k, v in drawn.items()})
    return (pd.DataFrame(R), pd.DataFrame(PAIR), B, pd.concat(P, ignore_index=True),
            pd.concat(CELLS, ignore_index=True), pd.DataFrame(SMD))


def imbalance_note(smd: pd.DataFrame, cells: pd.DataFrame, threshold: float = 0.1) -> str:
    lines = ["# H2-B2 remaining imbalance (auto-generated by src/experiments_h2.py)", "",
             "Station, target month and 6-hour block are identical across samples by construction "
             f"(cells short of the 35-row quota: {int((cells['quota'] < 35).sum())} of {len(cells)}). "
             f"Variables below differ by |SMD| > {threshold} (mean over seeds); they are NOT removed by "
             "matching and must be reported as alternative explanations.", ""]
    g = smd.groupby(["setting", "comparison", "variable"])[["mean_first", "mean_second", "smd"]].mean().reset_index()
    for (setting, comp), d in g.groupby(["setting", "comparison"]):
        lines.append(f"## {setting}: {comp} (SMD = (first - second) / pooled SD)")
        big = d[d["smd"].abs() > threshold]
        if big.empty:
            lines.append(f"- no variable exceeds |SMD| {threshold}")
        for r in big.itertuples():
            first, second = comp.split(" vs ")
            lines.append(f"- {r.variable}: {first} mean {r.mean_first:.3f}, {second} mean {r.mean_second:.3f}, SMD {r.smd:+.3f}")
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--part", choices=["b1", "b2", "both"], default="both")
    ap.add_argument("--settings", nargs="*", default=None, help="e.g. strict_latency (sensitivity check)")
    args = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    if args.settings:
        cfg["h2"]["settings"] = args.settings
    sfx = "" if cfg["h2"]["settings"] == ["primary"] else "_" + "_".join(cfg["h2"]["settings"])
    out = results_dir(cfg)
    ex = load_model_table(cfg)
    run_id = new_run_id("H2")
    entries, bal = [], []
    if args.part in ("b1", "both"):
        w, b, pr, ids = run_b1(cfg, ex, run_id)
        bal += b
        write_csv(w, out / f"h2_b1_windows{sfx}.csv")
        write_csv(pr, out / f"predictions_h2_b1{sfx}.csv.gz")
        write_csv(ids, out / f"h2_eval_rows{sfx}.csv")
        entries.append({"run_id": run_id, "step": "H2-B1 windows", "period": "windows ending 2016-01-01; eval 20k Jan-Jun 2016",
                        "model": "4 models, Step 5 params", "params": "selected_params.json", "seeds": cfg["h2"]["seeds"],
                        "outputs": "h2_b1_windows.csv, h2_eval_rows.csv", "note": "natural + capped (22k station-balanced)"})
    if args.part in ("b2", "both"):
        r, pair, b, pr, cells, smd = run_b2(cfg, ex, run_id)
        bal += b
        write_csv(r, out / f"h2_b2_recency{sfx}.csv")
        write_csv(pair, out / f"h2_b2_paired{sfx}.csv")
        write_csv(cells, out / f"h2_b2_cells{sfx}.csv")
        write_csv(smd, out / f"h2_b2_smd{sfx}.csv")
        write_csv(pr, out / f"predictions_h2_b2{sfx}.csv.gz")
        (out / f"h2_b2_imbalance_note{sfx}.md").write_text(imbalance_note(smd, cells), encoding="utf-8")
        entries.append({"run_id": run_id, "step": "H2-B2 controlled recency", "period": str(cfg["h2"]["b2"]["samples"]),
                        "model": "4 models, Step 5 params", "params": "selected_params.json", "seeds": cfg["h2"]["seeds"],
                        "outputs": "h2_b2_recency.csv, h2_b2_paired.csv, h2_b2_cells.csv",
                        "note": "576 cells station x month x 6h block, 35 rows/cell"})
    if bal:
        p = out / f"h2_balance{sfx}.csv"
        new = pd.DataFrame(bal)
        if args.part != "both" and p.exists():  # keep the other part's rows
            old = pd.read_csv(p)
            keep = old["group"].str.startswith("B2") if args.part == "b1" else ~old["group"].str.startswith("B2")
            new = pd.concat([old[keep], new], ignore_index=True)
        write_csv(new, p)
    write_json({"run_id": run_id, "h2_config": cfg["h2"], "meta": run_metadata(cfg, "h2")}, out / f"h2_run{sfx}.json")
    t = run_metadata(cfg, "x")["utc_time"]
    append_experiment_log(cfg, [{**e, "utc_time": t} for e in entries])
    try:
        from .figures import h2_figures
        if not sfx:
            h2_figures(cfg)
    except Exception as exc:
        log.warning("H2 figures failed: %s", exc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
