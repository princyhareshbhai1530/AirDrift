"""Report tables and the Methods draft, built ONLY from files in results/REAL_UCI/.

  results/REAL_UCI/report_tables.md   tables for the report (each labelled with its source file)
  docs/methods_draft.md               rendered from docs/methods_draft.template.md; every number is
                                      looked up from a result file, or shown as [PENDING: <file>]
  results/REAL_UCI/figures/*.png      regenerated
    python -m src.reporting
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import load_config, log, read_json, results_dir, setup_logging

PLACEHOLDER = re.compile(r"\{\{\s*([a-zA-Z0-9_.]+)\s*\}\}")


class Pending(Exception):
    pass


def _json(out: Path, name: str):
    p = out / name
    if not p.exists():
        raise Pending(name)
    return read_json(p)


def _csv(out: Path, name: str):
    p = out / name
    if not p.exists():
        raise Pending(name)
    return pd.read_csv(p)


def _fmt(x, nd=2):
    if isinstance(x, (int, np.integer)):
        return f"{int(x):,}"
    if isinstance(x, (float, np.floating)):
        return f"{x:,.{nd}f}"
    return str(x)


def values(cfg: dict) -> dict:
    """name -> callable returning the value (raises Pending(file) if its source is missing)."""
    out = results_dir(cfg)
    A = lambda: _json(out, "data_audit.json")
    X = lambda: _csv(out, "exclusion_summary.csv")
    T = lambda: _json(out, "selected_params.json")
    FS = lambda: _json(out, "feature_table_summary.json")

    def excl(setting, step, col="dropped", rule=None):
        d = X()
        d = d[(d.setting == setting) & (d.step == step)]
        if rule:
            d = d[d.rule.str.contains(rule, regex=False)]
        return int(d[col].iloc[0])

    def comp(setting, model, col):
        d = _csv(out, f"model_comparison_{setting}.csv")
        return float(d.loc[d.model == model, col].iloc[0])

    def sel(setting, model):
        p = T()["selected"][setting][model]
        return ", ".join(f"{k}={v}" for k, v in p.items()) or "none"

    def h1(col):
        ov = _csv(out, "h1_selections.csv")
        return {"n_origins": ov.origin.nunique(), "n_seeds": ov.seed.nunique(),
                "n_runs": ov.groupby(["origin", "seed"]).ngroups,
                "future_rows_min": int(ov["n_future"].min()), "future_rows_max": int(ov["n_future"].max()),
                "val_rows_min": int(ov["n_validation"].min()), "val_rows_max": int(ov["n_validation"].max()),
                "train_rows": int(ov["n_train"].iloc[0])}[col]

    def b1(win, col="n_train"):
        d = _csv(out, "h2_b1_windows.csv")
        return d.loc[(d.window == win) & (d.setting == "primary") & (d.version == "natural"), col].iloc[0]

    def b2(col):
        d = _csv(out, "h2_b2_recency.csv")
        return {"rows_per_sample": int(d["n_train"].min()), "eval_rows": int(d["n_eval"].iloc[0])}[col]

    v = {
        "audit.n_files": lambda: A()["n_station_files"],
        "audit.total_rows": lambda: A()["total_rows_observed"],
        "audit.match_published": lambda: "matches" if A()["total_rows_match_published"] else "does NOT match",
        "audit.dups": lambda: A()["duplicate_station_hour_keys_total"],
        "audit.missing_hours": lambda: A()["missing_grid_hours_total"],
        "audit.rows_pre_test": lambda: A()["rows_pre_test_total"],
        "audit.pm25_missing_pct": lambda: A()["missing_pct_all_stations_pre_test"]["PM2.5"],
        "audit.co_missing_pct": lambda: A()["missing_pct_all_stations_pre_test"]["CO"],
        "prov.sha256": lambda: _json(out, "data_provenance.json")["archive"]["sha256"],
        "prov.extraneous": lambda: ", ".join(e["name"] for e in _json(out, "data_provenance.json")["extraneous_files"]),
        "excl.grid": lambda: excl("primary", 0, "remaining"),
        "excl.no_target_record": lambda: excl("primary", 1),
        "excl.target_missing": lambda: excl("primary", 2),
        "excl.pers_missing_primary": lambda: excl("primary", 3),
        "excl.lag_missing_primary": lambda: excl("primary", 4),
        "excl.pers_missing_strict": lambda: excl("strict_latency", 3),
        "excl.lag_missing_strict": lambda: excl("strict_latency", 4),
        "excl.eligible_primary": lambda: excl("primary", 4, "remaining"),
        "excl.eligible_strict": lambda: excl("strict_latency", 4, "remaining"),
        "excl.dev_primary": lambda: excl("primary", 5, "remaining", "development"),
        "excl.fv_primary": lambda: excl("primary", 5, "remaining", "final_validation"),
        "excl.purge_fv": lambda: excl("primary", 6),
        "excl.purge_test": lambda: excl("primary", 7),
        "tune.inner_train_rows": lambda: T()["split"]["primary"]["inner_train_rows_after_purge"],
        "tune.inner_purged": lambda: T()["split"]["primary"]["purged_rows"],
        "tune.inner_val_rows": lambda: T()["split"]["primary"]["inner_validation_rows"],
        "tune.eval_rows": lambda: T()["split"]["primary"]["eval_subset_rows"],
        "h1.n_origins": lambda: h1("n_origins"), "h1.n_seeds": lambda: h1("n_seeds"),
        "h1.n_runs": lambda: h1("n_runs"), "h1.val_rows_min": lambda: h1("val_rows_min"),
        "h1.val_rows_max": lambda: h1("val_rows_max"),
        "h1.train_rows": lambda: h1("train_rows"),
        "h1.future_rows_min": lambda: h1("future_rows_min"), "h1.future_rows_max": lambda: h1("future_rows_max"),
        "b1.rows_3m": lambda: b1("3m"), "b1.rows_6m": lambda: b1("6m"), "b1.rows_12m": lambda: b1("12m"),
        "b1.rows_full": lambda: b1("full"), "b1.eval_rows": lambda: b1("full", "n_eval"),
        "b2.rows_per_sample": lambda: b2("rows_per_sample"), "b2.eval_rows": lambda: b2("eval_rows"),
        "pers.dev_mae": lambda: float(_csv(out, "persistence_by_period.csv").set_index("period").loc["development", "MAE"]),
        "pers.val_mae": lambda: float(_csv(out, "persistence_by_period.csv").set_index("period").loc["validation", "MAE"]),
    }
    for s in ("primary", "strict_latency"):
        for m in ("ridge", "tree", "knn"):
            v[f"sel.{s}.{m}"] = (lambda s=s, m=m: sel(s, m))
    return v


def render_methods(cfg: dict) -> tuple[str, list[str]]:
    root = Path(cfg["_root"])
    tpl = (root / "docs" / "methods_draft.template.md").read_text(encoding="utf-8")
    vals = values(cfg)
    pending = []

    def sub(m):
        k = m.group(1)
        if k not in vals:
            raise KeyError(f"unknown placeholder {k}")
        try:
            return _fmt(vals[k]())
        except Pending as p:
            pending.append(str(p))
            return f"[PENDING: results/REAL_UCI/{p}]"
    text = PLACEHOLDER.sub(sub, tpl)
    header = ("<!-- GENERATED by `python -m src.reporting` from docs/methods_draft.template.md. "
              "Edit the template, not this file. Every number below is read from results/REAL_UCI/. -->\n\n")
    return header + text, sorted(set(pending))


def _md(df: pd.DataFrame, nd=3) -> str:
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda x: "" if pd.isna(x) else f"{x:.{nd}f}")
    cols = list(d.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join(lines)


def report_tables(cfg: dict) -> str:
    out = results_dir(cfg)
    parts = ["# AirDrift report tables", "",
             "Generated by `python -m src.reporting`. Each table names its source file. Descriptive only; "
             "interpretation belongs in Results/Discussion.", ""]

    def section(title, fname, fn):
        p = out / fname
        parts.append(f"## {title}\n\nSource: `results/REAL_UCI/{fname}`\n")
        if not p.exists():
            parts.append(f"[PENDING: results/REAL_UCI/{fname}]\n")
            return
        try:
            parts.append(fn(pd.read_csv(p)) + "\n")
        except Exception as exc:
            parts.append(f"(table failed: {exc})\n")

    section("Exclusions (primary setting)", "exclusion_summary.csv",
            lambda d: _md(d[(d.setting == "primary") & (d.step <= 6)][["step", "rule", "dropped", "remaining"]]))
    for s in ("primary", "strict_latency"):
        section(f"E1 matched four-model comparison, {s} (inner validation; mean ± SD over seeds = sampling variability)",
                f"model_comparison_{s}.csv",
                lambda d: _md(d[["candidate", "mae_mean", "mae_sd", "rmse_mean", "rmse_sd", "improvement_mean",
                                 "improvement_sd", "fit_time_mean_s", "predict_time_mean_s", "train_rows_per_seed", "eval_rows"]]))
        section(f"Supplementary full-size Ridge/tree, {s} (NOT part of the matched ranking)",
                f"supplementary_full_size_{s}.csv",
                lambda d: _md(d[["candidate", "train_rows", "eval_rows", "mae", "rmse", "improvement_vs_persistence", "fit_time_s"]]))

    def h1tab(d):
        w = d.pivot_table(index=["origin", "seed"], columns="protocol",
                          values=["selected_candidate", "validation_MAE", "future_MAE", "regret"], aggfunc="first")
        w.columns = [f"{a}_{b}" for a, b in w.columns]
        w = w.reset_index()
        return _md(w[["origin", "seed", "selected_candidate_R", "selected_candidate_C", "validation_MAE_R",
                      "validation_MAE_C", "future_MAE_R", "future_MAE_C", "regret_R", "regret_C"]])
    section("H1 overall selections per origin × seed", "h1_selections.csv", h1tab)
    section("H1 selection counts", "h1_selections.csv",
            lambda d: _md(d.groupby(["protocol", "selected_candidate"]).size().rename("times_selected").reset_index()))
    section("H2-B1 windows (Jan–Jun 2016 evaluation rows; capped = mean ± SD over seeds)", "h2_b1_windows.csv",
            lambda d: _md(d.groupby(["setting", "version", "window", "model"], sort=False).agg(
                n_train=("n_train", "first"), n_eval=("n_eval", "first"), eval_MAE=("eval_MAE", "mean"),
                eval_MAE_sd=("eval_MAE", "std"), improvement_vs_persistence=("improvement_vs_persistence", "mean"),
                n_seeds=("seed", "nunique")).reset_index()))
    section("H2-B2 one-year samples (mean ± SD over seeds)", "h2_b2_recency.csv",
            lambda d: _md(d.groupby(["setting", "sample", "model"], sort=False).agg(
                n_train=("n_train", "first"), eval_MAE=("eval_MAE", "mean"), eval_MAE_sd=("eval_MAE", "std"),
                improvement_vs_persistence=("improvement_vs_persistence", "mean")).reset_index()))
    section("H2-B2 paired differences (first minus second; mean ± SD over seeds)", "h2_b2_paired.csv",
            lambda d: _md(d.groupby(["setting", "comparison", "model"], sort=False).agg(
                diff_mean=("paired_diff_mean", "mean"), diff_sd=("paired_diff_mean", "std"),
                share_rows_first_better=("share_rows_a_better", "mean"), n_seeds=("seed", "nunique")).reset_index()))
    section("Persistence by period (Vagdevi's analysis)", "persistence_by_period.csv", _md)
    section("Learning curves (mean over seeds)", "learning_curves.csv",
            lambda d: _md(d.groupby(["model", "train_rows"]).agg(train_mae=("train_mae", "mean"),
                                                                val_mae=("val_mae", "mean"),
                                                                val_mae_sd=("val_mae", "std")).reset_index()))
    section("Spike vs stable hours (inner validation)", "diag_spike_vs_stable.csv",
            lambda d: _md(d[["model", "regime", "threshold_abs_delta", "mae_mean", "mae_sd", "n_rows_per_seed"]]))
    section("k-NN neighbour distance by query period", "diag_knn_distances.csv",
            lambda d: _md(d.groupby("period", sort=False).agg(mean_dist_k=("mean_dist_k", "mean"),
                                                             sd=("mean_dist_k", "std"),
                                                             mean_dist_1nn=("mean_dist_1nn", "mean")).reset_index()))
    return "\n".join(parts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    from .figures import all_figures
    all_figures(cfg)
    (results_dir(cfg) / "report_tables.md").write_text(report_tables(cfg), encoding="utf-8")
    text, pending = render_methods(cfg)
    (Path(cfg["_root"]) / "docs" / "methods_draft.md").write_text(text, encoding="utf-8")
    log.info("report tables + methods draft written; pending sources: %s", pending or "none")
    return 0


if __name__ == "__main__":
    sys.exit(main())
