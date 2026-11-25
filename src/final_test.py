"""Locked-test runner (Jul 2016 - Feb 2017). BUILT BUT NOT RUN by the implementation workflow.

    python -m src.final_test --make-freeze-draft     # writes configs/experiment_freeze.draft.json
    python -m src.final_test --final-test            # the single frozen evaluation

`--final-test` refuses to run unless configs/experiment_freeze.json exists and is signed by
both "Princy" and "Vagdevi" (src/locked_test_guard.py), and unless the current config file's
SHA-256 equals the frozen one. It runs exactly once: if results/REAL_UCI/final_test_manifest.json
exists it refuses, unless `--override-rerun "<reason>"` is given, which is logged to
results/REAL_UCI/final_test_rerun_log.json.

The frozen procedure: train each frozen model with its frozen hyperparameters on the frozen
training window (ending at the locked-test start, minus the purge), predict every eligible
locked-test row, and write predictions, metrics (overall + descriptive subgroups), a figure
and the manifest.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import splits as S
from .features import build_test_table, eligible, feature_columns, load_model_table
from .locked_test_guard import LockedTestAccessError, assert_test_access_allowed
from .models import MODEL_ORDER, build_estimator, candidate_id, mae, params_key, rmse
from .utils import (git_commit_hash, git_is_dirty, load_config, log, path, pm25_category, read_json, results_dir,
                    run_metadata, setup_logging, sha256_file, write_csv, write_json)

H = pd.Timedelta(hours=1)


# ------------------------------------------------------------------ freeze
def freeze_document(cfg: dict, selected: dict | None, signed: list | None = None) -> dict:
    """Everything the locked test depends on. Values marked TODO must be decided jointly."""
    setting = "primary"
    final_models = (selected or {}).get(setting) or {m: "TODO" for m in MODEL_ORDER}
    return {
        "_instructions": ("Review every field with both team members. Replace TODO values, then save as "
                          "configs/experiment_freeze.json and add BOTH names to signed_off_by. Any later edit "
                          "changes the freeze hash recorded in the final-test manifest."),
        "freeze_version": 1,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit_hash(cfg["_root"]),
        "git_dirty_at_creation": git_is_dirty(cfg["_root"]),
        "config_file": Path(cfg["_config_path"]).name,
        "config_sha256": sha256_file(Path(cfg["_config_path"])),
        "setting": setting,
        "features": {"settings": cfg["settings"], **cfg["features"],
                     "model_inputs": feature_columns(cfg, setting)},
        "split_rules": {"partitions": cfg["partitions"], "split_on": "target timestamp (t+1)",
                        "purge_hours": cfg["purge_hours"],
                        "purge_rule": "drop training rows with target in [test_start - purge_hours, test_start)"},
        "model_grids": cfg["models"],
        "final_models": final_models,
        "final_models_note": "TODO(Princy+Vagdevi): confirm which models/hyperparameters are frozen "
                             "(default = Step 5 selections from results/REAL_UCI/selected_params.json)",
        "training_window_rule": {"window_months": "TODO: 3 | 6 | 12 | full (decide from H2-B1 on final validation)",
                                 "window_end": cfg["partitions"]["locked_test"][0],
                                 "includes_final_validation": True},
        "train_sample_rows": None,
        "train_sample_note": "null = all eligible rows in the window; an integer = seeded sample of that size",
        "seeds": cfg["tuning"]["seeds"],
        "metrics": ["MAE", "RMSE"], "primary_metric": "MAE",
        "baseline": "persistence (paired differences on identical rows)",
        "subgroups": {"stations": cfg["data"]["expected_stations"], "seasons": cfg["seasons"],
                      "pm25_categories": cfg["pm25_categories"]},
        "bootstrap": cfg["bootstrap"],
        "sample_rows": {"tuning_train_rows": cfg["tuning"]["train_rows"], "tuning_eval_rows": cfg["tuning"]["eval_rows"],
                        "h1_train_rows": cfg["h1"]["train_rows"], "h1_validation_rows": cfg["h1"]["validation_rows"],
                        "h2_eval_rows": cfg["h2"]["eval_rows"], "h2_b1_capped_rows": cfg["h2"]["b1"]["capped_rows"],
                        "h2_b2_rows_per_cell": cfg["h2"]["b2"]["rows_per_cell"]},
        "signed_off_by": signed or [],
    }


def propose_window(cfg: dict, setting: str = "primary") -> tuple[str, pd.DataFrame]:
    """Proposal for the training-window rule from H2-B1 on final validation (never the locked test).
    NOT predeclared: the rule was written after the H2-B1 window results had been seen. It is: rank windows by natural final-validation MAE within each learned model,
    pick the lowest mean rank; ties -> the longer window (more data, more seasons)."""
    w = pd.read_csv(results_dir(cfg) / "h2_b1_windows.csv")
    w = w[(w.setting == setting) & (w.version == "natural") & (w.model != "persistence")]
    order = [f"{m}m" if m != "full" else "full" for m in cfg["h2"]["b1"]["window_months"]]
    t = w.pivot_table(index="window", columns="model", values="eval_MAE").reindex(order)
    ranks = t.rank(axis=0, method="min")
    t = t.join(ranks.add_suffix("_rank"))
    t["mean_rank"] = ranks.mean(axis=1)
    t["length_order"] = range(len(order))
    best = t.sort_values(["mean_rank", "length_order"], ascending=[True, False]).index[0]
    pers = pd.read_csv(results_dir(cfg) / "h2_b1_windows.csv")
    pers = pers[(pers.setting == setting) & (pers.version == "natural") & (pers.model == "persistence")]
    t["persistence_MAE_same_rows"] = float(pers["eval_MAE"].iloc[0])
    return best, t.drop(columns="length_order").reset_index()


def proposal_markdown(window: str, table: pd.DataFrame, selected: dict) -> str:
    cols = [c for c in table.columns if c != "window"]
    lines = ["# Freeze proposal (generated; UNSIGNED)", "",
             "Generated by `python -m src.final_test --make-freeze-draft` from "
             "`results/REAL_UCI/h2_b1_windows.csv` (H2-B1 natural, Jan-Jun 2016 final-validation rows). "
             "The locked test was not used.", "",
             "**Disclosure:** this rule was written after the H2-B1 window results had been seen; it is not predeclared.", "",
             "**Rule:** within each learned model rank the windows by final-validation MAE; choose the lowest "
             "mean rank; ties go to the longer window. Hyperparameters stay at the Step 5 selections "
             "(`selected_params.json`).", "",
             f"**Proposed window:** `{window}` (ending at the locked-test start, final validation included).", "",
             "**Proposed final models:** " + ", ".join(f"{m} {p or ''}".strip() for m, p in selected.items()), "",
             "| window | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for r in table.itertuples(index=False):
        vals = [f"{v:.3f}" if isinstance(v, float) else str(v) for v in r[1:]]
        lines.append(f"| {r[0]} | " + " | ".join(vals) + " |")
    lines += ["", "This is a proposal for joint review. Change `training_window_rule.window_months` or "
              "`final_models` in the draft if you decide differently, then save as "
              "`configs/experiment_freeze.json` and sign."]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ run-once logic
def check_rerun(manifest: Path, rerun_log: Path, override_reason: str | None) -> None:
    if not manifest.exists():
        return
    if not override_reason:
        raise RuntimeError(f"final test already ran ({manifest}). Refusing to run again. Pass "
                           "--override-rerun \"<reason>\" only for a documented, non-tuning reason; it is logged.")
    entries = read_json(rerun_log) if rerun_log.exists() else []
    entries.append({"utc_time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                    "reason": override_reason, "previous_manifest": read_json(manifest)})
    write_json(entries, rerun_log)


def window_start(freeze: dict, cfg: dict) -> pd.Timestamp:
    w = freeze["training_window_rule"]["window_months"]
    end = pd.Timestamp(freeze["training_window_rule"]["window_end"])
    dev0 = pd.Timestamp(cfg["partitions"]["development"][0])
    if w == "full":
        return dev0
    if isinstance(w, str) and not w.isdigit():
        raise ValueError(f"training_window_rule.window_months not decided: {w!r}")
    return max(dev0, end - pd.DateOffset(months=int(w)))


def validate_freeze(freeze: dict, cfg: dict) -> None:
    problems = []
    if freeze.get("config_sha256") != sha256_file(Path(cfg["_config_path"])):
        problems.append("configs/default.yaml changed since the freeze (SHA-256 mismatch)")
    for m, p in (freeze.get("final_models") or {}).items():
        if p == "TODO":
            problems.append(f"final_models.{m} still TODO")
    if not freeze.get("final_models"):
        problems.append("final_models empty")
    try:
        window_start(freeze, cfg)
    except ValueError as exc:
        problems.append(str(exc))
    if problems:
        raise RuntimeError("freeze file is not runnable: " + "; ".join(problems))


def run_final_test(cfg: dict, final_test: bool, override_reason: str | None = None) -> dict:
    fp = path(cfg, "freeze_file")
    assert_test_access_allowed(fp, final_test)             # raises unless signed + --final-test
    freeze = read_json(fp)
    validate_freeze(freeze, cfg)
    out = results_dir(cfg)
    manifest_p, rerun_p = out / "final_test_manifest.json", out / "final_test_rerun_log.json"
    check_rerun(manifest_p, rerun_p, override_reason)
    setting = freeze["setting"]
    t_start = dt.datetime.now(dt.timezone.utc)

    ex = load_model_table(cfg)
    e = eligible(ex, setting)
    end = pd.Timestamp(freeze["training_window_rule"]["window_end"])
    start = window_start(freeze, cfg)
    inwin = S.in_interval(e, start, end)
    purge = inwin & S.purge_before_mask(e, end, freeze["split_rules"]["purge_hours"])
    train = e[inwin & ~purge]
    seed = int(freeze["seeds"][0])
    if freeze.get("train_sample_rows"):
        train = train.loc[S.sample_idx(train.index.to_numpy(), int(freeze["train_sample_rows"]), seed)]

    test_ex = build_test_table(cfg, final_test=final_test)  # guarded again
    test = eligible(test_ex, setting)
    test = test[test["partition"] == "locked_test"]
    y = test["y"].to_numpy(float)
    preds = test[["station", "origin_time", "target_time", "y", "season"]].rename(columns={"y": "y_true"}).copy()
    rows, timings = [], {}
    for m, params in freeze["final_models"].items():
        est = build_estimator(cfg, setting, m, params, seed).fit(train, train["y"].to_numpy(float))
        p = est.predict(test)
        preds[f"pred_{m}"] = p
        rows.append(dict(model=m, candidate=candidate_id(m, params), params=params_key(params), subgroup="all",
                         group="all", rows=len(test), mae=mae(y, p), rmse=rmse(y, p)))
    pers = preds["pred_persistence"] if "pred_persistence" in preds else None
    preds["pm25_category"] = pm25_category(preds["y_true"], cfg).astype(str)
    for col in ("station", "season", "pm25_category"):
        for g, d in preds.groupby(col):
            for m in freeze["final_models"]:
                rows.append(dict(model=m, candidate=candidate_id(m, freeze["final_models"][m]),
                                 params=params_key(freeze["final_models"][m]), subgroup=col, group=g, rows=len(d),
                                 mae=mae(d["y_true"], d[f"pred_{m}"]), rmse=rmse(d["y_true"], d[f"pred_{m}"])))
    met = pd.DataFrame(rows)
    if pers is not None:
        pm = met[met.model == "persistence"].set_index(["subgroup", "group"])["mae"]
        met["persistence_mae_same_rows"] = [pm.get((s, g), np.nan) for s, g in zip(met.subgroup, met.group)]
        met["improvement_vs_persistence"] = met["persistence_mae_same_rows"] - met["mae"]
    write_csv(preds, out / "predictions_final_test.csv.gz")
    write_csv(met, out / "final_test_metrics.csv")
    miss = {c: float(test_ex.loc[test_ex["partition"] == "locked_test", c].isna().mean())
            for c in ["y", "PM2.5__t0", "PM10__t0", "CO__t0", "TEMP__t0", "wd__t0"]}
    manifest = {
        "utc_start": t_start.isoformat(timespec="seconds"),
        "utc_end": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit_hash(cfg["_root"]), "git_dirty": git_is_dirty(cfg["_root"]),
        "freeze_git_commit": freeze.get("git_commit"),
        "freeze_sha256": sha256_file(fp), "config_sha256": sha256_file(Path(cfg["_config_path"])),
        "signed_off_by": freeze["signed_off_by"], "setting": setting,
        "training_window": [start, end], "train_rows": len(train), "purged_rows": int(purge.sum()),
        "test_rows_eligible": len(test), "test_grid_rows": int((test_ex["partition"] == "locked_test").sum()),
        "test_missing_rate": miss, "override_rerun_reason": override_reason,
        "outputs": ["predictions_final_test.csv.gz", "final_test_metrics.csv", "figures/final_test_mae.png"],
        "meta": run_metadata(cfg, "final_test"),
    }
    write_json(manifest, manifest_p)
    _figure(cfg, met)
    return manifest


def _figure(cfg, met):
    from .figures import MODEL_COLOR, MODEL_LABEL, _save, plt
    a = met[met.subgroup == "all"]
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    for i, r in enumerate(a.itertuples()):
        ax.barh(i, r.mae, color=MODEL_COLOR.get(r.model, "#7a7974"), height=0.55)
        ax.text(r.mae, i, f"  {r.mae:.2f}", va="center", fontsize=9)
    ax.set_yticks(range(len(a)), [MODEL_LABEL.get(m, m) for m in a.model])
    ax.invert_yaxis()
    ax.set_xlabel("Locked-test MAE (Jul 2016-Feb 2017)")
    ax.set_title("Final locked test (single frozen run)", loc="left")
    _save(fig, cfg, "final_test_mae.png")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--final-test", action="store_true", help="required to open the locked test")
    ap.add_argument("--override-rerun", default=None, metavar="REASON")
    ap.add_argument("--make-freeze-draft", action="store_true")
    ap.add_argument("--write-template", action="store_true")
    args = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    if args.make_freeze_draft or args.write_template:
        sp = results_dir(cfg) / "selected_params.json"
        selected = read_json(sp)["selected"] if (sp.exists() and args.make_freeze_draft) else None
        doc = freeze_document(cfg, selected)
        if args.make_freeze_draft and (results_dir(cfg) / "h2_b1_windows.csv").exists():
            window, table = propose_window(cfg)
            doc["training_window_rule"]["window_months"] = window.rstrip("m") if window != "full" else "full"
            doc["training_window_rule"]["proposal"] = (
                "PROPOSED from H2-B1 final-validation ranks (results/REAL_UCI/freeze_proposal.md); confirm jointly")
            doc["final_models_note"] = ("PROPOSED: all four models with the Step 5 hyperparameters, persistence as "
                                        "the paired baseline; confirm jointly before signing")
            (results_dir(cfg) / "freeze_proposal.md").write_text(
                proposal_markdown(window, table, doc["final_models"]), encoding="utf-8")
        name = "experiment_freeze.draft.json" if args.make_freeze_draft else "experiment_freeze.template.json"
        target = Path(cfg["_root"]) / "configs" / name
        write_json(doc, target)
        log.info("wrote %s (unsigned)", target)
        return 0
    try:
        m = run_final_test(cfg, args.final_test, args.override_rerun)
    except (LockedTestAccessError, RuntimeError) as exc:
        log.error("%s", exc)
        return 3
    log.info("final test complete: %s", m["outputs"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
