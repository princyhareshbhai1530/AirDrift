"""Export pipeline outputs to dashboard/public/data/*.json (see dashboard/DATA_MAP.md).

Reshapes existing outputs only; computes no experimental results. The one descriptive computation
is daily mean PM2.5 for the tape. Locked-test files are read only if final_test_manifest.json
exists; this script never passes --final-test and never opens test-period raw rows.
    python -m src.export_dashboard [--skip-pytest]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

from .features import load_raw
from .utils import git_commit_hash, load_config, log, read_json, setup_logging, sha256_file

RES = "results/REAL_UCI"
MODELS = ["persistence", "ridge", "tree", "knn"]
MODEL_INFO = {
    "persistence": ("Persistence", "The forecast is the current reading."),
    "ridge": ("Ridge", "A linear model with a penalty that shrinks its weights."),
    "tree": ("Decision tree", "A sequence of yes/no splits ending in an average."),
    "knn": ("k-NN", "An average over the most similar past hours."),
}
INTERVAL_LABEL = "95% block-bootstrap interval"  # percentiles 2.5 and 97.5 in src/bootstrap.py, 7-day blocks
NORTH_TO_SOUTH = ["Huairou", "Dingling", "Changping", "Shunyi", "Wanliu", "Aotizhongxin", "Nongzhanguan",
                  "Dongsi", "Guanyuan", "Gucheng", "Tiantan", "Wanshouxigong"]
COORDS = {"Aotizhongxin": (39.98, 116.40), "Changping": (40.22, 116.23), "Dingling": (40.29, 116.22),
          "Dongsi": (39.93, 116.42), "Guanyuan": (39.93, 116.34), "Gucheng": (39.91, 116.18),
          "Huairou": (40.33, 116.63), "Nongzhanguan": (39.94, 116.46), "Shunyi": (40.13, 116.66),
          "Tiantan": (39.89, 116.41), "Wanliu": (39.99, 116.29), "Wanshouxigong": (39.88, 116.35)}
TEST_TEXT = {
    "test_target_is_exactly_one_hour_ahead_synthetic": "The target is the reading at exactly t+1, joined by timestamp, not by row shift.",
    "test_real_target_offset_exactly_one_hour": "On the real data, every target sits exactly one hour after its forecast origin.",
    "test_missing_hour_has_no_target_not_next_value": "If 15:00 is missing, the 14:00 example has no target and does not borrow 16:00's value.",
    "test_missing_target_value_excluded_not_imputed": "A missing target is excluded, never filled in.",
    "test_real_lag_timestamps_match_names": "Each lag comes from exactly the hour its name says.",
    "test_real_station_unchanged_across_offsets": "Targets and lags come from the same station as the example.",
    "test_real_station_hour_uniqueness": "Each station and hour appears only once.",
    "test_real_table_has_no_locked_test_targets": "The modelling table contains no locked-test targets.",
    "test_chronological_split_purge": "Training and validation do not overlap after the 25-hour purge.",
    "test_protocol_c_all_training_precedes_validation": "Chronological validation trains only on earlier dates.",
    "test_protocol_r_purges_both_sides_and_uses_complete_weeks": "Random-week validation holds out whole weeks and purges both sides.",
    "test_purge_same_calendar_times_all_stations": "The purge removes the same calendar hours at every station.",
    "test_pipeline_statistics_come_from_training_rows_only": "Filling and scaling values come from training rows only.",
    "test_strict_latency_uses_no_current_hour_measurements": "The strict-latency setting uses nothing measured at hour t.",
    "test_guard_raises_without_freeze": "The locked test cannot be read without a freeze file.",
    "test_guard_raises_with_partial_signature": "One signature is not enough to open the locked test.",
    "test_guard_raises_without_final_test_flag_even_if_signed": "Even a signed freeze needs the explicit final-test command.",
    "test_second_run_refused_and_override_logged": "A second locked-test run is refused unless an override is logged.",
    "test_runner_rejects_config_change_after_freeze": "The locked test refuses to run if the configuration changed after the freeze.",
    "test_real_freeze_is_not_signed_yet": "Before signing, the real freeze file is confirmed unsigned.",
}


class Exporter:
    def __init__(self, cfg: dict, out: Path, manifest: Path | None = None, skip_pytest: bool = False):
        self.cfg, self.out, self.root = cfg, out, Path(cfg["_root"])
        self.res = self.root / RES
        self.manifest = manifest if manifest is not None else self.res / "final_test_manifest.json"
        self.opened = self.manifest.exists()
        self.skip_pytest = skip_pytest
        self.missing: list[str] = []

    # -------------------------------------------------------------- helpers
    def csv(self, name: str) -> pd.DataFrame | None:
        p = self.res / name
        if not p.exists():
            self.missing.append(f"{RES}/{name}")
            return None
        return pd.read_csv(p, low_memory=False)

    @staticmethod
    def num(value, source: str, locator: str, unit: str = "") -> dict:
        if value is None or (isinstance(value, float) and not math.isfinite(value)):
            return {"value": None, "status": "pending", "reason": "not produced by the pipeline"}
        v = value.item() if hasattr(value, "item") else value
        return {"value": v, "unit": unit, "source": source, "locator": locator}

    def write(self, name: str, data: dict, sources: list[str]) -> None:
        srcs = [{"path": s, "sha256": sha256_file(self.root / s)[:12]} for s in sources if (self.root / s).is_file()]
        commit = git_commit_hash(self.root)
        doc = {"meta": {"generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                        "git_commit": commit[:7] if commit else None, "sources": srcs}, **data}
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / name).write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
                                     encoding="utf-8")

    def station_rows(self, daily: pd.DataFrame, dates: pd.DatetimeIndex, source: str, locator: str) -> list[dict]:
        rows = []
        for st in NORTH_TO_SOUTH:
            d = daily.loc[st].reindex(dates) if st in daily.index.get_level_values(0) else pd.DataFrame(index=dates)
            mean = d.get("mean", pd.Series(index=dates, dtype=float))
            n = d.get("count", pd.Series(0, index=dates)).fillna(0)
            rows.append({"station": st, "source": source, "locator": f"station={st}, {locator}",
                         "mean": [None if pd.isna(v) else float(v) for v in mean],
                         "hours": [int(v) for v in n]})
        return rows

    # -------------------------------------------------------------- files
    def tape(self) -> None:
        raw = load_raw(self.cfg)  # guarded loader: drops every test-period row
        self.raw = raw
        g = raw.assign(day=raw["time"].dt.floor("D")).groupby(["station", "day"])["PM2.5"].agg(["mean", "count"])
        t0 = pd.Timestamp(self.cfg["partitions"]["locked_test"][0])
        t1 = pd.Timestamp(self.cfg["partitions"]["locked_test"][1])
        dates = pd.date_range(raw["time"].min().floor("D"), t0 - pd.Timedelta(days=1), freq="D")
        test_dates = pd.date_range(t0, t1 - pd.Timedelta(days=1), freq="D")
        src = "data/raw/extracted"
        self.write("tape_daily.json", {
            "unit": "µg/m³", "dates": [d.strftime("%Y-%m-%d") for d in dates],
            "test_dates": [d.strftime("%Y-%m-%d") for d in test_dates],
            "stations": self.station_rows(g, dates, src, "daily mean of observed PM2.5")}, [f"{RES}/data_provenance.json"])

    def partitions(self) -> None:
        self.write("partitions.json", {
            "partitions": [{"name": k, "start": v[0], "end_exclusive": v[1]} for k, v in self.cfg["partitions"].items()],
            "purge_hours": self.num(self.cfg["purge_hours"], "configs/default.yaml", "purge_hours", "hours"),
            "seasons": self.cfg["seasons"]}, ["configs/default.yaml"])

    def pytest_results(self) -> list[dict]:
        xml = self.root / "build" / "pytest_dashboard.xml"
        if not self.skip_pytest:
            xml.parent.mkdir(exist_ok=True)
            subprocess.run([sys.executable, "-m", "pytest", "-q", "--ignore=tests/test_export_dashboard.py",
                            f"--junitxml={xml}"], cwd=self.root, capture_output=True, check=False)
        if not xml.exists():
            self.missing.append("build/pytest_dashboard.xml")
            return []
        out = []
        for c in ET.parse(xml).getroot().iter("testcase"):
            name = c.get("name", "")
            base = name.split("[")[0]
            bad = c.find("failure") is not None or c.find("error") is not None
            skip = c.find("skipped")
            if base in TEST_TEXT or bad:
                out.append({"name": name, "description": TEST_TEXT.get(base, base.replace("_", " ")),
                            "outcome": "fail" if bad else "skipped" if skip is not None else "pass",
                            "reason": skip.get("message", "") if skip is not None else ""})
        return out

    def audit(self) -> None:
        a = read_json(self.res / "data_audit.json")
        x = self.csv("exclusion_summary.csv")
        x = x[x.setting == "primary"]
        S = f"{RES}/exclusion_summary.csv"
        one = lambda step, col: x[x.step == step][col].iloc[0]
        excl = [{"rule": x[x.step == s]["rule"].iloc[0],
                 "dropped": self.num(one(s, "dropped"), S, f"setting=primary, step={s}, dropped", "rows")} for s in (1, 2, 3, 4)]
        parts = [{"name": r.rule, "rows": self.num(r.remaining, S, f"setting=primary, step=5, rule={r.rule}", "rows")}
                 for r in x[(x.step == 5) & (x.remaining > 0)].itertuples()]
        purge = [{"rule": r.rule, "dropped": self.num(r.dropped, S, f"setting=primary, step={r.step}, dropped", "rows")}
                 for r in x[x.step.isin([6, 7])].itertuples()]
        A = f"{RES}/data_audit.json"
        steps = [
            {"title": "Download", "note": "Official UCI archive, hashed on arrival.", "rows_in": None,
             "rows_out": self.num(a["total_rows_observed"], A, "total_rows_observed", "rows"), "details": []},
            {"title": "Audit", "note": "Structure, duplicates and gaps checked; locked-test readings set aside.",
             "rows_in": self.num(a["total_rows_observed"], A, "total_rows_observed", "rows"),
             "rows_out": self.num(a["rows_pre_test_total"], A, "rows_pre_test_total", "rows"),
             "details": [{"rule": "Rows in the locked-test period, set aside", "dropped": self.num(a["rows_locked_test_period_total"], A, "rows_locked_test_period_total", "rows")},
                         {"rule": "Duplicate station-hours", "dropped": self.num(a["duplicate_station_hour_keys_total"], A, "duplicate_station_hour_keys_total", "rows")}]},
            {"title": "Targets and lags", "note": "Every reading matched by exact timestamp and station.",
             "rows_in": self.num(one(0, "remaining"), S, "setting=primary, step=0, remaining", "rows"),
             "rows_out": self.num(one(4, "remaining"), S, "setting=primary, step=4, remaining", "rows"), "details": excl},
            {"title": "Leakage tests", "note": "Run by pytest when this page's data was exported.", "rows_in": None, "rows_out": None, "details": []},
            {"title": "Partitions", "note": "Split by target time, with hours near each boundary purged.",
             "rows_in": self.num(one(4, "remaining"), S, "setting=primary, step=4, remaining", "rows"),
             "rows_out": None, "partitions": parts, "details": purge}]
        self.write("audit.json", {"steps": steps, "tests": self.pytest_results(), "tests_source": "build/pytest_dashboard.xml"}, [A, S])

    def models(self) -> None:
        sel = read_json(self.res / "selected_params.json")["selected"]["primary"]
        self.write("models.json", {"models": [
            {"id": m, "name": MODEL_INFO[m][0], "description": MODEL_INFO[m][1],
             "grid": self.cfg["models"][m] or {}, "grid_source": "configs/default.yaml",
             "selected": sel[m], "selected_source": f"{RES}/selected_params.json"} for m in MODELS]},
            ["configs/default.yaml", f"{RES}/selected_params.json"])

    def h1(self) -> None:
        s, sp, b = self.csv("h1_selections.csv"), self.csv("h1_splits.csv"), self.csv("bootstrap_paired.csv")
        S = f"{RES}/h1_selections.csv"
        runs = []
        b1 = b[b.analysis.str.startswith("H1 R pick - C pick (one") & (b.block_days == 7)]
        for (o, seed), g in s.groupby(["origin", "seed"]):
            rec = {"origin": o, "seed": int(seed), "schemes": {}}
            for r in g.itertuples():
                loc = f"origin={o}, seed={seed}, protocol={r.protocol}"
                w = sp[(sp.origin == o) & (sp.seed == seed) & (sp.protocol == r.protocol)]
                rec["schemes"][r.protocol] = {
                    "model": r.selected_model, "params": json.loads(r.selected_params), "source": S,
                    "validation_MAE": self.num(r.validation_MAE, S, f"{loc}, validation_MAE", "µg/m³"),
                    "validation_RMSE": self.num(r.validation_RMSE, S, f"{loc}, validation_RMSE", "µg/m³"),
                    "future_MAE": self.num(r.future_MAE, S, f"{loc}, future_MAE", "µg/m³"),
                    "future_RMSE": self.num(r.future_RMSE, S, f"{loc}, future_RMSE", "µg/m³"),
                    "gap_MAE": self.num(r.optimism_gap, S, f"{loc}, optimism_gap", "µg/m³"),
                    "gap_RMSE": {"value": None, "status": "pending", "reason": "optimism gap is recorded for MAE only"},
                    "weeks": [[str(a)[:10], str(c)[:10]] for a, c in zip(w.val_week_start, w.val_week_end)]}
            fr = sp[(sp.origin == o) & (sp.seed == seed)].iloc[0]
            rec.update(pool=[str(fr.pool_start)[:10], str(fr.pool_end)[:10]], future=[str(fr.future_start)[:10], str(fr.future_end)[:10]],
                       agree=bool(g.protocols_agree.iloc[0]))
            d = b1[(b1.group.astype(str) == str(o)) & (b1.seed.astype(float) == float(seed))]
            if len(d):
                r, B = d.iloc[0], f"{RES}/bootstrap_paired.csv"
                loc = f"{r.analysis}, group={o}, seed={seed}, block_days=7"
                rec["difference"] = {k: self.num(r[c], B, f"{loc}, {c}", "µg/m³") for k, c in (("estimate", "estimate"), ("low", "ci_low"), ("high", "ci_high"))}
            runs.append(rec)
        self.write("h1.json", {"interval_label": INTERVAL_LABEL, "runs": runs, "per_station": {"status": "pending", "reason": "per-station H1 scores are not produced by the pipeline"}},
                   [S, f"{RES}/h1_splits.csv", f"{RES}/bootstrap_paired.csv"])

    def h2(self) -> None:
        w, r, p, b, sg = (self.csv(n) for n in ("h2_b1_windows.csv", "h2_b2_recency.csv", "h2_b2_paired.csv", "bootstrap_paired.csv", "subgroup_errors.csv"))
        W, RR, P, B, G = (f"{RES}/{n}" for n in ("h2_b1_windows.csv", "h2_b2_recency.csv", "h2_b2_paired.csv", "bootstrap_paired.csv", "subgroup_errors.csv"))
        b1 = []
        for x in w.itertuples():
            loc = f"window={x.window}, version={x.version}, model={x.model}" + ("" if pd.isna(x.seed) else f", seed={int(x.seed)}")
            b1.append({"window": x.window, "version": x.version, "model": x.model, "seed": None if pd.isna(x.seed) else int(x.seed),
                       "n_train": self.num(x.n_train, W, f"{loc}, n_train", "rows"),
                       "MAE": self.num(x.eval_MAE, W, f"{loc}, eval_MAE", "µg/m³"), "RMSE": self.num(x.eval_RMSE, W, f"{loc}, eval_RMSE", "µg/m³")})
        b2 = [{"sample": x.sample, "model": x.model, "seed": int(x.seed),
               "n_train": self.num(x.n_train, RR, f"sample={x.sample}, model={x.model}, seed={x.seed}, n_train", "rows"),
               "MAE": self.num(x.eval_MAE, RR, f"sample={x.sample}, model={x.model}, seed={x.seed}, eval_MAE", "µg/m³"),
               "RMSE": self.num(x.eval_RMSE, RR, f"sample={x.sample}, model={x.model}, seed={x.seed}, eval_RMSE", "µg/m³")} for x in r.itertuples()]
        paired = [{"comparison": x.comparison, "model": x.model, "seed": int(x.seed),
                   "diff": self.num(x.paired_diff_mean, P, f"comparison={x.comparison}, model={x.model}, seed={x.seed}, paired_diff_mean", "µg/m³")}
                  for x in p.itertuples() if x.model != "persistence"]
        bb = b[b.analysis.str.startswith("H2-B1") & (b.block_days == 7)]
        iv = [{"window": x.group, "comparison": x.comparison, **{k: self.num(getattr(x, c), B, f"{x.analysis}, {x.group}, {x.comparison}, block_days=7, {c}", "µg/m³")
              for k, c in (("estimate", "estimate"), ("low", "ci_low"), ("high", "ci_high"))}} for x in bb.itertuples()]
        sg = sg[sg.analysis.str.startswith("final validation") & (sg.subgroup == "season")]
        seasons = [{"window": x.source_group, "season": x.group, "model": x.model,
                    "MAE": self.num(x.MAE, G, f"window={x.source_group}, season={x.group}, model={x.model}, MAE", "µg/m³"),
                    "n": self.num(x.n, G, f"window={x.source_group}, season={x.group}, model={x.model}, n", "rows")} for x in sg.itertuples()]
        c = self.cfg["h2"]
        self.write("h2.json", {"windows": ["3m", "6m", "12m", "full"], "window_end": c["window_end"], "b1": b1, "b1_intervals": iv,
                               "b2": b2, "b2_samples": c["b2"]["samples"], "b2_paired": paired,
                               "b2_controls": c["b2"]["cells"], "b2_rows_per_cell": self.num(c["b2"]["rows_per_cell"], "configs/default.yaml", "h2.b2.rows_per_cell", "rows"),
                               "capped_rows": self.num(c["b1"]["capped_rows"], "configs/default.yaml", "h2.b1.capped_rows", "rows"),
                               "seasons": seasons}, [W, RR, P, B, G, "configs/default.yaml"])

    def learning(self) -> None:
        d = self.csv("learning_curves.csv")
        L = f"{RES}/learning_curves.csv"
        pts = [{"model": x.model, "seed": int(x.seed), "rows": self.num(x.train_rows, L, f"model={x.model}, seed={x.seed}, train_rows", "rows"),
                "validation": self.num(x.val_mae, L, f"model={x.model}, seed={x.seed}, train_rows={x.train_rows}, val_mae", "µg/m³")} for x in d.itertuples()]
        self.write("learning_curves.json", {"points": pts}, [L])

    def station_weeks(self) -> None:
        pr = self.csv("predictions_h2_b1.csv.gz")
        pr = pr[(pr.version == "natural") & (pr.window == "12m") & (pr.setting == "primary")].copy()
        pr["target_time"] = pd.to_datetime(pr["target_time"])
        pr = pr.set_index(["station", "target_time"])
        a, e = (pd.Timestamp(v) for v in self.cfg["partitions"]["final_validation"])
        first = a + pd.Timedelta(days=(7 - a.weekday()) % 7)
        weeks = [w for w in pd.date_range(first, e, freq="7D") if w + pd.Timedelta(days=7) <= e]
        out = []
        P = f"{RES}/predictions_h2_b1.csv.gz"
        for st in NORTH_TO_SOUTH:
            obs = self.raw[self.raw.station == st].set_index("time")["PM2.5"]
            cand = {}
            for w in weeks:
                h = obs.reindex(pd.date_range(w, periods=168, freq="h"))
                if h.notna().sum() >= 150:
                    cand[w] = (h.mean(), h.diff().abs().max(), h)
            picks = [("Highest-pollution validation week", max(cand, key=lambda k: cand[k][0])),
                     ("Cleanest validation week", min(cand, key=lambda k: cand[k][0])),
                     ("Validation week with the sharpest hourly change", max(cand, key=lambda k: cand[k][1]))]
            for label, w in picks:
                h = cand[w][2]
                ph = pr.loc[st].reindex(h.index)
                out.append({"station": st, "label": label, "start": w.strftime("%Y-%m-%d"),
                            "observed": [None if pd.isna(v) else float(v) for v in h],
                            "observed_source": "data/raw/extracted", "observed_locator": f"station={st}, hourly PM2.5",
                            "predictions_source": P, "predictions_locator": f"station={st}, window=12m, version=natural",
                            "pred": {m: [None if pd.isna(v) else float(v) for v in ph[f"pred_{m}"]] for m in MODELS}})
        self.write("station_weeks.json", {
            "unit": "µg/m³", "weeks": out, "coords": COORDS, "coords_note": "Approximate positions",
            "selection_rule": "Complete Monday-to-Sunday validation weeks with at least 150 observed hours. Per station: highest mean observed PM2.5, lowest mean, and largest change between consecutive hours.",
            "coverage_note": "Model predictions exist only for the fixed sample of evaluation hours, so they are drawn as separate marks and never joined into lines."},
            [P, f"{RES}/data_provenance.json"])

    def manifest_json(self) -> None:
        if not self.opened:
            self.write("manifest.json", {"sealed": True}, [])
            return
        m = read_json(self.manifest)
        t, w, b = self.csv("final_test_metrics.csv"), self.csv("h2_b1_windows.csv"), self.csv("bootstrap_paired.csv")
        T, W, B, P = (f"{RES}/{n}" for n in ("final_test_metrics.csv", "h2_b1_windows.csv", "bootstrap_paired.csv", "predictions_final_test.csv.gz"))
        a = t[t.subgroup == "all"].set_index("model")
        n12 = w[(w.version == "natural") & (w.window == "12m")].set_index("model")
        lt = b[b.analysis.str.startswith("Locked test") & (b.block_days == 7)].set_index("comparison")
        rows = []
        for k in MODELS:
            rec = {"model": k}
            for met, tc, wc in (("MAE", "mae", "eval_MAE"), ("RMSE", "rmse", "eval_RMSE")):
                rec[f"test_{met}"] = self.num(a.loc[k, tc], T, f"model={k}, subgroup=all, {tc}", "µg/m³")
                rec[f"validation_{met}"] = self.num(n12.loc[k, wc], W, f"model={k}, window=12m, version=natural, {wc}", "µg/m³")
            c = f"{k} - persistence"
            if c in lt.index:
                rec["difference"] = {x: self.num(lt.loc[c, y], B, f"Locked test, {c}, block_days=7, {y}", "µg/m³")
                                     for x, y in (("estimate", "estimate"), ("low", "ci_low"), ("high", "ci_high"))}
            rows.append(rec)
        pr = self.csv("predictions_final_test.csv.gz")
        pr["day"] = pd.to_datetime(pr["target_time"]).dt.floor("D")
        g = pr.groupby(["station", "day"])["y_true"].agg(["mean", "count"])
        t0, t1 = (pd.Timestamp(v) for v in self.cfg["partitions"]["locked_test"])
        dates = pd.date_range(t0, t1 - pd.Timedelta(days=1), freq="D")
        self.write("manifest.json", {
            "sealed": False, "interval_label": INTERVAL_LABEL, "opened_at": m["utc_start"], "commit": m["git_commit"][:7], "freeze": m["freeze_sha256"][:12],
            "signed_off_by": m["signed_off_by"], "source": f"{RES}/final_test_manifest.json",
            "test_rows": self.num(m["test_rows_eligible"], f"{RES}/final_test_manifest.json", "test_rows_eligible", "rows"),
            "train_rows": self.num(m["train_rows"], f"{RES}/final_test_manifest.json", "train_rows", "rows"),
            "training_window": [str(v)[:10] for v in m["training_window"]], "metrics": rows,
            "comparison_note": "The validation score comes from the 12-month window ending December 2015. The frozen models trained on July 2015 to June 2016. Same recipe, different training rows.",
            "tape_note": "Test-period days average only the hours saved with the locked-test predictions.",
            "tape": {"dates": [d.strftime("%Y-%m-%d") for d in dates],
                     "stations": self.station_rows(g, dates, P, "daily mean of y_true at usable hours")}},
            [f"{RES}/final_test_manifest.json", T, W, B, P])

    def reproduce(self) -> None:
        md = (self.root / "docs" / "methods_draft.md").read_text(encoding="utf-8").partition("## Code appendix")[2]
        rows = [[re.sub(r"[`]", "", c.strip()) for c in ln.strip().strip("|").split("|")] for ln in md.splitlines() if ln.startswith("|")][2:]
        self.write("reproduce.json", {"command": "python -m src.run_all",
                                      "rows": [{"element": r[0], "script": r[1], "output": r[2]} for r in rows if len(r) == 3]}, ["docs/methods_draft.md"])

    def run(self) -> dict:
        for f in (self.tape, self.partitions, self.audit, self.models, self.h1, self.h2, self.learning,
                  self.station_weeks, self.manifest_json, self.reproduce):
            f()
        return {p.name: p.stat().st_size for p in sorted(self.out.glob("*.json"))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-pytest", action="store_true", help="reuse the last pytest report")
    args = ap.parse_args(argv)
    setup_logging()
    cfg = load_config()
    ex = Exporter(cfg, Path(cfg["_root"]) / "dashboard" / "public" / "data", skip_pytest=args.skip_pytest)
    sizes = ex.run()
    for k, v in sizes.items():
        log.info("%-22s %8.1f kB", k, v / 1024)
    log.info("total %.2f MB; missing: %s", sum(sizes.values()) / 1e6, ex.missing or "none")
    return 0


if __name__ == "__main__":
    sys.exit(main())
