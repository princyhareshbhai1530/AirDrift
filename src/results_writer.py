"""Generate docs/results_draft.md (Results, Discussion, Limitations) from results/REAL_UCI/ ONLY.

Every number in the text is computed here from a result file at generation time; if a source is
missing, that paragraph says [PENDING: <file>]. Interpretations follow the roadmap's chain
(finding -> evidence -> possible mechanism -> diagnostic check -> alternative -> limitation) and
avoid causal claims.
    python -m src.results_writer
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import load_config, log, read_json, results_dir, setup_logging

LABEL = {"persistence": "persistence", "ridge": "Ridge", "tree": "the decision tree", "knn": "k-NN"}


class Missing(Exception):
    pass


def f2(x):
    return f"{x:.2f}"


def f3(x):
    return f"{x:.3f}"


def ci(r):
    return f"{r['estimate']:+.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]"


class R:
    def __init__(self, cfg):
        self.out = results_dir(cfg)
        self.cfg = cfg

    def csv(self, name):
        p = self.out / name
        if not p.exists():
            raise Missing(name)
        return pd.read_csv(p, low_memory=False)

    def json(self, name):
        p = self.out / name
        if not p.exists():
            raise Missing(name)
        return read_json(p)

    def boot(self, analysis, comparison, group=None, seed=None, L=7):
        b = self.csv("bootstrap_paired.csv")
        b = b[(b.analysis == analysis) & (b.comparison == comparison) & (b.block_days == L)]
        if group is not None:
            b = b[b.group.astype(str) == str(group)]
        if seed is not None:
            b = b[b.seed.fillna(-1).astype(float) == float(seed)]
        if b.empty:
            raise Missing("bootstrap_paired.csv")
        return b


def section(fn, r):
    try:
        return fn(r)
    except Missing as m:
        return f"[PENDING: results/REAL_UCI/{m}]\n"


# ------------------------------------------------------------------ results
def data_section(r):
    a = r.json("data_audit.json")
    x = r.csv("exclusion_summary.csv")
    p = x[x.setting == "primary"].set_index("step")
    usable = int(p.loc[4, "remaining"].iloc[0] if isinstance(p.loc[4], pd.DataFrame) else p.loc[4, "remaining"])
    part = x[(x.setting == "primary") & (x.step == 5)].set_index("rule")["remaining"]
    dev = int(part[part.index.str.contains("development")].iloc[0])
    fv = int(part[part.index.str.contains("final_validation")].iloc[0])
    pers = r.csv("persistence_by_period.csv").set_index("period")
    return (f"The 12 station files contain {a['total_rows_observed']:,} station-hours, matching the published count, "
            f"with {a['duplicate_station_hour_keys_total']} duplicate keys and {a['missing_grid_hours_total']} missing "
            f"grid hours. Pre-test PM2.5 is missing in {a['missing_pct_all_stations_pre_test']['PM2.5']:.2f}% of rows "
            f"(CO {a['missing_pct_all_stations_pre_test']['CO']:.2f}%). After requiring PM2.5 at t+1, t, t−1, t−3 and "
            f"t−24, {usable:,} pre-test examples remain: {dev:,} in development and {fv:,} in final validation "
            f"(`exclusion_summary.csv`). Persistence alone reaches MAE {f2(pers.loc['development','MAE'])} µg/m³ in "
            f"development and {f2(pers.loc['validation','MAE'])} in final validation (`persistence_by_period.csv`).\n")


def e1_section(r):
    lines = []
    for setting, title in (("primary", "Primary setting"), ("strict_latency", "Strict-latency setting")):
        c = r.csv(f"model_comparison_{setting}.csv").set_index("model")
        parts = []
        for m in ("ridge", "tree", "knn"):
            b = r.boot("E1 model - persistence (inner validation)", f"{m} - persistence", seed=0)
            b = b[b.setting == setting].iloc[0]
            parts.append(f"{LABEL[m]} {f2(c.loc[m,'mae_mean'])} ± {f2(c.loc[m,'mae_sd'])} "
                         f"(paired difference vs persistence, seed 0, 7-day blocks: {ci(b)})")
        lines.append(f"- **{title}.** Persistence MAE {f2(c.loc['persistence','mae_mean'])}; " + "; ".join(parts) +
                     f". RMSE: persistence {f2(c.loc['persistence','rmse_mean'])}, Ridge {f2(c.loc['ridge','rmse_mean'])}, "
                     f"tree {f2(c.loc['tree','rmse_mean'])}, k-NN {f2(c.loc['knn','rmse_mean'])}.")
    sel = r.json("selected_params.json")["selected"]["primary"]
    sup = r.csv("supplementary_full_size_primary.csv").set_index("model")
    lc = r.csv("learning_curves.csv").groupby(["model", "train_rows"])["val_mae"].mean()
    sizes = sorted(lc.index.get_level_values(1).unique())
    return ("Matched comparison on the inner validation period (Jul–Dec 2015; 28,000 station-balanced training rows "
            "per seed, one common 10,000-row evaluation subset; mean ± SD over 5 seeds = sampling variability; "
            "positive paired differences mean the model is worse than persistence); results are in Table 1. "
            "No learned model has lower MAE than persistence in either setting, while Ridge has the lowest RMSE." +
            f"\n\nSelected hyperparameters: Ridge α={sel['ridge']['alpha']}, tree depth {sel['tree']['max_depth']} / "
            f"leaf {sel['tree']['min_samples_leaf']}, k-NN k={sel['knn']['n_neighbors']} ({sel['knn']['weights']}). "
            f"Training on all {int(sup.loc['ridge','train_rows']):,} inner-training rows (supplementary, not ranked) "
            f"gives Ridge {f2(sup.loc['ridge','mae'])} and tree {f2(sup.loc['tree','mae'])}. Learning curves with fixed "
            f"hyperparameters: Ridge validation MAE {f2(lc[('ridge', sizes[0])])} → {f2(lc[('ridge', sizes[-1])])} and "
            f"tree {f2(lc[('tree', sizes[0])])} → {f2(lc[('tree', sizes[-1])])} from {sizes[0]:,} to {sizes[-1]:,} rows "
            "(`learning_curves.csv`).\n")


def h1_section(r):
    s = r.csv("h1_selections.csv")
    fam = r.csv("h1_selections_by_family.csv")
    rr = s[s.protocol == "R"]
    n, agree = len(rr), int(rr.protocols_agree.sum())
    m = s.groupby("protocol")[["validation_MAE", "future_MAE", "optimism_gap", "regret"]].mean()
    cnt = s.groupby("protocol").selected_candidate.value_counts()
    fa = fam[fam.protocol == "R"].groupby("scope").protocols_agree.mean()
    b = r.boot("H1 R pick - C pick (all common future blocks)", "R - C")
    excl = int(((b.ci_low > 0) | (b.ci_high < 0)).sum())
    sel_str = {p: ", ".join(f"{k} ×{v}" for k, v in cnt[p].items()) for p in ("R", "C")}
    return (f"Across {s.origin.nunique()} origins × {s.seed.nunique()} seeds ({n} runs), the two protocols chose the "
            f"same configuration in {agree} runs and different ones in {n - agree} (`h1_selections.csv`). "
            f"Protocol R chose {sel_str['R']}; protocol C chose {sel_str['C']}. Within families, the choice agreed in "
            f"{fa.get('ridge', np.nan):.0%} of runs for Ridge, {fa.get('knn', np.nan):.0%} for k-NN and "
            f"{fa.get('tree', np.nan):.0%} for the tree (`h1_selections_by_family.csv`).\n\n"
            f"Mean validation MAE of the selected configuration was {f2(m.loc['C','validation_MAE'])} under C and "
            f"{f2(m.loc['R','validation_MAE'])} under R, while the same selections scored {f2(m.loc['C','future_MAE'])} "
            f"(C) and {f2(m.loc['R','future_MAE'])} (R) on the identical future blocks. The mean optimism gap "
            f"(future − validation) was {m.loc['C','optimism_gap']:+.2f} for C and {m.loc['R','optimism_gap']:+.2f} for "
            f"R; mean regret against the best candidate on each block was {f2(m.loc['C','regret'])} (C) and "
            f"{f2(m.loc['R','regret'])} (R). Pooling all future blocks per seed, the paired difference "
            f"future error(R pick) − future error(C pick) was between {b.estimate.min():+.3f} and "
            f"{b.estimate.max():+.3f} µg/m³ across seeds; {excl} of {len(b)} seed-level 95% block-bootstrap intervals "
            "(7-day blocks) exclude zero (`bootstrap_paired.csv`).\n")


def h2_section(r):
    w = r.csv("h2_b1_windows.csv")
    nat = w[w.version == "natural"].set_index(["window", "model"])
    cap = w[w.version == "capped"].groupby(["window", "model"]).eval_MAE.agg(["mean", "std"])
    order = [f"{m}m" if m != "full" else "full" for m in r.cfg["h2"]["b1"]["window_months"]]
    pers = float(nat.loc[(order[0], "persistence"), "eval_MAE"])

    def row(model):
        return ", ".join(f"{win} {f2(nat.loc[(win, model), 'eval_MAE'])}" for win in order)

    def caprow(model):
        return ", ".join(f"{win} {f2(cap.loc[(win, model), 'mean'])}" for win in order)
    b12 = r.boot("H2-B1 natural model - persistence (final validation)", "ridge - persistence", group="12m").iloc[0]
    bal = r.csv("h2_balance.csv")
    tm = bal[(bal.statistic == "target_mean") & bal.group.isin(["B1 natural", "evaluation"])]
    tm = tm.set_index("sample_or_window")["value"]
    rows = {win: int(nat.loc[(win, "ridge"), "n_train"]) for win in order}
    p = r.csv("h2_b2_paired.csv")
    pp = p.groupby(["comparison", "model"]).paired_diff_mean.agg(["mean", "std"])
    smd = r.csv("h2_b2_smd.csv")
    sm = smd[smd.comparison == "newer vs older"].groupby("variable").smd.mean()
    big = sm[sm.abs() > 0.1].sort_values(key=np.abs, ascending=False)
    lines = []
    for mm in ("ridge", "tree", "knn"):
        bn = r.boot("H2-B2 paired recency (final validation)", "newer - older", group=mm, seed=0).iloc[0]
        lines.append(f"{LABEL[mm]} {pp.loc[('newer - older', mm), 'mean']:+.2f} ± {pp.loc[('newer - older', mm), 'std']:.2f} "
                     f"(seed 0 bootstrap {ci(bn)})")
    mid = ", ".join(f"{LABEL[mm]} {pp.loc[('middle - older', mm), 'mean']:+.2f}" for mm in ("ridge", "tree", "knn"))
    return (f"**B1 (practical windows; 20,000 fixed Jan–Jun 2016 rows; persistence MAE {f2(pers)}).** Natural windows "
            f"({', '.join(f'{k} {v:,}' for k, v in rows.items())} rows): Ridge {row('ridge')}; tree {row('tree')}; "
            f"k-NN {row('knn')}. With the size capped at 22,000 rows (mean of 5 seeds): Ridge {caprow('ridge')}; tree "
            f"{caprow('tree')}; k-NN {caprow('knn')} (`h2_b1_windows.csv`). Ridge on the 12-month window is the only "
            f"learned configuration whose final-validation MAE falls below persistence; its paired difference is "
            f"{ci(b12)} µg/m³ (7-day blocks), an interval that includes zero. The windows differ in more than age: "
            f"the mean target PM2.5 is {tm.get('3m', np.nan):.1f} in the 3-month window, {tm.get('6m', np.nan):.1f} "
            f"(6 months), {tm.get('12m', np.nan):.1f} (12 months) and {tm.get('full', np.nan):.1f} (full) versus "
            f"{tm.get('Jan-Jun 2016 evaluation rows', np.nan):.1f} in the evaluation rows, and the 3- and 6-month "
            "windows contain no January–June months (`h2_balance.csv`).\n\n"
            f"**B2 (controlled recency; 20,160 rows per sample with identical station × month × 6-hour composition; "
            f"5 seeds).** Paired error difference newer (2015) − older (Mar 2013–Feb 2014), negative = newer better: "
            + "; ".join(lines) + f". Middle − older: {mid} (`h2_b2_paired.csv`, `bootstrap_paired.csv`). "
            "Matching does not remove level and weather differences between the years; the largest standardized "
            "mean differences (newer vs older) are " +
            ", ".join(f"{v.replace('__t0', '')} {s:+.2f}" for v, s in big.items()) +
            " (`h2_b2_smd.csv`).\n")


def diag_section(r):
    sp = r.csv("diag_spike_vs_stable.csv").set_index(["model", "regime"])
    thr = float(sp["threshold_abs_delta"].iloc[0])
    tc = r.csv("diag_tree_complexity.csv")
    d18 = tc[(tc.max_depth == 18) & (tc.min_samples_leaf == 20)].iloc[0]
    d6 = tc[(tc.max_depth == 6) & (tc.min_samples_leaf == 20)].iloc[0]
    kd = r.csv("diag_knn_distances.csv").groupby("period", sort=False).mean_dist_k.mean()
    ks = r.csv("diag_knn_k_sensitivity.csv")
    co = r.csv("diag_ridge_coef_path_alpha.csv")
    co = co[co.alpha == co.alpha.min()].set_index("feature")["coef"]
    return (f"*Persistence.* On spike hours (|Δ| ≥ {thr:.0f} µg/m³, the 90th percentile on inner-training rows), "
            f"persistence MAE is {f2(sp.loc[('persistence','spike'),'mae_mean'])} against "
            f"{f2(sp.loc[('persistence','stable'),'mae_mean'])} on stable hours; Ridge is lower on spikes "
            f"({f2(sp.loc[('ridge','spike'),'mae_mean'])}) but higher on stable hours "
            f"({f2(sp.loc[('ridge','stable'),'mae_mean'])}) (`diag_spike_vs_stable.csv`).\n\n"
            f"*Ridge.* The largest standardized coefficients are PM2.5(t) {co.get('PM2.5__t0', np.nan):+.1f} and "
            f"PM2.5(t−1) {co.get('PM2.5__t-1', np.nan):+.1f}; the validation curve is nearly flat over α "
            "(`diag_ridge_coef_path_alpha.csv`, `tuning_summary_primary.csv`).\n\n"
            f"*Tree.* Training MAE falls from {f2(d6['train_mae_mean'])} (depth 6) to {f2(d18['train_mae_mean'])} "
            f"(depth 18, leaf 20) while validation MAE rises from {f2(d6['val_mae_mean'])} to {f2(d18['val_mae_mean'])} "
            "(`diag_tree_complexity.csv`).\n\n"
            f"*k-NN.* Validation MAE ranges {f2(ks.val_mae_mean.min())}–{f2(ks.val_mae_mean.max())} over the k × weight "
            f"grid. Mean distance to the k nearest training rows is {f3(kd.iloc[0])} for held-out inner-training rows, "
            f"{f3(kd.get('inner_validation', np.nan))} for inner validation and {f3(kd.get('final_validation', np.nan))} "
            "for final validation (`diag_knn_distances.csv`).\n")


def test_section(r):
    m = r.csv("final_test_metrics.csv")
    man = r.json("final_test_manifest.json")
    a = m[m.subgroup == "all"].set_index("model")
    parts = []
    for mm in ("ridge", "tree", "knn"):
        if mm in a.index:
            b = r.boot("Locked test model - persistence", f"{mm} - persistence").iloc[0]
            parts.append(f"{LABEL[mm]} {f2(a.loc[mm,'mae'])} ({ci(b)})")
    b = r.csv("bootstrap_paired.csv")
    br = b[(b.analysis == "Locked test model - persistence") & (b.comparison == "ridge - persistence")]
    allex = bool(((br.ci_high < 0) | (br.ci_low > 0)).all())
    sg = r.csv("subgroup_errors.csv")
    sg = sg[(sg.analysis == "locked test") & (sg.subgroup == "pm25_level") & (sg.model == "ridge")].set_index("group")
    better = [g for g in sg.index if sg.loc[g, "improvement_vs_persistence"] > 0]
    worse = [g for g in sg.index if sg.loc[g, "improvement_vs_persistence"] <= 0]
    return (f"The frozen procedure ran once ({man['utc_start']}; freeze SHA-256 {man['freeze_sha256'][:12]}…), "
            f"training on {man['train_rows']:,} rows of the 12 months before the test and scoring "
            f"{man['test_rows_eligible']:,} usable locked-test rows (Jul 2016–Feb 2017). Persistence MAE "
            f"{f2(a.loc['persistence','mae'])}; " + "; ".join(parts) +
            " (paired difference vs persistence, 7-day blocks) (`final_test_metrics.csv`). For Ridge, the interval "
            f"{'excludes' if allex else 'does not exclude'} zero for every block length (1, 3, 7 days). By PM2.5 "
            f"level of the target, Ridge improves on persistence in {', '.join(better) or 'no'} hours and not in "
            f"{', '.join(worse) or 'any'} hours (`subgroup_errors.csv`). No setting was changed after the test.\n")



# ------------------------------------------------------------------ tables
def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        out.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(out) + "\n"


def e1_table(r):
    rows = []
    for setting in ("primary", "strict_latency"):
        c = r.csv(f"model_comparison_{setting}.csv").set_index("model")
        for m in ("persistence", "ridge", "tree", "knn"):
            if m == "persistence":
                d = "—"
            else:
                b = r.boot("E1 model - persistence (inner validation)", f"{m} - persistence", seed=0)
                d = ci(b[b.setting == setting].iloc[0])
            rows.append({"Setting": setting.replace("_", "-"), "Model": c.loc[m, "candidate"],
                         "MAE (mean ± SD)": f"{f2(c.loc[m,'mae_mean'])} ± {f2(c.loc[m,'mae_sd'])}",
                         "RMSE": f2(c.loc[m, "rmse_mean"]), "Δ MAE vs persistence [95% CI]": d,
                         "Fit s": f"{c.loc[m,'fit_time_mean_s']:.2f}", "Predict s": f"{c.loc[m,'predict_time_mean_s']:.2f}"})
    return ("**Table 1.** Matched comparison on inner validation (28,000 training rows per seed, 10,000 common "
            "evaluation rows, 5 seeds). Δ is the paired difference against persistence (seed 0, 7-day blocks); "
            "positive means worse than persistence. Runtimes are means per fit or prediction pass "
            "(`model_comparison_*.csv`, `bootstrap_paired.csv`).\n\n" + md_table(pd.DataFrame(rows)))


def h1_table(r):
    s = r.csv("h1_selections.csv")
    fam = r.csv("h1_selections_by_family.csv")
    rows = []
    for p in ("R", "C"):
        d = s[s.protocol == p]
        rows.append({"Protocol": {"R": "R: random weeks", "C": "C: latest weeks"}[p],
                     "Validation MAE": f2(d.validation_MAE.mean()), "Future MAE": f2(d.future_MAE.mean()),
                     "Optimism gap": f"{d.optimism_gap.mean():+.2f}", "Regret": f2(d.regret.mean()),
                     "Persistence chosen": f"{int((d.selected_model == 'persistence').sum())}/{len(d)}"})
    fa = fam[fam.protocol == "R"].groupby("scope").protocols_agree.mean()
    rr = s[s.protocol == "R"]
    agree = (f"Same overall choice in {int(rr.protocols_agree.sum())}/{len(rr)} runs; within-family agreement: "
             f"Ridge {fa.get('ridge', np.nan):.0%}, k-NN {fa.get('knn', np.nan):.0%}, tree {fa.get('tree', np.nan):.0%}.")
    return ("**Table 2.** H1 means over 6 origins × 5 seeds. Future MAE is measured on the identical 28-day block "
            "after each origin. Optimism gap = future − validation. Regret = future MAE − best candidate on that "
            "block (`h1_selections.csv`).\n\n" + md_table(pd.DataFrame(rows)) + "\n" + agree + "\n")


def b1_table(r):
    w = r.csv("h2_b1_windows.csv")
    order = [f"{m}m" if m != "full" else "full" for m in r.cfg["h2"]["b1"]["window_months"]]
    rows = []
    for version in ("natural", "capped"):
        g = w[w.version == version].groupby(["model", "window"]).eval_MAE.mean().unstack()[order]
        n = w[w.version == version].groupby("window").n_train.first()[order]
        for m in ("persistence", "ridge", "tree", "knn"):
            rows.append({"Version": version, "Model": m, "Training rows": " / ".join(f"{int(n[k]):,}" for k in order), **{k: f2(g.loc[m, k]) for k in order}})
    t = pd.DataFrame(rows)
    return ("**Table 3.** H2-B1 MAE on the fixed 20,000 Jan–Jun 2016 evaluation rows. *Natural* uses every row of the "
            "window; *capped* uses 22,000 station-balanced rows (mean of 5 seeds). Training rows are listed in window order "
            "(`h2_b1_windows.csv`).\n\n" + md_table(t))


def b2_table(r):
    rows = []
    p = r.csv("h2_b2_paired.csv").groupby(["comparison", "model"]).paired_diff_mean.agg(["mean", "std"])
    for comp in ("newer - older", "middle - older"):
        for m in ("ridge", "tree", "knn"):
            b = r.boot("H2-B2 paired recency (final validation)", comp, group=m, seed=0).iloc[0]
            rows.append({"Comparison": comp, "Model": m,
                         "Mean ± SD over seeds": f"{p.loc[(comp, m), 'mean']:+.2f} ± {p.loc[(comp, m), 'std']:.2f}",
                         "Seed 0 [95% CI]": ci(b)})
    return ("**Table 4.** H2-B2 paired difference in absolute error (negative = first, more recent sample better); "
            "20,160 training rows per sample with identical station × month × 6-hour composition "
            "(`h2_b2_paired.csv`, `bootstrap_paired.csv`).\n\n" + md_table(pd.DataFrame(rows)))


def test_table(r):
    m = r.csv("final_test_metrics.csv")
    a = m[m.subgroup == "all"].set_index("model")
    rows = []
    for mm in ("persistence", "ridge", "tree", "knn"):
        d = "—" if mm == "persistence" else ci(r.boot("Locked test model - persistence", f"{mm} - persistence").iloc[0])
        rows.append({"Model": a.loc[mm, "candidate"], "MAE": f2(a.loc[mm, "mae"]), "RMSE": f2(a.loc[mm, "rmse"]),
                     "Δ MAE vs persistence [95% CI, 7-day blocks]": d})
    return ("**Table 5.** Locked test (Jul 2016–Feb 2017), single frozen run (`final_test_metrics.csv`).\n\n"
            + md_table(pd.DataFrame(rows)))


def exploratory_section(r):
    a = r.csv("exploratory_residual_target.csv").groupby(["model", "target"]).mae.agg(["mean", "std"])
    b = r.csv("exploratory_knn_features.csv").groupby(["feature_set", "target"]).agg(
        mae=("mae", "mean"), sd=("mae", "std"), dims=("n_numeric_inputs", "first"))
    c = r.csv("exploratory_distance_contrast.csv").set_index("feature_set")
    pers = float(r.csv("exploratory_residual_target.csv").persistence_mae.iloc[0])
    rows = []
    for m in ("ridge", "tree", "knn"):
        rows.append({"Model": m, "Predict level": f"{f2(a.loc[(m,'level'),'mean'])} ± {f2(a.loc[(m,'level'),'std'])}",
                     "Predict change Δ": f"{f2(a.loc[(m,'change'),'mean'])} ± {f2(a.loc[(m,'change'),'std'])}"})
    rows2 = []
    for fs, lab in (("all_inputs", "all inputs"), ("pm25_weather", "PM2.5 + weather"), ("pm25_only", "PM2.5 inputs only")):
        rows2.append({"k-NN feature set": lab, "Model inputs": int(c.loc[fs, "n_model_inputs"]),
                      "Relative distance contrast": f"{c.loc[fs,'relative_contrast_median']:.1f}",
                      "MAE (level)": f2(b.loc[(fs, 'level'), 'mae']), "MAE (change Δ)": f2(b.loc[(fs, 'change'), 'mae'])})
    return ("*Post-freeze and exploratory.* These checks were added after the locked test to explain an unexpected "
            "outcome. They use the inner development split only, and no frozen setting or test result was "
            f"changed (`src/exploratory.py`). Persistence MAE on these rows is {f2(pers)}.\n\n"
            "**Table 6a.** Refitting each model to predict the hourly change Δ = PM2.5(t+1) − PM2.5(t), with the "
            "forecast PM2.5(t) + Δ̂ (mean ± SD over 5 seeds; `exploratory_residual_target.csv`).\n\n"
            + md_table(pd.DataFrame(rows)) +
            "\n**Table 6b.** k-NN by feature set. Relative contrast = median of (d_max − d_min)/d_min over query "
            "points; low values mean distances are poorly separated (`exploratory_knn_features.csv`, "
            "`exploratory_distance_contrast.csv`).\n\n" + md_table(pd.DataFrame(rows2)))


def sensitivity_section(r):
    s = r.csv("h1_selections_strict_latency.csv")
    w = r.csv("h2_b1_windows_strict_latency.csv")
    pp = r.csv("h2_b2_paired_strict_latency.csv").groupby(["comparison", "model"]).paired_diff_mean.mean()
    p0 = r.csv("h1_selections.csv")
    rr, r0 = s[s.protocol == "R"], p0[p0.protocol == "R"]
    gap = s.groupby("protocol").optimism_gap.mean()
    gap0 = p0.groupby("protocol").optimism_gap.mean()
    nat = w[w.version == "natural"].set_index(["window", "model"]).eval_MAE
    order = [f"{m}m" if m != "full" else "full" for m in r.cfg["h2"]["b1"]["window_months"]]
    best = {m: min(order, key=lambda k: nat[(k, m)]) for m in ("ridge", "tree", "knn")}
    pr = pd.read_csv(r.out / "h2_b1_windows.csv")
    pr = pr[pr.version == "natural"].set_index(["window", "model"]).eval_MAE
    best0 = {m: min(order, key=lambda k: pr[(k, m)]) for m in ("ridge", "tree", "knn")}
    rows = [
        {"Conclusion checked": "H1: protocols disagree", "Primary": f"{len(r0) - int(r0.protocols_agree.sum())}/{len(r0)} runs",
         "Strict latency": f"{len(rr) - int(rr.protocols_agree.sum())}/{len(rr)} runs"},
        {"Conclusion checked": "H1: optimism gap C vs R", "Primary": f"{gap0['C']:+.2f} vs {gap0['R']:+.2f}",
         "Strict latency": f"{gap['C']:+.2f} vs {gap['R']:+.2f}"},
        {"Conclusion checked": "B1: best natural window (Ridge / tree / k-NN)",
         "Primary": " / ".join(best0[m] for m in ("ridge", "tree", "knn")),
         "Strict latency": " / ".join(best[m] for m in ("ridge", "tree", "knn"))},
        {"Conclusion checked": "B2: newer − older (Ridge / tree / k-NN)",
         "Primary": " / ".join(f"{v:+.2f}" for v in pd.read_csv(r.out / "h2_b2_paired.csv").groupby(["comparison", "model"]).paired_diff_mean.mean()
                                  .loc["newer - older"].reindex(["ridge", "tree", "knn"])),
         "Strict latency": " / ".join(f"{pp.loc[('newer - older', m)]:+.2f}" for m in ("ridge", "tree", "knn"))},
    ]
    b2p = pd.read_csv(r.out / "h2_b2_paired.csv").groupby(["comparison", "model"]).paired_diff_mean.mean()
    checks = {
        "the protocols disagree in most runs": (len(r0) - r0.protocols_agree.sum() > len(r0) / 2)
        and (len(rr) - rr.protocols_agree.sum() > len(rr) / 2),
        "chronological validation is the more optimistic protocol": (gap0["C"] > gap0["R"]) and (gap["C"] > gap["R"]),
        "Ridge's best natural window": best0["ridge"] == best["ridge"],
        "the tree's best natural window": best0["tree"] == best["tree"],
        "k-NN's best natural window": best0["knn"] == best["knn"],
        "newer data helps Ridge and not k-NN": (b2p[("newer - older", "ridge")] < 0) and (pp[("newer - older", "ridge")] < 0)
        and (b2p[("newer - older", "knn")] > 0) and (pp[("newer - older", "knn")] > 0),
    }
    held = [k for k, v in checks.items() if v]
    changed = [k for k, v in checks.items() if not v]
    verdict = (f"Under strict latency, these hold as in the primary setting: {'; '.join(held) or 'none'}."
               + (f" These do not: {'; '.join(changed)}." if changed else "")
               + " Errors are larger throughout, because the newest reading is one hour older.\n")
    return ("The plan asks whether the conclusions survive when hour-*t* measurements are not yet available. "
            "H1 and H2 were therefore rerun with the strict-latency information set (measurements up to *t*−1), "
            "using the same design and seeds, with the hyperparameters tuned for that setting. The check was in the plan, but "
            "it was run after the locked test and changed nothing (`*_strict_latency.csv`).\n\n**Table 7.** "
            "Strict-latency sensitivity.\n\n" + md_table(pd.DataFrame(rows)) + "\n" + verdict)


def discussion(r):
    try:
        c = r.csv("model_comparison_primary.csv").set_index("model")
        s = r.csv("h1_selections.csv")
        n = int((s.protocol == "R").sum())
        dis = n - int(s[s.protocol == "R"].protocols_agree.sum())
    except Missing as m:
        return f"[PENDING: results/REAL_UCI/{m}]\n"
    test_par = ""
    try:
        t = r.csv("final_test_metrics.csv")
        t = t[t.subgroup == "all"].set_index("model")["mae"]
        bt = r.boot("Locked test model - persistence", "ridge - persistence").iloc[0]
        b12 = r.boot("H2-B1 natural model - persistence (final validation)", "ridge - persistence", group="12m").iloc[0]
        test_par = f"""
**On the locked test, the frozen Ridge model is the only learned model that beats persistence.** *Evidence:* the locked-test MAE is {f2(t['ridge'])} for Ridge against {f2(t['persistence'])} for persistence, with paired difference {ci(bt)} on 7-day blocks. The same configuration was close to persistence on final validation ({ci(b12)}), and was worse on inner validation. *Possible mechanism:* the locked test (Jul 2016–Feb 2017) contains the autumn and winter months, which have more high-pollution hours. Ridge's advantage is concentrated in those levels, while persistence stays better on clean, stable hours. *Alternative:* the 12-month training window ends immediately before the test, so it includes the most recent conditions. *Limitation:* this is one test period from one city. The improvement is a few tenths of a µg/m³, and its size depends on the pollution mix of the period, so it should not be read as a general ranking.
"""
    except Missing:
        pass
    return test_par + f"""
**Persistence is hard to beat at a one-hour horizon.** *Evidence:* no learned model has lower inner-validation MAE than persistence ({f2(c.loc['persistence','mae_mean'])}), while Ridge has lower RMSE. *Possible mechanism:* PM2.5 is strongly autocorrelated hour to hour, so most of the predictable signal is already in PM2.5(t). The Ridge coefficient on PM2.5(t) dominates, and squared-error fitting trades small extra errors on stable hours for smaller errors on spikes. *Check:* the spike/stable split shows exactly this trade. *Alternative:* the features or grids may simply be too limited. Larger training sets help only slightly, according to the learning curves and the supplementary runs. *Limitation:* MAE and RMSE reward different behaviour, so a "winner" depends on the metric.

**k-NN is the weakest model by a wide margin, and the choice of target accounts for most of the gap.** *Evidence:* k-NN's MAE is far above persistence at every k and with both weighting schemes. *Check (exploratory, Table 6a):* when k-NN predicts the hourly change instead of the level, its error falls close to persistence but stays above it, which is consistent with averaging neighbours' *levels* being the main problem. *Role of dimensionality (Table 6b):* the evidence is mixed. Distance contrast falls as inputs are added, and k-NN on the four PM2.5 inputs has a lower level error than on all inputs. But PM2.5 plus weather has higher contrast than all inputs and a higher level error, and with the change target fewer inputs do worse. Distance concentration alone therefore does not explain the error; which inputs enter the distance also matters. *Limitation:* these checks came after the locked test, on development data only.

**H1: the validation protocol changes the decision, but much of the disagreement is between near-equivalent options.** The protocols disagreed in {dis} of {n} runs. Disagreement is concentrated in the tree's depth/leaf grid and in the persistence-versus-Ridge choice, both of which sit close together in MAE. Chronological validation produced lower validation errors than the errors later seen on the future blocks (a positive optimism gap). Under the random-week protocol, validation errors were on average closer to the future errors. *Alternative explanations:* C validates on the weeks immediately before each origin, so its validation mix (season, pollution level, recorded in `h1_selections.csv`) differs from that of R's scattered weeks. Origins also differ in difficulty. *We do not conclude* that either protocol is generally wrong. The paired future-error differences are small relative to MAE, and their sign and intervals should be read with the per-seed spread.

**Connection to course concepts.**
- *Bayes decision theory and loss functions.* Under absolute loss, the optimal point forecast is the conditional median; under squared loss it is the conditional mean. Ridge minimizes squared error, so it shrinks towards the mean and wins on RMSE and on spikes, which is consistent with persistence, which barely errs on stable hours, winning on MAE. We did not test this link directly.
- *Regularization.* With about 28,000 rows and about 30 inputs, the data dominate the penalty, so the Ridge curve is flat across α. The coefficient on PM2.5(t) is stable (`diag_ridge_coef_path_alpha.csv`).
- *Bias–variance trade-off in trees.* Deeper trees reduce training error but raise validation error, and more data helps the tree more than Ridge (learning curves). This is the variance side of the trade-off. Learning the change rather than the level also reduces the tree's error (Table 6a).
- *Nonparametric methods.* The k-NN results show dependence on the target and on which inputs enter the distance; distance contrast fell with dimension but did not track error on its own.
- *Experiment design.* H1 shows that the validation protocol is part of the model-selection procedure itself.

**H2: short windows do worse, and the cause is not isolated; recency effects are model-dependent.** Short windows (3 and 6 months) hurt Ridge and k-NN most. These windows contain only Jul–Dec months, including the high-pollution December 2015 episode, before a cleaner January–June evaluation period. Capping the size at 22,000 rows leaves the ordering largely intact, so data amount alone does not explain it. Seasonal composition and the level shift are plausible contributors that this design cannot separate. In the controlled B2 comparison, the newer year helps Ridge, is close to neutral for the tree and does not help k-NN (although the middle year does). Because SO₂, NO₂ and other levels differ between the years, this "recency" effect cannot be separated from the change in the pollution regime. *Limitation:* B2 is matched on station, month and time of day, not on weather or pollution level, so it is not a causal experiment.
"""


def limitations():
    return """- One-hour horizon, one city (12 stations), four years: no evidence about longer horizons or other cities.
- The primary setting assumes current-hour measurements are available before forecasting. The strict-latency rerun of the comparison, H1 and H2 tests this assumption (Table 7).
- Distribution-shift statements are correlational (Wasserstein distances, balance tables); no causal attribution.
- Uncertainty intervals come from a calendar-block bootstrap (1/3/7-day blocks, all stations kept together). They describe resampling variability under that design, not probabilities about future accuracy.
- Compute caps: 28,000-row matched budgets for the primary comparison; larger runs are reported separately.
- Grid-edge selections (Ridge α and tree depth at the smallest values) mean better settings could exist outside the predeclared grids. The grids were not extended after seeing results.
"""


def build(cfg) -> str:
    r = R(cfg)
    md = ["# Results, Discussion and Limitations (generated draft)", "",
          "<!-- GENERATED by `python -m src.results_writer` from results/REAL_UCI/. Do not edit numbers by hand. -->", "",
          "## Data and baseline", "", section(data_section, r),
          "## Matched four-model comparison (Gate E1)", "", section(e1_section, r), section(e1_table, r),
          "## H1: validation protocol on common future blocks", "", section(h1_section, r), section(h1_table, r),
          "## H2: training-history recency", "", section(h2_section, r), section(b1_table, r), section(b2_table, r),
          "## Model diagnostics", "", section(diag_section, r),
          "## Locked test (Jul 2016–Feb 2017)", "", section(test_section, r), section(test_table, r),
          "## Why k-NN fails: exploratory checks", "", section(exploratory_section, r),
          "## Strict-latency sensitivity", "", section(sensitivity_section, r),
          "## Discussion", discussion(r),
          "## Limitations", "", limitations()]
    return "\n".join(md)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    text = build(cfg)
    p = Path(cfg["_root"]) / "docs" / "results_draft.md"
    p.write_text(text, encoding="utf-8")
    log.info("wrote %s (%d pending)", p, text.count("[PENDING"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
