"""Static report figures (PNG) drawn only from CSVs in results/REAL_UCI/.

Colour roles are fixed per entity across every figure (never by rank):
  persistence = neutral grey (baseline), ridge = blue, tree = orange, k-NN = aqua;
  protocol R = blue, protocol C = orange; training windows = one sequential blue ramp.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .utils import log, results_dir  # noqa: E402

INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0", "#fcfcfb"
MODEL_COLOR = {"persistence": "#7a7974", "ridge": "#2a78d6", "tree": "#eb6834", "knn": "#1baf7a"}
MODEL_LABEL = {"persistence": "Persistence", "ridge": "Ridge", "tree": "Decision tree", "knn": "k-NN"}
PROTO_COLOR = {"R": "#2a78d6", "C": "#eb6834"}
PROTO_LABEL = {"R": "Protocol R (blocked random weeks)", "C": "Protocol C (latest weeks)"}
SEQ = ["#9ec5f4", "#5598e7", "#256abf", "#104281"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9.5,
    "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False, "lines.linewidth": 2,
})


def _save(fig, cfg, name):
    p = results_dir(cfg) / "figures"
    p.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(p / name, dpi=160)
    plt.close(fig)
    log.info("figure %s", p / name)


def _read(cfg, name):
    p = results_dir(cfg) / name
    return pd.read_csv(p) if p.exists() else None


# ------------------------------------------------------------------ E1
def tuning_figures(cfg):
    for setting in cfg["tuning"]["settings"]:
        comp = _read(cfg, f"model_comparison_{setting}.csv")
        if comp is None:
            continue
        fig, ax = plt.subplots(figsize=(6.4, 3.2))
        y = np.arange(len(comp))
        for i, r in comp.iterrows():
            ax.barh(i, r["mae_mean"], xerr=r["mae_sd"] if r["mae_sd"] == r["mae_sd"] else 0,
                    color=MODEL_COLOR[r["model"]], height=0.55, error_kw={"ecolor": INK2, "lw": 1})
            ax.text(r["mae_mean"], i, f"  {r['mae_mean']:.2f}", va="center", color=INK, fontsize=9)
        ax.set_yticks(y, [f"{MODEL_LABEL[m]}\n{c.split('(')[-1].rstrip(')') if '(' in c else ''}"
                          for m, c in zip(comp["model"], comp["candidate"])])
        ax.invert_yaxis()
        ax.set_xlabel("Inner-validation MAE (ug/m3), mean +/- SD across seeds")
        ax.set_title(f"Primary four-model comparison ({setting})", loc="left")
        ax.grid(axis="y", visible=False)
        _save(fig, cfg, f"e1_model_comparison_{setting}.png")


# ------------------------------------------------------------------ H1
def h1_figures(cfg):
    sel, sp = _read(cfg, "h1_selections.csv"), _read(cfg, "h1_splits.csv")
    if sel is None or sp is None:
        return
    # 1. timeline of nested origins + common future blocks
    origins = sorted(sel["origin"].unique())
    seed0 = sorted(sel["seed"].unique())[0]
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(origins) + 1.4))
    for i, o in enumerate(origins):
        s = sp[(sp.origin == o) & (sp.seed == seed0)]
        p0, p1 = pd.Timestamp(s["pool_start"].iloc[0]), pd.Timestamp(s["pool_end"].iloc[0])
        f0, f1 = pd.Timestamp(s["future_start"].iloc[0]), pd.Timestamp(s["future_end"].iloc[0])
        ax.barh(i, (p1 - p0).days, left=p0, height=0.5, color=GRID)
        for proto in ("R", "C"):
            for _, w in s[s.protocol == proto].iterrows():
                a, b = pd.Timestamp(w["val_week_start"]), pd.Timestamp(w["val_week_end"])
                off = -0.13 if proto == "R" else 0.13
                ax.barh(i + off, (b - a).days, left=a, height=0.22, color=PROTO_COLOR[proto])
        ax.barh(i, (f1 - f0).days, left=f0, height=0.5, color=INK2)
    ax.set_yticks(range(len(origins)), [f"origin {o}" for o in origins])
    ax.invert_yaxis()
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=GRID, label="pre-origin pool"),
                       Patch(color=PROTO_COLOR["R"], label=f"R validation weeks (seed {seed0})"),
                       Patch(color=PROTO_COLOR["C"], label="C validation weeks"),
                       Patch(color=INK2, label="common future block")],
              loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, fontsize=8)
    ax.set_title("H1 design: nested forecast origins and common future blocks", loc="left")
    ax.grid(axis="y", visible=False)
    _save(fig, cfg, "h1_timeline.png")

    ov = sel[sel.scope == "overall"]
    # 2. validation MAE vs common-future MAE
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for proto in ("R", "C"):
        d = ov[ov.protocol == proto]
        ax.scatter(d["validation_MAE"], d["future_MAE"], s=36, color=PROTO_COLOR[proto],
                   edgecolor=SURFACE, linewidth=1.5, label=PROTO_LABEL[proto], zorder=3)
    lo = min(ov["validation_MAE"].min(), ov["future_MAE"].min()) * 0.95
    hi = max(ov["validation_MAE"].max(), ov["future_MAE"].max()) * 1.05
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls="--", zorder=1)
    ax.text(hi, hi, "y = x ", ha="right", va="bottom", color=MUTED, fontsize=8)
    ax.set_xlabel("Validation MAE of selected configuration")
    ax.set_ylabel("MAE on common future block")
    ax.set_title("H1: validation estimate vs common-future error", loc="left")
    ax.legend(loc="upper left", fontsize=8)
    _save(fig, cfg, "h1_validation_vs_future.png")

    # 3. selection frequency
    cnt = ov.groupby(["selected_candidate", "protocol"]).size().unstack(fill_value=0)
    for p in ("R", "C"):
        if p not in cnt:
            cnt[p] = 0
    cnt = cnt.loc[cnt.sum(axis=1).sort_values(ascending=True).index]
    fig, ax = plt.subplots(figsize=(6.8, 0.38 * len(cnt) + 1.3))
    y = np.arange(len(cnt))
    ax.barh(y - 0.19, cnt["R"], height=0.36, color=PROTO_COLOR["R"], label=PROTO_LABEL["R"])
    ax.barh(y + 0.19, cnt["C"], height=0.36, color=PROTO_COLOR["C"], label=PROTO_LABEL["C"])
    ax.set_yticks(y, cnt.index, fontsize=8)
    ax.set_xlabel("Times selected (origins x seeds)")
    ax.set_title("H1: overall selection frequency by protocol", loc="left")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", visible=False)
    _save(fig, cfg, "h1_selection_frequency.png")


# ------------------------------------------------------------------ H2
def h2_figures(cfg):
    w = _read(cfg, "h2_b1_windows.csv")
    if w is not None:
        order = [f"{m}m" if m != "full" else "full" for m in cfg["h2"]["b1"]["window_months"]]
        w = w[w.setting == w.setting.iloc[0]]
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
        for ax, version in zip(axes, ["natural", "capped"]):
            d = w[w.version == version]
            for m in [m for m in MODEL_COLOR if m in set(d.model)]:
                g = d[d.model == m].groupby("window")["eval_MAE"].agg(["mean", "std"]).reindex(order)
                x = np.arange(len(order))
                ax.plot(x, g["mean"], color=MODEL_COLOR[m], marker="o", ms=5, label=MODEL_LABEL[m])
                if version == "capped":
                    ax.fill_between(x, g["mean"] - g["std"], g["mean"] + g["std"], color=MODEL_COLOR[m], alpha=0.15, lw=0)
            rows = d.groupby("window")["n_train"].first().reindex(order)
            ax.set_xticks(range(len(order)), [f"{o}\n(n={int(n):,})" for o, n in zip(order, rows)], fontsize=8)
            ax.set_title("natural (all window rows)" if version == "natural"
                         else f"capped ({int(rows.iloc[0]):,} rows, band = SD over seeds)", fontsize=9)
        axes[0].set_ylabel("MAE, Jan-Jun 2016 evaluation rows")
        axes[0].legend(fontsize=8)
        fig.suptitle("H2-B1: training window length vs error", x=0.02, ha="left", fontweight="bold")
        _save(fig, cfg, "h2_b1_windows.png")
    r = _read(cfg, "h2_b2_paired.csv")
    if r is not None:
        r = r[r.setting == r.setting.iloc[0]]
        comps = list(dict.fromkeys(r["comparison"]))
        models = [m for m in MODEL_COLOR if m in set(r.model) and m != "persistence"]
        fig, ax = plt.subplots(figsize=(6.6, 3.0))
        for i, comp in enumerate(comps):
            for j, m in enumerate(models):
                d = r[(r.comparison == comp) & (r.model == m)]["paired_diff_mean"]
                yy = i + (j - 1) * 0.22
                ax.scatter(d, np.full(len(d), yy), s=22, color=MODEL_COLOR[m], edgecolor=SURFACE, lw=1, zorder=3,
                           label=MODEL_LABEL[m] if i == 0 else None)
                ax.plot([d.mean()] * 2, [yy - 0.09, yy + 0.09], color=INK, lw=2, zorder=4)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_yticks(range(len(comps)), comps, fontsize=8)
        ax.set_xlabel("Paired MAE difference (ug/m3); < 0 means the first (more recent) sample is better")
        ax.set_title("H2-B2: matched one-year samples\n(dots = seeds, black bar = mean over seeds)",
                     loc="left", fontsize=10)
        ax.legend(fontsize=8, loc="best")
        ax.grid(axis="y", visible=False)
        _save(fig, cfg, "h2_b2_paired_differences.png")


# ------------------------------------------------------------------ learning curves
def learning_curve_figure(cfg):
    lc = _read(cfg, "learning_curves.csv")
    if lc is None:
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for m, g in lc.groupby("model"):
        a = g.groupby("train_rows").agg(tr=("train_mae", "mean"), va=("val_mae", "mean"),
                                        va_sd=("val_mae", "std")).reset_index()
        ax.plot(a["train_rows"], a["va"], color=MODEL_COLOR[m], marker="o", ms=5, label=f"{MODEL_LABEL[m]} validation")
        ax.fill_between(a["train_rows"], a["va"] - a["va_sd"], a["va"] + a["va_sd"], color=MODEL_COLOR[m], alpha=0.15, lw=0)
        ax.plot(a["train_rows"], a["tr"], color=MODEL_COLOR[m], ls="--", marker="o", ms=4, label=f"{MODEL_LABEL[m]} training")
    ax.set_xscale("log")
    ax.set_xticks(sorted(lc["train_rows"].unique()), [f"{int(v/1000)}k" for v in sorted(lc["train_rows"].unique())])
    ax.minorticks_off()
    ax.set_xlabel("Training rows (nested subsets)")
    ax.set_ylabel("MAE (ug/m3)")
    ax.set_title("Learning curves, fixed hyperparameters (band = +/- SD over seeds)", loc="left", fontsize=10)
    ax.legend(fontsize=8, ncol=2)
    _save(fig, cfg, "learning_curves.png")


# ------------------------------------------------------------------ diagnostics
def diagnostics_figures(cfg):
    d = _read(cfg, "diag_error_by_delta.csv")
    if d is not None:
        fig, ax = plt.subplots(figsize=(6.6, 3.6))
        bins = list(dict.fromkeys(d["delta_bin"]))
        x = np.arange(len(bins))
        for m in [m for m in MODEL_COLOR if m in set(d.model)]:
            g = d[d.model == m].set_index("delta_bin").reindex(bins)
            ax.plot(x, g["mae"], color=MODEL_COLOR[m], marker="o", ms=5, label=MODEL_LABEL[m])
        ax.set_xticks(x, bins, rotation=30, fontsize=8)
        ax.set_xlabel("|PM2.5(t+1) - PM2.5(t)| bin (ug/m3)")
        ax.set_ylabel("MAE")
        ax.set_yscale("log")
        ax.set_title("Error vs actual one-hour change (inner validation)", loc="left")
        ax.legend(fontsize=8)
        _save(fig, cfg, "diag_error_vs_delta.png")
    c = _read(cfg, "diag_ridge_coef_path_alpha.csv")
    if c is not None:
        top = c[c.alpha == c.alpha.min()].assign(a=lambda t: t.coef.abs()).nlargest(8, "a")["feature"].tolist()
        fig, ax = plt.subplots(figsize=(6.6, 3.8))
        pal = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
        for i, f in enumerate(top):
            g = c[c.feature == f].sort_values("alpha")
            ax.plot(g["alpha"], g["coef"], color=pal[i], marker="o", ms=4, label=f)
        ax.set_xscale("log")
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xlabel("Ridge alpha")
        ax.set_ylabel("Coefficient (numeric inputs standardized;\none-hot columns unscaled)")
        ax.set_title("Ridge coefficient paths (8 largest at smallest alpha)", loc="left", fontsize=10)
        ax.legend(fontsize=7, ncol=2)
        _save(fig, cfg, "diag_ridge_coef_paths.png")
    t = _read(cfg, "diag_tree_complexity.csv")
    if t is not None:
        fig, axes = plt.subplots(1, len(t.min_samples_leaf.unique()), figsize=(8, 3.2), sharey=True)
        for ax, (leaf, g) in zip(np.atleast_1d(axes), t.groupby("min_samples_leaf")):
            g = g.sort_values("max_depth")
            ax.plot(g["max_depth"], g["val_mae_mean"], color=MODEL_COLOR["tree"], marker="o", label="validation")
            ax.plot(g["max_depth"], g["train_mae_mean"], color=MODEL_COLOR["tree"], ls="--", marker="o", label="training")
            ax.set_title(f"min_samples_leaf={leaf}", fontsize=9)
            ax.set_xlabel("max_depth")
        np.atleast_1d(axes)[0].set_ylabel("MAE")
        np.atleast_1d(axes)[0].legend(fontsize=8)
        fig.suptitle("Decision tree: training vs validation MAE by complexity", x=0.02, ha="left", fontweight="bold")
        _save(fig, cfg, "diag_tree_complexity.png")
    k = _read(cfg, "diag_knn_distances.csv")
    if k is not None:
        fig, ax = plt.subplots(figsize=(6.2, 3.4))
        per = list(dict.fromkeys(k["period"]))
        for i, p in enumerate(per):
            g = k[k.period == p]
            ax.errorbar(i, g["mean_dist_k"].mean(), yerr=g["mean_dist_k"].std() if len(g) > 1 else 0,
                        fmt="o", color=SEQ[min(i, 3)], ms=7, capsize=3)
        ax.set_xticks(range(len(per)), per, fontsize=8)
        ax.set_ylabel("Mean distance to k nearest training rows")
        ax.set_title("k-NN neighbour distance by query period", loc="left")
        ax.grid(axis="x", visible=False)
        _save(fig, cfg, "diag_knn_distances.png")


def all_figures(cfg):
    for f in (tuning_figures, h1_figures, h2_figures, learning_curve_figure, diagnostics_figures):
        try:
            f(cfg)
        except Exception as exc:
            log.warning("%s failed: %s", f.__name__, exc)
