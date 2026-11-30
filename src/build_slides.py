"""Five-minute video materials: deliverables/DS8002_project_slides_Patel_Katepalli.pdf (16:9 deck)
and docs/video_script.md (timed narration). Every number is read from results/REAL_UCI/.
    python -m src.build_slides
"""
from __future__ import annotations

import argparse
import base64
import html
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

from .build_report import browser
from .utils import load_config, log, read_json, results_dir, setup_logging

SLIDES_NAME = "DS8002_project_slides_Patel_Katepalli.pdf"

CSS = """
@page { size: 13.333in 7.5in; margin: 0; }
* { box-sizing: border-box; }
body { margin: 0; font-family: 'Segoe UI', Arial, sans-serif; color: #111; background: #fff; }
.slide { width: 13.333in; height: 7.5in; padding: 0.55in 0.7in; page-break-after: always; position: relative; overflow: hidden; }
h1 { font-size: 34pt; margin: 0 0 10pt; line-height: 1.1; }
h2 { font-size: 26pt; margin: 0 0 14pt; color: #0d366b; }
p, li { font-size: 17pt; line-height: 1.35; margin: 0 0 7pt; }
ul { margin: 0; padding-left: 22pt; }
.kicker { color: #2a78d6; font-weight: 700; font-size: 14pt; letter-spacing: .04em; text-transform: uppercase; }
.two { display: grid; grid-template-columns: 1fr 1fr; gap: 0.35in; align-items: start; }
.big { font-size: 40pt; font-weight: 700; color: #0d366b; }
.note { font-size: 12pt; color: #555; position: absolute; bottom: 0.3in; left: 0.7in; right: 0.7in; }
img { max-width: 100%; max-height: 4.6in; display: block; margin: 0 auto; }
table { border-collapse: collapse; font-size: 14pt; width: 100%; }
th, td { border-bottom: 1px solid #ccc; padding: 5px 8px; text-align: left; }
th { color: #0d366b; }
.good { color: #008300; font-weight: 700; } .bad { color: #c0392b; font-weight: 700; }
"""


def img(cfg, name):
    p = results_dir(cfg) / "figures" / name
    if not p.exists():
        return ""
    return f'<img src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}">'


def numbers(cfg) -> dict:
    out = results_dir(cfg)
    rd = lambda n: pd.read_csv(out / n, low_memory=False)
    c = rd("model_comparison_primary.csv").set_index("model")
    s = rd("h1_selections.csv")
    rr = s[s.protocol == "R"]
    t = rd("final_test_metrics.csv")
    t = t[t.subgroup == "all"].set_index("model")
    b = rd("bootstrap_paired.csv")
    bt = b[(b.analysis == "Locked test model - persistence") & (b.comparison == "ridge - persistence") & (b.block_days == 7)].iloc[0]
    ex = rd("exploratory_residual_target.csv").groupby(["model", "target"]).mae.mean()
    p = rd("h2_b2_paired.csv").groupby(["comparison", "model"]).paired_diff_mean.mean()
    w = rd("h2_b1_windows.csv")
    nat = w[w.version == "natural"].set_index(["window", "model"]).eval_MAE
    a = read_json(out / "data_audit.json")
    x = rd("exclusion_summary.csv")
    usable = int(x[(x.setting == "primary") & (x.step == 4)]["remaining"].iloc[0])
    return dict(
        rows=a["total_rows_observed"], usable=usable, pers=c.loc["persistence", "mae_mean"],
        ridge=c.loc["ridge", "mae_mean"], tree=c.loc["tree", "mae_mean"], knn=c.loc["knn", "mae_mean"],
        ridge_rmse=c.loc["ridge", "rmse_mean"], pers_rmse=c.loc["persistence", "rmse_mean"],
        runs=len(rr), disagree=len(rr) - int(rr.protocols_agree.sum()),
        gapC=s[s.protocol == "C"].optimism_gap.mean(), gapR=s[s.protocol == "R"].optimism_gap.mean(),
        futC=s[s.protocol == "C"].future_MAE.mean(), futR=s[s.protocol == "R"].future_MAE.mean(),
        t_pers=t.loc["persistence", "mae"], t_ridge=t.loc["ridge", "mae"], t_tree=t.loc["tree", "mae"],
        t_knn=t.loc["knn", "mae"], t_lo=bt.ci_low, t_hi=bt.ci_high, t_est=bt.estimate,
        knn_level=ex[("knn", "level")], knn_change=ex[("knn", "change")],
        b2_ridge=p[("newer - older", "ridge")], b2_knn=p[("newer - older", "knn")],
        r3=nat[("3m", "ridge")], r12=nat[("12m", "ridge")], k3=nat[("3m", "knn")], kfull=nat[("full", "knn")],
)


def slides(cfg, n) -> list[str]:
    return [
        f"""<div class='kicker'>DS8002 · Focused ML Investigation</div>
<h1>AirDrift: When do historical validation choices mislead us about future forecast performance?</h1>
<p>One-hour-ahead PM2.5 at 12 Beijing stations (UCI dataset 501, {n['rows']:,} station-hours, 2013–2017)</p>
<ul><li><b>H1:</b> does random-week vs chronological validation change the model we pick, and does that matter on the <i>same</i> future?</li>
<li><b>H2:</b> does recent training data help once size and season are held fixed?</li>
<li>Four course methods: persistence baseline, Ridge, decision tree, k-NN</li></ul>
<div class='note'>Princy Patel · Katepalli Lakshmi Vagdevi</div>""",
        f"""<h2>What we built: a leakage-safe evaluation pipeline</h2>
<div class='two'><ul>
<li>Exact (station, timestamp) joins for target t+1 and lags t−1, t−3, t−24; no row shifts</li>
<li>Splits by <b>target</b> time; 25-hour calendar purge at every boundary</li>
<li>Imputation and scaling fitted inside training-only pipelines</li>
<li>Locked test (Jul 2016–Feb 2017) behind a code guard: opened <b>once</b>, after a signed freeze</li>
<li>Automated leakage and timing tests; one command reruns everything except the locked test</li></ul>
<div><p class='big'>{n['usable']:,}</p><p>usable pre-test examples after the exclusion rules</p>
<p>Station-balanced matched samples · 5 seeds · calendar-block bootstrap (all stations kept together)</p></div></div>""",
        f"""<h2>Fair comparison: persistence is hard to beat</h2>
<div class='two'><div>{img(cfg, 'e1_model_comparison_primary.png')}</div><div>
<p>Same 28,000 training rows and the same 10,000 evaluation rows for every model</p>
<p>MAE: persistence <b>{n['pers']:.2f}</b>, Ridge {n['ridge']:.2f}, tree {n['tree']:.2f}, k-NN {n['knn']:.2f}</p>
<p>But Ridge has <b>lower RMSE</b> ({n['ridge_rmse']:.2f} vs {n['pers_rmse']:.2f})</p>
<p><i>Bayes decision theory:</i> absolute loss favours the conditional median, so persistence wins on MAE; squared loss favours the conditional mean, so Ridge wins on spikes and RMSE</p></div></div>""",
        f"""<h2>H1: the protocol changes the decision, not the outcome</h2>
<div class='two'><div>{img(cfg, 'h1_timeline.png')}</div><div>
<p>6 origins × 5 seeds; both picks refit and scored on the <b>identical</b> next 28 days</p>
<p>Picks differed in <b>{n['disagree']} of {n['runs']}</b> runs</p>
<p>Chronological validation was more optimistic: gap {n['gapC']:+.2f} vs {n['gapR']:+.2f} µg/m³</p>
<p>…yet future MAE was nearly equal: {n['futC']:.2f} (C) vs {n['futR']:.2f} (R)</p></div></div>""",
        f"""<h2>H2: "recency" is entangled with season and pollution level</h2>
<div class='two'><div>{img(cfg, 'h2_b1_windows.png')}</div><div>
<p><b>B1:</b> a 3-month window hurts (Ridge {n['r3']:.2f} vs {n['r12']:.2f} at 12 months; k-NN {n['k3']:.1f} vs {n['kfull']:.1f}), and capping all windows at 22k rows keeps the pattern</p>
<p><b>B2:</b> one-year samples matched exactly on station × month × 6-hour block</p>
<p>Newer − older: Ridge <span class='good'>{n['b2_ridge']:+.2f}</span>, k-NN <span class='bad'>{n['b2_knn']:+.2f}</span></p>
<p>SO₂ and NO₂ levels differ between years, so this is not causal</p></div></div>""",
        f"""<h2>Why k-NN fails, and the locked test</h2>
<div class='two'><div>
<p><b>Diagnosis (post-freeze, development data only):</b></p>
<ul><li>Predict the <i>change</i> instead of the level: k-NN MAE {n['knn_level']:.2f} → <b>{n['knn_change']:.2f}</b></li>
<li>Dimensionality: mixed evidence. Distance contrast falls with more inputs, but does not track error on its own</li></ul></div><div>
<table><tr><th>Locked test</th><th>MAE</th></tr>
<tr><td>Persistence</td><td>{n['t_pers']:.2f}</td></tr><tr><td>Ridge (12-month window)</td><td><b>{n['t_ridge']:.2f}</b></td></tr>
<tr><td>Tree</td><td>{n['t_tree']:.2f}</td></tr><tr><td>k-NN</td><td>{n['t_knn']:.2f}</td></tr></table>
<p>Ridge − persistence: {n['t_est']:+.2f} [{n['t_lo']:+.2f}, {n['t_hi']:+.2f}], 7-day block bootstrap</p></div></div>""",
        """<h2>Takeaways</h2>
<ul><li>The validation protocol is part of model selection: it changed the choice in most runs, though the choices performed similarly</li>
<li>Apparent recency effects need size and composition controls; with them, effects differ by model</li>
<li>Persistence is a strong baseline at one hour; Ridge's edge comes from polluted, fast-changing hours</li>
<li>Most of k-NN's gap is tied to predicting the level; the role of dimensionality is mixed</li>
<li><b>Limits:</b> one city, one-hour horizon, correlational shift evidence, matched-but-not-causal B2</li></ul>
<div class='note'>Code, tests and every number: DS8002_project_code_Patel_Katepalli.zip · report: DS8002_project_report_Patel_Katepalli.pdf</div>""",
    ]


def script(n) -> str:
    return f"""# Five-minute video script (generated from results/REAL_UCI/)

Read at a natural pace (about 130 words per minute). Timings are cumulative. The slide numbers refer to `deliverables/{SLIDES_NAME}`. Each section notes which rubric item it serves.

**Slide 1, 0:00–0:35 (question and contribution, 2 pts).**
"Forecasting papers usually report one accuracy number, from one validation design. AirDrift asks when those design choices mislead us. We forecast PM2.5 one hour ahead at twelve Beijing stations, using {n['rows']:,} station-hours from the UCI repository. Hypothesis one: does random-week versus chronological validation change which model we pick, and does that matter on the same future period? Hypothesis two: does recent data help once sample size and season are held fixed? We compare four course methods: a persistence baseline, Ridge regression, a decision tree and k-nearest neighbours."

**Slide 2, 0:35–1:20 (technical work, part of the 4 pts).**
"Most of the work is making the evaluation trustworthy. Targets and lags come from exact station-and-timestamp joins, so a missing hour can never turn a one-hour forecast into a two-hour one. Splits use the target time, with a 25-hour purge at every boundary, because the 24-hour lag would otherwise share raw readings across splits. Imputation and scaling are fitted only on training rows. The July 2016 to February 2017 test period sits behind a code guard. It was opened exactly once, after we signed a freeze file. Automated tests check the joins, the purges and the guard, and one command reruns everything except that single test."

**Slide 3, 1:20–2:05 (methods and evidence).**
"In a fair comparison, every model sees the same 28,000 training rows and the same evaluation rows, over five seeds. Persistence wins on mean absolute error, at {n['pers']:.2f}, ahead of Ridge at {n['ridge']:.2f}. But Ridge wins on RMSE. This is Bayes decision theory from the course. Absolute loss rewards the conditional median, and squared loss rewards the conditional mean. Ridge is fitted with squared loss, so it gains on spikes and loses a little on calm hours."

**Slide 4, 2:05–2:50 (H1 findings, 2 pts).**
"For H1 we pick six forecast origins. At each one, both protocols choose from the same 23 candidates. Both choices are then refit and scored on the identical next 28 days. The choices differed in {n['disagree']} of {n['runs']} runs. Chronological validation looked more optimistic: its validation error was {n['gapC']:+.2f} below its future error, against {n['gapR']:+.2f} for random weeks. Yet on the common future, the two choices scored almost the same, {n['futC']:.2f} versus {n['futR']:.2f}. The protocol changes the decision more than the outcome."

**Slide 5, 2:50–3:35 (H2 findings).**
"For H2, short windows hurt. A three-month window gives Ridge {n['r3']:.2f}, against {n['r12']:.2f} with twelve months, and capping every window at the same size keeps that pattern. So it isn't only about data quantity. The three-month window covers October to December and is much more polluted than the evaluation period, but we can't isolate the cause. We then matched one-year samples exactly on station, month and time of day. Newer data helped Ridge by {abs(n['b2_ridge']):.2f} but not k-NN. Pollutant levels also changed between those years, so we don't call this causal."

**Slide 6, 3:35–4:25 (unexpected result and the locked test).**
"k-NN was far behind, so we diagnosed it, using development data only and after the freeze. If k-NN predicts the hourly change instead of the level, its error drops from {n['knn_level']:.2f} to {n['knn_change']:.2f}. It still doesn't beat persistence. The role of dimensionality is mixed: distances spread out with fewer inputs, but the error doesn't always follow. On the locked test, the frozen Ridge model was the only one to beat persistence: {n['t_ridge']:.2f} versus {n['t_pers']:.2f}. Its block-bootstrap interval, {n['t_lo']:+.2f} to {n['t_hi']:+.2f}, excludes zero."

**Slide 7, 4:25–5:00 (clarity and significance).**
"Three takeaways. First, the validation protocol is part of model selection. Second, apparent recency effects need size and composition controls. Third, at a one-hour horizon, persistence is a strong baseline, and gains come from polluted, fast-changing hours. Our limits: one city, one horizon, and correlational evidence about distribution shift. Thank you."
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    root = Path(cfg["_root"])
    n = numbers(cfg)
    deck = "".join(f"<section class='slide'>{s}</section>" for s in slides(cfg, n))
    h = root / "docs" / "video_slides.html"
    h.write_text(f"<!doctype html><html><head><meta charset='utf-8'><title>AirDrift slides</title><style>{CSS}</style>"
                 f"</head><body>{deck}</body></html>", encoding="utf-8")
    (root / "docs" / "video_script.md").write_text(script(n), encoding="utf-8")
    exe = browser()
    deliv = root / "deliverables"
    deliv.mkdir(exist_ok=True)
    if exe:
        subprocess.run([exe, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={deliv / SLIDES_NAME}", h.resolve().as_uri()],
                       check=False, capture_output=True, timeout=180)
    log.info("slides: %s ; script: docs/video_script.md", deliv / SLIDES_NAME)
    return 0


if __name__ == "__main__":
    sys.exit(main())
