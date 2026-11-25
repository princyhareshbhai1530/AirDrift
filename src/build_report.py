"""Assemble the final report: docs/final_report.html and docs/final_report.pdf.

Sources: docs/methods_draft.md (rendered by src.reporting), docs/results_draft.md (src.results_writer),
static framing text below, figures from results/REAL_UCI/figures/. The abstract's numbers are
computed from result files here. The PDF is printed with a locally installed Edge/Chrome in
headless mode (no extra Python dependency).
    python -m src.build_report
"""
from __future__ import annotations

import argparse
import base64
import html
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

from .utils import load_config, log, read_json, results_dir, setup_logging

# DS8002 required filenames (same member order everywhere: Patel, then Katepalli)
REPORT_NAME = "DS8002_project_report_Patel_Katepalli.pdf"
TITLE = "AirDrift: When Do Historical Validation Choices Mislead Us About Future One-Hour PM2.5 Forecast Performance?"
AUTHORS = "Princy Patel · Katepalli Lakshmi Vagdevi"
COURSE = "DS8002 Machine Learning: Focused ML Investigation, Toronto Metropolitan University, Fall 2026"

INTRO = """
## 1. Introduction

Model evaluation for forecasting is usually reported as one accuracy number from one validation design. Two choices behind that number are rarely examined:
1. how the validation data are drawn (randomly chosen historical blocks versus the most recent block);
2. how much history, and how recent, the model is trained on.

AirDrift studies both for classical models predicting PM2.5 one hour ahead at 12 Beijing monitoring stations. The emphasis is on whether evaluation decisions are trustworthy, not on accuracy.

**H1 (validation protocol).** Do blocked-random (R) and chronological (C) validation choose different models or hyperparameters, and how do those choices score on the *same* subsequent future period?

**H2 (training-history recency).** Do 3-, 6-, 12-month and full training windows differ (B1)? Does any recency advantage remain once sample size and station, month and time-of-day composition are held fixed (B2)?

We compare four deliberately different methods: persistence, Ridge regression, a decision tree and distance-weighted k-NN. We report negative findings as carefully as positive ones.
"""

RELATED = """
## 2. Data and related work

**Data.** UCI Beijing Multi-Site Air Quality (dataset 501; Chen 2017), hourly pollutant and weather readings from 12 stations, March 2013–February 2017. The data were first described by Zhang et al. (2017), who also discuss policy-related air-quality changes over the period. Provenance, audit and exclusions are given in Section 3.

**Validation for time-ordered data.** For autoregressive settings, Bergmeir and Benítez (2012) and Bergmeir, Hyndman and Koo (2018) show that standard (blocked) cross-validation can be valid when the residuals are uncorrelated. Out-of-sample evaluation that respects time order is the forecasting norm (Tashman 2000). Cerqueira, Torgo and Mozetič (2020) compare performance-estimation methods empirically and find that the best choice depends on whether the series is stationary. Purging observations near split boundaries to avoid overlap leakage follows López de Prado (2018). Our H1 differs from these estimate-accuracy studies: it scores the *decisions* made under each protocol on identical future blocks.

**Distribution shift.** Changes in the data-generating process over time (concept drift; Gama et al. 2014) motivate H2. Following the roadmap, we treat shift diagnostics as correlational evidence.

**Uncertainty.** Station-hours at the same clock time are dependent, so we use a calendar-block bootstrap in the spirit of the moving-block bootstrap (Künsch 1989), keeping all stations of a block together.

**Methods.** Ridge regression (Hoerl and Kennard 1970), regression trees (Breiman et al. 1984) and nearest-neighbour regression (Cover and Hart 1967), implemented in scikit-learn (Pedregosa et al. 2011).
"""

REFERENCES = """
## References

- Bergmeir, C., & Benítez, J. M. (2012). On the use of cross-validation for time series predictor evaluation. *Information Sciences*, 191, 192–213.
- Bergmeir, C., Hyndman, R. J., & Koo, B. (2018). A note on the validity of cross-validation for evaluating autoregressive time series prediction. *Computational Statistics & Data Analysis*, 120, 70–83.
- Breiman, L., Friedman, J., Olshen, R., & Stone, C. (1984). *Classification and Regression Trees*. Wadsworth.
- Cerqueira, V., Torgo, L., & Mozetič, I. (2020). Evaluating time series forecasting models: An empirical study on performance estimation methods. *Machine Learning*, 109, 1997–2028.
- Chen, S. (2017). Beijing Multi-Site Air Quality [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5RK5G
- Cover, T., & Hart, P. (1967). Nearest neighbor pattern classification. *IEEE Transactions on Information Theory*, 13(1), 21–27.
- Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014). A survey on concept drift adaptation. *ACM Computing Surveys*, 46(4), 44.
- Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics*, 12(1), 55–67.
- Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *The Annals of Statistics*, 17(3), 1217–1241.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
- Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: An analysis and review. *International Journal of Forecasting*, 16(4), 437–450.
- Zhang, S., Guo, B., Dong, A., He, J., Xu, Z., & Chen, S. X. (2017). Cautionary tales on air-quality improvement in Beijing. *Proceedings of the Royal Society A*, 473(2205), 20170457.
"""

FIGURES = [
    ("shift_pm25_monthly.png", "Monthly PM2.5, March 2013–June 2016 (locked test not shown). Source: `src/distribution_shift.py`."),
    ("e1_model_comparison_primary.png", "Matched four-model comparison, primary setting (inner validation; mean ± SD over seeds)."),
    ("h1_timeline.png", "H1 design: nested origins, R and C validation weeks and common future blocks."),
    ("h1_validation_vs_future.png", "H1: validation MAE of each selection versus its MAE on the common future block."),
    ("h1_selection_frequency.png", "H1: overall selection frequency by protocol."),
    ("h2_b1_windows.png", "H2-B1: training-window length versus final-validation MAE (natural and capped)."),
    ("h2_b2_paired_differences.png", "H2-B2: paired error differences between matched one-year samples."),
    ("learning_curves.png", "Learning curves with fixed hyperparameters."),
    ("diag_error_vs_delta.png", "Error versus the actual one-hour change in PM2.5."),
    ("diag_tree_complexity.png", "Decision tree: training versus validation MAE by complexity."),
    ("final_test_mae.png", "Locked test (Jul 2016 to Feb 2017): MAE of the frozen models, single run."),
]


def abstract(cfg) -> str:
    out = results_dir(cfg)
    try:
        c = pd.read_csv(out / "model_comparison_primary.csv").set_index("model")
        s = pd.read_csv(out / "h1_selections.csv")
        n = int((s.protocol == "R").sum())
        dis = n - int(s[s.protocol == "R"].protocols_agree.sum())
        gap = s.groupby("protocol").optimism_gap.mean()
        p = pd.read_csv(out / "h2_b2_paired.csv").groupby(["comparison", "model"]).paired_diff_mean.mean()
    except FileNotFoundError as exc:
        return f"[PENDING: {exc.filename}]"
    test = ""
    if (out / "final_test_metrics.csv").exists():
        m = pd.read_csv(out / "final_test_metrics.csv")
        a = m[m.subgroup == "all"].set_index("model")["mae"]
        test = (" On the locked test (Jul 2016–Feb 2017, one frozen run, 12-month training window), MAE was "
                + ", ".join(f"{k} {v:.2f}" for k, v in a.items())
                + "; only Ridge improved on persistence.")
    else:
        test = " The locked test (Jul 2016–Feb 2017) has not been run; its result is pending the freeze sign-off."
    return (f"We ask when historical validation choices mislead us about the future performance of classical models "
            f"for one-hour-ahead PM2.5 forecasting on 12 Beijing stations. In a matched development comparison, no learned model "
            f"beat persistence on MAE: persistence scored {c.loc['persistence','mae_mean']:.2f}, Ridge "
            f"{c.loc['ridge','mae_mean']:.2f}, the decision tree {c.loc['tree','mae_mean']:.2f} and k-NN "
            f"{c.loc['knn','mae_mean']:.2f} µg/m³. Ridge did, however, have lower RMSE. Blocked-random and "
            f"chronological validation selected different configurations in {dis} of {n} origin × seed runs. "
            f"Chronological validation underestimated future error more (mean optimism gap {gap['C']:+.2f} vs "
            f"{gap['R']:+.2f} µg/m³), yet the selections made under the two protocols scored similarly on the "
            f"identical future blocks. Short training windows hurt Ridge and k-NN, a pattern consistent with "
            f"seasonal-composition and pollution-level differences rather than data age alone. In samples matched on "
            f"station, month and time of day, the newer year changed the paired error by "
            f"{p[('newer - older','ridge')]:+.2f} (Ridge), {p[('newer - older','tree')]:+.2f} (tree) and "
            f"{p[('newer - older','knn')]:+.2f} (k-NN) µg/m³, while between-year pollution differences remain."
            + test)


def findings(cfg) -> str:
    """Summary of main findings for the introduction; every number read from result files."""
    out = results_dir(cfg)
    try:
        c = pd.read_csv(out / "model_comparison_primary.csv").set_index("model")
        s = pd.read_csv(out / "h1_selections.csv")
        rr = s[s.protocol == "R"]
        gap = s.groupby("protocol").optimism_gap.mean()
        fut = s.groupby("protocol").future_MAE.mean()
        ex = pd.read_csv(out / "exploratory_residual_target.csv").groupby(["model", "target"]).mae.mean()
        t = pd.read_csv(out / "final_test_metrics.csv")
        t = t[t.subgroup == "all"].set_index("model")["mae"]
        p = pd.read_csv(out / "h2_b2_paired.csv").groupby(["comparison", "model"]).paired_diff_mean.mean()
    except FileNotFoundError as exc:
        return f"[PENDING: {exc.filename}]"
    return f"""
**Main findings.**
1. *Persistence is a strong baseline.* In the matched development comparison, no learned model beat it on MAE (persistence {c.loc['persistence','mae_mean']:.2f}, Ridge {c.loc['ridge','mae_mean']:.2f} µg/m³). On the locked test, only the frozen Ridge model did ({t['ridge']:.2f} vs {t['persistence']:.2f}).
2. *The validation protocol changes the decision more than the outcome.* R and C chose different configurations in {len(rr) - int(rr.protocols_agree.sum())} of {len(rr)} runs. Chronological validation was more optimistic (gap {gap['C']:+.2f} vs {gap['R']:+.2f}), yet its selections scored about the same on the common future blocks ({fut['C']:.2f} vs {fut['R']:.2f}).
3. *"Recency" is entangled with composition.* Short windows do worse even at equal size; season and pollution mix are plausible reasons that the design does not isolate. In samples matched on station, month and hour, newer data helped Ridge ({p[('newer - older','ridge')]:+.2f}) but not k-NN ({p[('newer - older','knn')]:+.2f}).
4. *k-NN's failure is largely tied to its target.* Predicting the hourly change instead cuts its MAE from {ex[('knn','level')]:.2f} to {ex[('knn','change')]:.2f} (post-test exploratory check on development data; still above persistence). The evidence on dimensionality is mixed.
"""


def contribution() -> str:
    return """
## Contribution statement

**Princy Patel (implementation lead).**
- **Data and models:** the data pipeline and Gate E0 audit; exact-timestamp targets and lags; the leakage tests; the model pipelines and tuning.
- **Experiments and analysis:** the implementation of the H1 and H2 experiments; learning curves and model diagnostics; the calendar-block bootstrap and subgroup analysis.
- **Final test and reproducibility:** the freeze and locked-test runner; the reproducibility package.
- **Report:** the Methods, Results, Discussion and assembly of this report.

**Katepalli Lakshmi Vagdevi (scientific lead).**
- the data dictionary and leakage checklist;
- the model-assumption and fair-comparison audit;
- the H1 and H2 experiment specifications, with a feasibility answer key;
- the persistence error-pattern and distribution-shift analyses (`docs/vagdevi/`, `src/persistence_analysis.py`, `src/distribution_shift.py`, `src/spec_check.py`).

After 18 November 2026, Princy completed the remaining analysis and writing. Parts of the code and text were drafted with an AI coding assistant (Claude, Anthropic), and Princy reviewed them. Every number in this report is generated by code from `results/REAL_UCI/`.
"""


def strip_numbered_title(md: str, drop_first_heading=True) -> str:
    md = re.sub(r"<!--.*?-->", "", md, flags=re.S)
    if drop_first_heading:
        md = re.sub(r"^# .*\n", "", md.lstrip(), count=1)
    return md


def methods_block(root: Path) -> str:
    m = strip_numbered_title((root / "docs" / "methods_draft.md").read_text(encoding="utf-8"))
    m = re.sub(r"^> .*\n", "", m, flags=re.M)
    body, _, appendix = m.partition("## Code appendix")
    body = re.sub(r"^## (\d+)\. ", lambda g: f"### 3.{g.group(1)} ", body, flags=re.M)
    return "## 3. Methods and experimental design\n" + body, "## Appendix A. Code appendix" + appendix


def results_block(root: Path) -> str:
    r = strip_numbered_title((root / "docs" / "results_draft.md").read_text(encoding="utf-8"))
    head, _, rest = r.partition("## Discussion")
    disc, _, lim = rest.partition("## Limitations")
    head = re.sub(r"^## ", "### ", head, flags=re.M)
    return ("## 4. Results\n" + head + "\n## 5. Discussion\n" + disc +
            "\n## 6. Conclusion and limitations\n"
            "AirDrift finds that the validation protocol can change the chosen configuration at a one-hour horizon, "
            "but in this data the decisions made under the two protocols scored similarly on the identical future "
            "periods. We also find that apparent recency effects are entangled with the seasonal composition and "
            "pollution level of the training period. Persistence remains a strong baseline. During development and "
            "validation no classical model beat it on MAE, and on the locked test only the frozen Ridge model did, "
            "by a small margin concentrated in polluted hours (Section 4).\n\n**Limitations.**\n" + lim)


# ------------------------------------------------------------------ markdown -> html (minimal)
def inline(t: str) -> str:
    t = html.escape(t, quote=False)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"(?<![*\w])\*([^*\n]+)\*(?![*\w])", r"<em>\1</em>", t)
    t = re.sub(r"(https?://[^\s<)]+)", r'<a href="\1">\1</a>', t)
    return t


def md_to_html(md: str) -> str:
    out, para, lst, table = [], [], [], []

    def flush():
        if para:
            out.append("<p>" + inline(" ".join(para)) + "</p>")
            para.clear()
        if lst:
            out.append("<ul>" + "".join(f"<li>{inline(x)}</li>" for x in lst) + "</ul>")
            lst.clear()
        if table:
            rows = [r for r in table if not re.match(r"^\|\s*:?-{2,}", r)]
            cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
            h = "".join(f"<th>{inline(c)}</th>" for c in cells[0])
            b = "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in cells[1:])
            out.append(f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>")
            table.clear()
    for line in md.splitlines():
        s = line.rstrip()
        if not s.strip() or s.strip() == "---":
            flush()
            continue
        m = re.match(r"^(#{1,4}) (.*)", s)
        if m:
            flush()
            lvl = len(m.group(1))
            out.append(f"<h{lvl}>{inline(m.group(2))}</h{lvl}>")
        elif s.lstrip().startswith("|"):
            if para or lst:
                flush()
            table.append(s.strip())
        elif re.match(r"^\s*([-*]|\d+\.) ", s):
            if para or table:
                flush()
            lst.append(re.sub(r"^\s*([-*]|\d+\.) ", "", s))
        elif lst and s.startswith("  "):
            lst[-1] += " " + s.strip()
        else:
            if lst or table:
                flush()
            para.append(s.strip())
    flush()
    return "\n".join(out)


CSS = """
@page { size: Letter; margin: 18mm 17mm; }
body { font-family: Georgia, 'Times New Roman', serif; font-size: 10.5pt; line-height: 1.42; color: #111; background: #fff; }
h1 { font-size: 17pt; margin: 0 0 4pt; line-height: 1.2; }
h2 { font-size: 13pt; margin: 16pt 0 6pt; border-bottom: 1px solid #ccc; padding-bottom: 2pt; }
h3 { font-size: 11pt; margin: 11pt 0 4pt; }
p, li { text-align: justify; }
code { font-family: Consolas, monospace; font-size: 8.8pt; background: #f3f3f1; padding: 0 2px; }
table { border-collapse: collapse; margin: 6pt 0; font-size: 9pt; width: 100%; }
th, td { border: 1px solid #bbb; padding: 3px 5px; vertical-align: top; }
th { background: #f0efea; }
.meta { color: #444; font-size: 10pt; margin-bottom: 10pt; }
.abstract { border-left: 3px solid #2a78d6; padding: 4pt 10pt; background: #f7f9fc; margin: 8pt 0 12pt; }
figure { margin: 8pt 0; page-break-inside: avoid; text-align: center; }
figure img { max-width: 100%; max-height: 82mm; }
figcaption { font-size: 9pt; color: #333; margin-top: 3pt; }
"""


def figures_html(cfg) -> str:
    fig_dir = results_dir(cfg) / "figures"
    parts = ["<h2>Figures</h2>"]
    for i, (name, cap) in enumerate([f for f in FIGURES if (fig_dir / f[0]).exists()], 1):
        b64 = base64.b64encode((fig_dir / name).read_bytes()).decode()
        parts.append(f'<figure><img src="data:image/png;base64,{b64}" alt="{html.escape(name)}">'
                     f"<figcaption><strong>Figure {i}.</strong> {inline(cap)}</figcaption></figure>")
    return "\n".join(parts)


def browser() -> str | None:
    for c in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe"):
        if Path(c).exists():
            return c
    return shutil.which("msedge") or shutil.which("google-chrome") or shutil.which("chromium")


def build(cfg) -> tuple[Path, Path | None]:
    root = Path(cfg["_root"])
    methods, appendix = methods_block(root)
    md = "\n".join([INTRO, findings(cfg), RELATED, methods, results_block(root), contribution(), REFERENCES, appendix])
    body = md_to_html(md)
    doc = (f"<!doctype html><html><head><meta charset='utf-8'><title>AirDrift report</title><style>{CSS}</style>"
           f"</head><body><h1>{html.escape(TITLE)}</h1><div class='meta'>{AUTHORS}<br>{COURSE}</div>"
           f"<div class='abstract'><strong>Abstract.</strong> {inline(abstract(cfg))}</div>{body}"
           f"{figures_html(cfg)}</body></html>")
    out_html = root / "docs" / "final_report.html"
    out_html.write_text(doc, encoding="utf-8")
    exe = browser()
    out_pdf = root / "docs" / "final_report.pdf"
    if exe:
        subprocess.run([exe, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={out_pdf}", out_html.resolve().as_uri()],
                       check=False, capture_output=True, timeout=180)
    if out_pdf.exists():
        deliv = root / "deliverables"
        deliv.mkdir(exist_ok=True)
        shutil.copyfile(out_pdf, deliv / REPORT_NAME)
    return out_html, out_pdf if out_pdf.exists() else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    h, p = build(cfg)
    log.info("report: %s ; pdf: %s", h, p or "NOT built (no Edge/Chrome found)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
