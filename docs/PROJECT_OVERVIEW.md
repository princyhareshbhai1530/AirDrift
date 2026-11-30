# AirDrift: complete project overview

A study guide to the whole project: what was built, how it fits together, what it found, how it was done, and every major decision. All figures come from `results/REAL_UCI/` as of commit `9857d4e` (26 November 2026).

## 1. The project in brief

**Research question.** When do historical validation choices mislead us about the future performance of classical machine-learning models for one-hour-ahead PM2.5 forecasting?

**Course and team.** DS8002 Machine Learning, Focused ML Investigation (Option 3), Toronto Metropolitan University. Princy Patel was the implementation lead; Katepalli Lakshmi Vagdevi was the scientific lead.

**Data.** UCI Beijing Multi-Site Air Quality (dataset 501): hourly pollutant and weather readings from 12 stations, 1 March 2013 to 28 February 2017, 420,768 station-hours.

**Task.** For station *s* at forecast hour *t*, predict PM2.5 at exactly *t*+1 hour (regression, µg/m³).

**Models.** Four deliberately different course methods:
- persistence (the forecast is the current reading), the baseline;
- Ridge regression (regularized linear model);
- decision tree (nonlinear thresholds);
- k-nearest neighbours (nonparametric, distance-based).

**Two hypotheses.**
- **H1, validation protocol:** do blocked-random-week (R) and chronological (C) validation choose different models, and how do those choices score on the *same* future period?
- **H2, training recency:** do 3-, 6-, 12-month and full training windows differ (B1), and does a recency effect survive when sample size, station, month and time of day are matched (B2)?

**Partitions (by target time).** Development Mar 2013–Dec 2015; final validation Jan–Jun 2016; locked test Jul 2016–Feb 2017, opened exactly once.

## 2. Architecture

The project is a configuration-driven Python pipeline with a hard boundary around the locked test. Every number in every document is produced by code and saved to `results/REAL_UCI/`.

| Layer | Files | Role |
|---|---|---|
| Configuration | `configs/default.yaml` | Every design value: periods, purge, grids, seeds, budgets, sample sizes |
| Data | `data_download.py`, `data_audit.py` | Download with SHA-256 provenance; structural audit |
| Features | `features.py` | Hourly grid, exact-timestamp targets and lags, usable-row rule, partitions |
| Splits | `splits.py` | Purge rules, chronological split, protocols R and C, station-balanced sampling |
| Models | `models.py` | Four scikit-learn pipelines, per-station imputer, tie-break rule |
| Experiments | `tuning.py`, `experiments_h1.py`, `experiments_h2.py` | Matched comparison, H1, H2 |
| Analysis | `learning_curves.py`, `diagnostics.py`, `exploratory.py`, `bootstrap.py`, `subgroups.py`, `persistence_analysis.py`, `distribution_shift.py`, `spec_check.py` | Diagnostics, uncertainty, Vagdevi's analyses |
| Locked test | `locked_test_guard.py`, `final_test.py` | Guard, freeze proposal, run-once runner |
| Reporting | `figures.py`, `reporting.py`, `results_writer.py`, `build_report.py`, `build_slides.py` | Figures, tables, Methods, Results, report PDF, video slides |
| Orchestration | `run_all.py`, `scripts/clean_reproduce.sh` | One command; clean-environment check; code ZIP |
| Dashboard | `export_dashboard.py`, `dashboard/` | Presentation page (Svelte), fed by exported JSON |
| Tests | `tests/` (9 files) | Leakage, timing, splits, pipelines, guard, cross-checks, export |

**Design principles.**
- **Configuration, not code, holds the design.** Changing a value and rerunning regenerates everything downstream.
- **One data path.** Every script reads raw data through one guarded loader, which drops test-period rows unless the guard passes.
- **Generated documents.** Methods, Results, the report, slides and the dashboard are built from result files, so no number is typed by hand.
- **Determinism.** Fixed seeds (0–4), with any other random choice derived from a SHA-256 of its purpose, so reruns give identical results.

## 3. The pipeline

`python -m src.run_all` runs 15 steps in order and stops at the first failure. Times are from the last clean run on Princy's laptop.

| Step | What it does | Main outputs | Time |
|---|---|---|---|
| download | Fetches the UCI archive, extracts nested zips, hashes every file | `data_provenance.json` | 11 s |
| audit | Checks schema, stations, date range, duplicates, gaps, missingness | `data_audit.json`, `missingness_by_station.csv` | 2 s |
| features | Builds the example table and exclusion log | `exclusion_summary.csv` | 4 s |
| tests | Runs pytest; the pipeline stops if any test fails | console | 8 s |
| analysis | Vagdevi's persistence, shift and spec-check analyses | `persistence_by_*.csv`, `shift_*.csv`, `spec_check_*.csv` | 6 s |
| tuning | Matched four-model comparison and grid search | `tuning_log.csv`, `model_comparison_*.csv`, `selected_params.json` | 2.3 min |
| h1 | Validation-protocol experiment | `h1_selections.csv`, `h1_candidates.csv`, `h1_purge_log.csv` | 8.6 min |
| h2 | Window (B1) and matched-recency (B2) experiments | `h2_b1_windows.csv`, `h2_b2_*.csv`, `h2_balance.csv` | 1 min |
| curves | Learning curves for Ridge and the tree | `learning_curves.csv` | 12 s |
| diagnostics | Spike errors, Ridge coefficients, tree complexity, k-NN distances | `diag_*.csv` | 10 s |
| sensitivity | H1 and H2 rerun under strict latency | `*_strict_latency.csv` | 10 min |
| exploratory | Post-test diagnosis of k-NN, development data only | `exploratory_*.csv` | 42 s |
| uncertainty | Block bootstrap and subgroup errors | `bootstrap_paired.csv`, `subgroup_errors.csv` | 5 s |
| report | Tables, Methods, Results, report PDF, slides | `docs/`, `deliverables/` | 8 s |
| zip | Builds the code ZIP | `deliverables/DS8002_project_code_Patel_Katepalli.zip` | 1 s |

The locked test is not a step. It runs only through `python -m src.final_test --final-test`, and only once.

## 4. Data and features

**Provenance.** The official archive is hashed on download. It also contained three unrelated files (two 2018 stock-price CSVs and a photo); these are recorded and never read.

**Audit.** 12 station files with 35,064 rows each, 420,768 in total, matching the published count. There were no duplicate station-hours and no missing hours on the grid: every gap is a missing value, not a missing row. Missingness is profiled on pre-test rows only.

**Examples by exact timestamp joins.** Each candidate example is one station at one hour on a complete grid. The target and every lag come from merges on (station, timestamp), never from shifting rows. So if 15:00 is missing, the 14:00 example has no target rather than silently borrowing 16:00's value; a test checks this case.

**Usable rows (Vagdevi's rule).** A row is usable only if PM2.5 is observed at *t*+1, *t*, *t*−1, *t*−3 and *t*−24. Targets and PM2.5 inputs are never imputed.

| Step (primary setting) | Rows dropped | Rows left |
|---|---|---|
| Candidate origins before the locked test | | 350,772 |
| No PM2.5 at *t*+1 | 7,291 | 343,481 |
| No PM2.5 at *t* | 2,332 | 341,149 |
| A PM2.5 lag missing | 10,370 | 330,779 |
| Development / final validation | | 281,907 / 48,872 |

**Predictors.** Current PM2.5, PM10, SO₂, NO₂, CO, O₃, temperature, pressure, dew point, rain and wind speed; PM2.5 at *t*−1, *t*−3 and *t*−24; wind direction as sine and cosine of its angle; sine and cosine of hour of day and day of year; a one-hot station identifier.

**Strict-latency setting.** A sensitivity version in which every measurement is one hour older (*t*−1, lags at *t*−2, *t*−4, *t*−25), with persistence becoming PM2.5(*t*−1). It is never ranked together with the primary setting.

**Purge.** An example with target *T* uses raw readings from *T*−25 h to *T*. So training rows with targets in the 25 hours before an evaluation block are dropped, and, for blocks held out inside history, also the 25 hours after. The purge applies to all stations at the same calendar times.

## 5. Methods

All learned models are scikit-learn pipelines fitted on training rows only:
1. a per-station median imputer (falling back to the all-station median) for co-pollutants and weather;
2. standard scaling of numeric inputs for Ridge and k-NN;
3. one-hot encoding of the station;
4. the model.

| Model | How it predicts | Main assumption | Grid |
|---|---|---|---|
| Persistence | Copies PM2.5(*t*) | Pollution changes slowly | none |
| Ridge | Weighted sum with an L2 penalty | Linear, additive effects | α ∈ {0.01, 0.1, 1, 10, 100} |
| Decision tree | Axis-aligned splits, leaf mean | Piecewise-constant structure | depth {6, 12, 18} × leaf {20, 40, 80} |
| k-NN | Average of the k nearest training rows | Similar inputs, similar outcomes; scaling matters | k {5, 10, 25, 50} × uniform or distance weights |

**Fair comparison (Gate E1).** Inner development split: train on targets Mar 2013–Jun 2015, validate on Jul–Dec 2015, with the purge between. Each of 5 seeds draws 28,000 station-balanced training rows, shared by every model; all models are scored on one common 10,000-row evaluation subset. Selection is the lowest mean MAE across seeds, and exact ties go to the simpler setting. Every candidate, score and runtime is logged.

**Selected settings (primary).** Ridge α = 0.01; tree depth 6, leaf 20; k-NN k = 10 with distance weighting.

## 6. Experiments

**H1, validation protocol** (Vagdevi's specification). Six quarterly forecast origins (1 Jul 2014 – 1 Oct 2015) × 5 seeds = 30 runs.
- **Protocol R** holds out 4 random complete Monday–Sunday weeks before the origin, purging 25 h around each; training may come after a validation week.
- **Protocol C** holds out the latest 4 complete weeks; all training precedes them.
- Both use 28,000 station-balanced training rows and the same number of validation rows, and choose from the same 23 candidates.
- Every candidate is then refit on one common sample of all pre-origin data and scored on the same 28-day future block, so each protocol's choice can be compared with the others on identical rows.
- The split sizes and weeks matched Vagdevi's feasibility answer key in all 36 settings.

**H2, B1: training windows.** Windows of 3, 6 and 12 months and full history, all ending 1 January 2016, scored on one fixed set of 20,000 station-balanced Jan–Jun 2016 rows. Two versions: *natural* (every row in the window) and *capped* (22,000 station-balanced rows, 5 seeds), which separates the amount of data from its age.

**H2, B2: matched recency.** Three one-year samples: older (Mar 2013–Feb 2014), middle (Mar 2014–Feb 2015) and newer (2015). Each takes the same number of rows (35) in each of 576 station × month × six-hour cells, so size and composition are identical. Weather and pollution levels are not matched, and their remaining differences are reported.

**Supporting analyses.**
- Learning curves (5k to 110k rows, settings fixed).
- Diagnostics: errors on spike vs stable hours, Ridge coefficient paths, tree train vs validation error, k-NN neighbour distances.
- Strict-latency rerun of H1 and H2.
- Post-test exploratory checks of why k-NN fails (development data only).
- Calendar-block bootstrap of paired error differences (1-, 3- and 7-day blocks, all stations in a block kept together, 2,000 resamples).
- Subgroup errors by station, season, pollution level and size of the recent change.

## 7. The locked test

- **Guard.** `locked_test_guard.py` refuses to load test-period rows unless `configs/experiment_freeze.json` exists, lists both "Princy" and "Vagdevi" in `signed_off_by`, and the command includes `--final-test`.
- **Freeze.** It records features, splits, purge, grids, chosen settings, the training window, seeds, metrics, subgroups, bootstrap settings, the code commit and the config's SHA-256. The runner refuses if the config changed after the freeze.
- **What was frozen.** All four models with their tuned settings, trained on the 12 months before the test (Jul 2015–Jun 2016, 98,061 rows).
- **Run once.** Princy ran it on 23 November 2026, scoring 65,915 test rows. A second run is refused without a logged override.

## 8. Main results

**Matched comparison (inner validation, mean of 5 seeds).**

| Model | MAE | RMSE |
|---|---|---|
| Persistence | 10.20 | 19.75 |
| Ridge | 10.41 | 19.00 |
| Decision tree | 10.95 | 20.91 |
| k-NN | 16.16 | 27.26 |

No learned model beats persistence on MAE, while Ridge has the lowest RMSE.

**H1.** The protocols chose different configurations in 18 of 30 runs. Chronological validation looked more optimistic: future MAE exceeded validation MAE by 1.65 on average under C, versus −0.38 under R. Yet the choices scored almost the same on the common future blocks (mean future MAE 10.26 for C, 10.32 for R).

**H2, B1 (natural windows, final validation; persistence 9.46).**

| Model | 3 months | 6 months | 12 months | Full |
|---|---|---|---|---|
| Ridge | 10.88 | 9.87 | 9.40 | 9.50 |
| Decision tree | 9.91 | 9.64 | 9.59 | 9.62 |
| k-NN | 25.79 | 20.79 | 14.44 | 13.29 |

Short windows do worse even at equal size, so data amount alone does not explain it.

**H2, B2 (paired MAE difference, mean of 5 seeds; negative means the more recent sample is better).** Newer − older: Ridge −0.53, tree −0.06, k-NN +0.27. Middle − older: Ridge −0.38, tree −0.05, k-NN −0.33.

**Locked test (Jul 2016–Feb 2017).**

| Model | MAE | RMSE | MAE vs persistence, 95% interval |
|---|---|---|---|
| Persistence | 10.49 | 20.70 | |
| Ridge | 10.12 | 19.44 | −0.37 [−0.59, −0.15] |
| Decision tree | 10.70 | 20.57 | +0.21 [+0.10, +0.34] |
| k-NN | 15.70 | 25.62 | +5.21 [+4.71, +5.71] |

Only the frozen Ridge model beats persistence on the test, and its advantage comes from polluted hours.

**Why k-NN fails (post-test, development data).** When k-NN predicts the hourly change instead of the level, its MAE falls from 16.16 to 10.49, still above persistence. Ridge is unchanged by this (10.41 either way), as theory predicts; the tree improves from 10.95 to 10.25. The evidence on dimensionality is mixed.

**Strict latency.** The H1 disagreement, C's higher optimism, Ridge's and k-NN's best windows and the B2 direction all hold; the tree's best window changes.

## 9. Testing and reproducibility

- **61 tests** (60 pass, 1 is skipped by design now that the freeze is signed). They cover exact target and lag timing, the missing-hour case, station consistency, purge overlap, training-only preprocessing statistics, station-balanced sampling, the tie-break, B2 cell matching, the guard, the freeze runner, cross-checks against Vagdevi's outputs, the dashboard export, and a check that the dashboard has no hand-typed result numbers.
- **Clean reproduction.** `scripts/clean_reproduce.sh` builds a fresh environment, installs pinned packages, runs everything and checks the outputs. On its last run all 72 compared result files were identical apart from run IDs and runtimes. This was on one computer; the locked test itself cannot be rerun.
- **Code ZIP.** Code, configs, tests, docs, summary results, the one-time test predictions and the dashboard source. No raw data, environment or regenerable prediction files.

## 10. Report, video and dashboard

- **Report** (`deliverables/DS8002_project_report_Patel_Katepalli.pdf`). Assembled by code: the abstract and findings are computed from result files, Methods comes from a template with placeholders, and Results and Discussion are written by `results_writer.py`. Includes 7 tables, 11 figures, references and a contribution statement.
- **Video materials.** A 7-slide deck and a timed script of about 640 words, both generated from result files and mapped to the video rubric.
- **Dashboard** (`dashboard/`). A Svelte 5 + TypeScript + D3 page built into one self-contained HTML file that opens offline.
  - Its hero is a "filter tape": one cell per station-day of PM2.5, with the locked test shown as a sealing band that opens once.
  - Sections cover the data flow and tests, H1, H2, a station explorer, the locked test and reproduction.
  - Every number shows its source file on hover.
  - It has a presentation mode (press P).
  - Its checks: Lighthouse accessibility 97 and performance 91; no automated accessibility violations.

## 11. How it was done

The work was done in Claude Code (an AI coding assistant) under Princy's direction, with Princy making the decisions, running the locked test and reviewing the outputs. Vagdevi's specifications and analyses were merged in.

1. **Foundation (18 Nov).** Repo skeleton, pinned environment, download and audit, features, 27 leakage tests, then the matched comparison and tuning.
2. **First experiments (18 Nov).** H1, H2, learning curves and diagnostics; the freeze template and guarded runner; the reproduction script, README and Methods draft.
3. **Merge with Vagdevi's work (22 Nov).** Her data dictionary, H1/H2 specifications and analyses were adopted. Row rule, imputation, wind encoding, sampling, seeds, tie-break, H1 and H2 were re-implemented to her specifications, and her outputs became cross-check tests.
4. **Completion (23 Nov).** Bootstrap, subgroups, generated Results and Discussion, and the report. Vagdevi approved the freeze through Princy, and Princy ran the locked test once.
5. **Toward full marks (23–24 Nov).** Exploratory k-NN diagnosis, strict-latency sensitivity, results tables, the video slides and script, the required filenames, and correction of several overstated claims.
6. **Dashboard (24 Nov).** Data map, export script, the Svelte page, QA with browser screenshots, accessibility and performance checks.

## 12. Key decisions and why

| Decision | Choice | Why |
|---|---|---|
| Joins vs shifts | Exact (station, timestamp) merges | A row shift silently turns a gap into a two-hour forecast |
| Usable rows | PM2.5 must be observed at *t*+1, *t* and every lag | Vagdevi's rule; no imputed values in the key inputs |
| Imputation | Per-station training median | Stations differ in pollution level |
| Wind direction | Sine and cosine of the angle | Keeps the circular order and fewer dimensions for k-NN |
| Sampling | Station-balanced, same rows for every model | Fair comparison; no station dominates |
| Inner tuning split | Train Mar 2013–Jun 2015, validate Jul–Dec 2015 | Mirrors the Jan–Jun 2016 final-validation design |
| Tie-break | Simpler setting wins exact ties | Vagdevi's rule |
| H1 refit | Every candidate refit on one common sample | Choices are compared on identical rows |
| B1 versions | Natural and capped | Separates data amount from data age |
| B2 design | Cell matching on station × month × six-hour block | Holds size and composition fixed; Vagdevi's design |
| B2 middle sample | No newer − middle contrast | The two periods overlap in Jan–Feb 2015 |
| Locked-test protection | Code guard, signed freeze, config hash, run once | Prevents test-driven tuning |
| Final window | 12 months | Best mean rank on final validation. The rule was written after seeing those results, which the report discloses |
| Uncertainty | Calendar-block bootstrap, all stations together | Station-hours at the same time are dependent |
| Grids | Not extended, despite edge selections | They were part of the predeclared design |
| Report text | Generated from result files | No number can drift from its source |
| Dashboard B1/B2 view | "All rows" vs "Equal size", with B2 separate | B2 has no windows, so a B1→B2 morph would show a comparison never run |

## 13. Things that went wrong and were fixed

- The UCI archive held unrelated files; they are hashed and ignored.
- A Windows encoding error once emptied `reporting.py`; it was restored from git.
- The submission ZIP lacked the one-time test predictions, so its report step crashed; fixed and retested from the ZIP.
- Several claims were overstated and corrected:
  - that the window rule was set in advance;
  - that the H1 match proved independent replication;
  - that every strict-latency conclusion held (the tree's best window changes);
  - a simple curse-of-dimensionality story for k-NN;
  - a hardcoded test count.
- A dashboard test caught hand-typed numbers; they were moved into data and tokens.

## 14. Limitations and open items

**Limitations.**
- One city and a one-hour horizon.
- Distribution-shift evidence is correlational, and B2 is matched but not causal.
- The primary setting assumes current-hour readings arrive in time.
- The exploratory and strict-latency checks were run after the locked test.
- The clean reproduction was verified on one machine.

**Still to do before submission (11 December, 6 PM ET).**
- Vagdevi's reply on the window-rule disclosure and the contribution statement.
- The findings text for the dashboard.
- Checking the references and the AI-use policy.
- Recording the video.
- Uploading the report, code ZIP and video to D2L.
