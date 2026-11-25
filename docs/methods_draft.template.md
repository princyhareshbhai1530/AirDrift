# Methods (draft, Princy; H1/H2 designs and data rules by Vagdevi)

> Design values (grids, seeds, periods, purge) come from `configs/default.yaml`. Every **measured** number is filled in from a file in `results/REAL_UCI/` by `python -m src.reporting`. If a source file has not been produced yet, the number is shown as `[PENDING: file]`. Items still marked TODO(Vagdevi) in the config are flagged in `docs/DECISIONS.md`.

## 1. Data source and provenance

We use the UCI Beijing Multi-Site Air Quality data (repository dataset 501): hourly pollutant and weather readings from 12 monitoring stations, 1 March 2013 to 28 February 2017. `src/data_download.py` downloads the official archive and records its SHA-256 (`{{prov.sha256}}`). It extracts the nested station archive and hashes every file (`data_provenance.json`). The official archive also contains unrelated files ({{prov.extraneous}}). These are recorded but never read.

The audit (`src/data_audit.py`, `data_audit.json`) found {{audit.n_files}} station files and {{audit.total_rows}} station-hour rows, which {{audit.match_published}} the published 420,768. It found {{audit.dups}} duplicate station-hour keys and {{audit.missing_hours}} missing hours on the hourly grid: every gap in this dataset is a missing value, not a missing row. Over the pre-test period ({{audit.rows_pre_test}} rows), PM2.5 is missing in {{audit.pm25_missing_pct}}% of rows; CO has the highest missing rate ({{audit.co_missing_pct}}%). Per-station and per-column rates are in `missingness_by_station.csv`. To keep the locked test closed, missingness is profiled on pre-test rows only. The structural checks read only key columns from the full files.

Station-hour rows are not independent observations. Rows at the same clock time share citywide weather and pollution episodes, and this dependence motivates the calendar-block resampling used for uncertainty (Vagdevi).

## 2. Prediction task, target and lag construction

An example is a station *s* at forecast origin hour *t*. The target is the PM2.5 concentration observed at **exactly** *t*+1 h at the same station (regression, µg/m³). `src/features.py` builds a complete hourly grid per station. It attaches the target and every lagged predictor through exact `(station, timestamp)` merges, never by shifting rows. The source timestamp of every joined value is kept, so automated tests can check that the target sits exactly one hour after the origin and that each lag sits exactly its stated number of hours before it.

Exclusions (`exclusion_summary.csv`, primary setting):
- {{excl.grid}} candidate origins on the grid;
- {{excl.no_target_record}} without a raw record at *t*+1;
- {{excl.target_missing}} whose *t*+1 PM2.5 is missing (targets are never imputed);
- {{excl.pers_missing_primary}} whose current PM2.5(*t*) is missing;
- {{excl.lag_missing_primary}} with any missing PM2.5 lag (*t*−1, *t*−3, *t*−24).

PM2.5 inputs and targets are never imputed (rule from the data dictionary, `docs/vagdevi/data_dictionary.md`). This keeps every model, persistence included, scored on identical rows and leaves {{excl.eligible_primary}} usable pre-test examples. Other missing predictors (co-pollutants, weather, wind) are imputed inside the training-only pipeline (§4). As an independent check, the usable rows and the persistence errors computed from this table exactly match those from Vagdevi's separate implementation, which uses a reindexed hourly grid (`tests/test_vagdevi_crosscheck.py`). On these rows, persistence MAE is {{pers.dev_mae}} µg/m³ in development and {{pers.val_mae}} in final validation (`persistence_by_period.csv`).

**Predictors (primary setting):**
- current PM2.5, PM10, SO₂, NO₂, CO, O₃, TEMP, PRES, DEWP, RAIN and WSPM at *t*;
- PM2.5 at *t*−1, *t*−3 and *t*−24;
- wind direction at *t*, encoded as the sine and cosine of its compass angle (2 columns instead of 16 one-hot columns, which keeps the k-NN distance low-dimensional);
- sine and cosine of hour-of-day and day-of-year at *t*;
- the station identifier (categorical).

## 3. Availability assumption and strict-latency check

The primary setting assumes all end-of-hour-*t* measurements are final before the *t*+1 forecast is issued. This is a design assumption, not a property of the data. The **strict-latency** sensitivity setting moves every measured predictor back one hour: values at *t*−1 and PM2.5 lags at *t*−2, *t*−4 and *t*−25. The target is still *t*+1, and the baseline becomes PM2.5(*t*−1). This setting excludes {{excl.pers_missing_strict}} rows with missing PM2.5(*t*−1) and {{excl.lag_missing_strict}} with a missing lag, leaving {{excl.eligible_strict}} usable examples. The two settings are reported in separate tables and never ranked together.

## 4. Partitions and purge

Partitions are defined by the **target** timestamp:
- development: Mar 2013–Dec 2015 ({{excl.dev_primary}} eligible rows);
- final validation: Jan–Jun 2016 ({{excl.fv_primary}} rows);
- locked test: Jul 2016–Feb 2017 (not opened; §9).

An example with target time *T* uses raw measurements from [*T*−25 h, *T*]. So when an earlier block trains a model evaluated on a later block, training rows with target in [*S*−25 h, *S*) before the evaluation start *S* are purged. When a block is held out inside history, rows in [*E*, *E*+25 h) after its end *E* are purged too. The purge is a calendar-time rule applied to all stations at once. At the development→final-validation boundary it removes {{excl.purge_fv}} rows. At the final-validation→test boundary (used only when the frozen model is trained) it removes {{excl.purge_test}} rows. See `docs/DECISIONS.md` D2, including the one-hour residual overlap under strict latency.

Preprocessing is fitted only on training rows inside each scikit-learn `Pipeline`:
- missing numeric predictors are filled with the **training median of the same station** (with the training median over all stations as the fallback);
- the station identifier is one-hot encoded;
- numeric inputs are standardized for Ridge and k-NN.

Tests check that the fitted per-station medians and the scaler means equal the training-row statistics.

## 5. Models, assumptions and grids

| Model | Formulation | Main assumption | Predeclared grid |
|---|---|---|---|
| Persistence | ŷ(*t*+1) = PM2.5(*t*) (strict: PM2.5(*t*−1)) | next hour resembles the current hour; no training | none |
| Ridge | min ‖y − Xβ‖² + α‖β‖² on standardized inputs | linear, additive effects; shrinkage stabilizes correlated predictors | α ∈ {0.01, 0.1, 1, 10, 100} |
| Decision tree | recursive axis-aligned splits minimizing squared error; leaf mean | piecewise-constant interactions; complexity controls variance | max_depth ∈ {6, 12, 18} × min_samples_leaf ∈ {20, 40, 80} |
| k-NN | average of the *k* nearest training targets (Euclidean, standardized) | similar inputs have similar next-hour PM2.5; relies on scaling | *k* ∈ {5, 10, 25, 50} × {uniform, distance} weights |

**Fairness rules (Gate E1, `src/tuning.py`).** Tuning uses an inner development split: training targets Mar 2013–Jun 2015 ({{tune.inner_train_rows}} rows after purging {{tune.inner_purged}}) and validation targets Jul–Dec 2015 ({{tune.inner_val_rows}} rows). For each of five predeclared seeds (0–4), every candidate trains on the **same** 28,000 station-balanced rows (about 2,333 per station). All candidates are scored on **one** common station-balanced evaluation subset of {{tune.eval_rows}} validation rows, drawn once with a fixed seed. The row identifiers of every sample are saved (`row_ids_tuning_<setting>.csv.gz`). The selection metric is MAE; RMSE and fit/predict runtimes are logged for every candidate (`tuning_log.csv`). Within each family, the selected configuration has the lowest mean validation MAE across seeds. Exact ties go to the simpler setting: larger α; smaller depth, then larger leaf; larger *k*.

| Family | Primary | Strict latency |
|---|---|---|
| Ridge | {{sel.primary.ridge}} | {{sel.strict_latency.ridge}} |
| Tree | {{sel.primary.tree}} | {{sel.strict_latency.tree}} |
| k-NN | {{sel.primary.knn}} | {{sel.strict_latency.knn}} |

Each model's improvement over persistence is computed on the same rows. Mean ± SD across seeds is reported and labelled as sampling variability. Larger Ridge and tree runs on all inner-training rows are in a separate supplementary table and are not mixed into the matched ranking.

## 6. H1: validation protocol (`src/experiments_h1.py`, spec `docs/vagdevi/h1_spec.md`)

H1 uses {{h1.n_origins}} quarterly forecast origins inside development (1 Jul 2014 – 1 Oct 2015) and {{h1.n_seeds}} seeds, giving {{h1.n_runs}} origin × seed runs. At each origin:
- the **history** is the usable rows with target before the origin minus 25 h;
- the **validation weeks** are complete Monday–Sunday weeks of target time before the origin.

Two protocols select from the same 23-candidate pool (persistence plus the three grids):
- **Protocol R** holds out 4 weeks drawn at random with the seed. Its training rows are the rest of the history minus 25 h purges on both sides of each week, so training may come after a validation week.
- **Protocol C** holds out the latest 4 weeks and trains on history before them, minus the purge.

Budgets match across protocols:
- {{h1.train_rows}} station-balanced training rows, with the same seed for both protocols;
- validation on all usable rows of the weeks, subsampled to the smaller of R's and C's counts ({{h1.val_rows_min}}–{{h1.val_rows_max}} rows);
- selection by lowest validation MAE, with exact ties going to the simpler setting.

Every candidate is then refit on **one common** {{h1.train_rows}}-row station-balanced sample of the history and scored on every usable row of the 28-day future block ({{h1.future_rows_min}}–{{h1.future_rows_max}} rows). This gives:
- the future error of each protocol's selection;
- the best possible candidate on that block;
- the regret (future MAE of the selection minus the best future MAE). Regret is a descriptive oracle diagnostic, never used for tuning;
- the optimism gap (future MAE minus validation MAE).

Selections within each family (hyperparameter choice only) are exported separately. So are the season and PM2.5-level mix of the validation and future blocks. Outputs: `h1_selections.csv`, `h1_selections_by_family.csv`, `h1_candidates.csv`, `h1_purge_log.csv`. Before running, the split sizes, validation weeks and purge counts for all 36 origin × protocol × seed settings were checked against Vagdevi's answer key (`spec_check_h1.csv`), and all of them match. The split code was written to follow her specification and script, so this confirms the specification was implemented, not that it was replicated independently.

## 7. H2: training-history recency (`src/experiments_h2.py`, spec `docs/vagdevi/h2_spec.md`)

Both B1 and B2 share one setup:
- training rows have targets before 1 Jan 2016, minus the 25 h purge;
- the evaluation set is one fixed station-balanced set of {{b1.eval_rows}} Jan–Jun 2016 rows (`h2_eval_rows.csv`);
- hyperparameters are fixed to the Step 5 selections;
- seeds are 0–4.

**B1 (practical windows).** The windows cover the last 3, 6 or 12 months, or the full history ({{b1.rows_3m}}, {{b1.rows_6m}}, {{b1.rows_12m}} and {{b1.rows_full}} usable rows). Each window is run twice:
- **natural:** all rows of the window, with all four models;
- **capped:** 22,000 station-balanced rows per window, over 5 seeds.

Comparing the two versions separates the effect of data amount from the effect of data age. Season coverage still changes with window length (`h2_balance.csv`).

**B2 (controlled recency).** We draw one-year samples from three periods: older (Mar 2013–Feb 2014), middle (Mar 2014–Feb 2015) and newer (Jan–Dec 2015). Each sample takes the same number of rows (35, or fewer where a cell is short) in each of the 576 station × target-month × 6-hour-block cells, giving {{b2.rows_per_sample}} rows per sample per seed. Size and composition are therefore identical across samples. Models, hyperparameters and the {{b2.eval_rows}} evaluation rows are also identical. We report paired per-row differences in absolute error for newer − older and middle − older (`h2_b2_paired.csv`). Newer − middle is not reported, because the two periods overlap in Jan–Feb 2015.

Pollution and weather levels differ between years and are **not** removed. The balance tables (`h2_balance.csv`) and the standardized mean differences (`h2_b2_smd.csv`, summarized in `h2_b2_imbalance_note.md`) document them. B2 is therefore not a causal experiment.

## 8. Seeds, repetition and runtime

All randomness comes from fixed seeds:
- the training seeds 0, 1, 2, 3 and 4;
- the evaluation-subset seed;
- deterministic per-purpose seeds derived from (purpose, origin, seed) by SHA-256 (`utils.derived_seed`).

Fit and predict times are logged for every candidate. One command (`python -m src.run_all`) reruns every non-locked step.

## 9. Locked-test protocol

The locked test (Jul 2016–Feb 2017) can only be loaded through `src/final_test.py --final-test`, and only after both team members sign `configs/experiment_freeze.json`. The frozen 12-month training window was chosen from the Jan–Jun 2016 final-validation results by a mean-rank rule written after those results had been seen. The freeze lists:
- features, split and purge rules;
- model grids and the chosen hyperparameters;
- the training-window rule, seeds and metrics;
- subgroup definitions and bootstrap settings;
- sample sizes, the code commit and the config hash.

The runner refuses to run if the config changed after the freeze. It runs once and writes predictions, metrics and `final_test_manifest.json` (timestamp, commit, freeze hash). A second run requires an explicit, logged override. No tuning follows the test.

---

## Code appendix: report element → script → output

| Report element | Script | Output file(s) in `results/REAL_UCI/` |
|---|---|---|
| Data provenance table | `src/data_download.py` | `data_provenance.json` |
| Data audit / missingness | `src/data_audit.py` | `data_audit.json`, `missingness_by_station.csv` |
| Persistence error patterns (Vagdevi) | `src/persistence_analysis.py` | `persistence_by_*.csv` |
| Distribution shift (Vagdevi) | `src/distribution_shift.py` | `shift_summary_stats.csv`, `shift_wasserstein.csv`, `figures/shift_*.png` |
| H1/H2 feasibility answer key (Vagdevi) | `src/spec_check.py` | `spec_check_h1.csv`, `spec_check_h2_b1.csv`, `spec_check_h2_b2_cells.csv` |
| Exclusion table, partition sizes | `src/features.py` | `exclusion_summary.csv`, `feature_table_summary.json` |
| Leakage/timing test evidence | `tests/` (`python -m pytest`) | console output |
| Matched four-model comparison (Table E1) | `src/tuning.py` | `model_comparison_<setting>.csv`, `tuning_log.csv`, `figures/e1_model_comparison_<setting>.png` |
| Supplementary full-size Ridge/tree | `src/tuning.py` | `supplementary_full_size_<setting>.csv` |
| Selected hyperparameters | `src/tuning.py` | `selected_params.json`, `selected_models_metadata.json` |
| H1 timeline figure | `src/experiments_h1.py` → `src/figures.py` | `figures/h1_timeline.png` |
| H1 validation vs common-future MAE | `src/experiments_h1.py` | `h1_selections.csv`, `h1_selections_by_family.csv`, `h1_candidates.csv`, `h1_purge_log.csv`, `figures/h1_validation_vs_future.png` |
| H1 selection frequency | `src/experiments_h1.py` | `figures/h1_selection_frequency.png` |
| H2-B1 windows table/figure | `src/experiments_h2.py --part b1` | `h2_b1_windows.csv`, `h2_eval_rows.csv`, `h2_balance.csv`, `figures/h2_b1_windows.png` |
| H2-B2 controlled recency table/figure | `src/experiments_h2.py --part b2` | `h2_b2_recency.csv`, `h2_b2_paired.csv`, `h2_b2_cells.csv`, `h2_b2_smd.csv`, `h2_balance.csv`, `figures/h2_b2_paired_differences.png` |
| Learning curves | `src/learning_curves.py` | `learning_curves.csv`, `figures/learning_curves.png` |
| Persistence spikes vs stable hours | `src/diagnostics.py` | `diag_error_by_delta.csv`, `diag_spike_vs_stable.csv`, `figures/diag_error_vs_delta.png` |
| Ridge coefficient paths | `src/diagnostics.py` | `diag_ridge_coef_path_alpha.csv`, `diag_ridge_coef_by_window.csv`, `figures/diag_ridge_coef_paths.png` |
| Tree complexity curves | `src/diagnostics.py` | `diag_tree_complexity.csv`, `figures/diag_tree_complexity.png` |
| k-NN distances and k-sensitivity | `src/diagnostics.py` | `diag_knn_distances.csv`, `diag_knn_k_sensitivity.csv`, `figures/diag_knn_distances.png` |
| Per-row predictions (bootstrap/subgroups) | all experiment scripts | `predictions_*.csv.gz` (schema in README) |
| Report tables | `src/reporting.py` | `report_tables.md` |
| Final locked test (after sign-off only) | `src/final_test.py --final-test` | `final_test_metrics.csv`, `predictions_final_test.csv.gz`, `final_test_manifest.json` |
