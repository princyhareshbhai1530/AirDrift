# AirDrift: implementation decisions

This file records where the planning documents (`docs/planning/*.pdf`) were ambiguous, which reading the code uses, and how Princy's implementation was merged with Vagdevi's specifications (`docs/vagdevi/`). Items marked **TODO(Vagdevi)** are still hers to confirm. Every value lives in `configs/default.yaml`. Changing a value and re-running `python -m src.run_all` regenerates every downstream output.

## D0. Scope and sources
- Design sources: the four planning PDFs, plus Vagdevi's `docs/vagdevi/data_dictionary.md`, `h1_spec.md`, `h2_spec.md` and `model_assumptions.md` (from her `8002_AirDrift-main.zip`, 2026-11-18).
- The timeline lists "run final test once" under Princy. The code builds and guards the runner but does **not** execute it. It runs only after both team members sign `configs/experiment_freeze.json`.

## D1. Locked-test protection
- `src/locked_test_guard.py` raises `LockedTestAccessError` unless all three hold:
  - `configs/experiment_freeze.json` exists;
  - its `signed_off_by` contains both `"Princy"` and `"Vagdevi"`;
  - the caller passes `--final-test`.
- The shared raw loader (`features.load_raw`) drops every row at or after 2016-07-01 00:00 unless the guard passes. **All** scripts read data through it, including Vagdevi's ported analyses.
- The data audit checks structure over the full files by reading only the key columns. Missingness is profiled on the pre-test period only.
- Vagdevi's original `missingness_by_period.csv` (kept unchanged in `results/REAL_UCI/reference_vagdevi/`) reports locked-test **missing-value rates**, not measured values. No script in the shared pipeline regenerates it.

## D2. Partitions and purge
- Partitions are assigned by **target** timestamp (t+1), as half-open intervals.
- An example with target T uses raw data from [T−25 h, T]. So training rows with target in [S−25 h, S) before an evaluation block starting at S are purged. For blocks held out inside history (H1 Protocol R), rows in [E, E+25 h) after the block's end E are purged too.
- The purge applies to all stations at the same calendar times, and every use logs its count. Partition boundaries purge the earlier, training-role side.
- Strict latency looks back one hour further (to t−25 h, i.e. T−26 h), so a 25 h purge leaves a one-hour raw overlap at the boundary. The purge stays at 25 h, as in the design. **TODO(Vagdevi): confirm.**

## D3. Usable examples, targets and missing predictors (MERGED: Vagdevi's rule adopted)
- One candidate example exists per station-hour on a complete grid. Targets and lags come from exact `(station, timestamp)` merges.
- **Usable row** (her data dictionary): PM2.5 is observed at the target t+1, at t, and at every lag (t−1, t−3, t−24). Strict latency uses the same rule re-anchored at t−1: t−1, t−2, t−4, t−25.
  - Targets and PM2.5 inputs are never imputed.
  - *Replaced:* Princy's earlier default imputed missing lags.
  - *Why:* it is her decision; it removes imputed values from the most important inputs; and it makes our rows identical to hers. Development has 281,907 usable rows and final validation 48,872, both equal to her persistence counts (`tests/test_vagdevi_crosscheck.py`).
- **Other missing predictors** (co-pollutants, weather, wind) are filled with the **training median of the same station** (her suggestion), falling back to the all-station training median. *Replaced:* a global median.
- **Wind direction** is encoded as the sine and cosine of its compass angle (her preference, `model_assumptions.md` §1.4). *Replaced:* 16 one-hot columns. *Why:* it gives k-NN a much lower-dimensional distance, and it keeps the circular order of directions.
- `No` and raw `year` are not features.
- Cyclical features use the origin time t.
- Strict latency moves every measured predictor back one hour.

## D4. Step 5 (Gate E1) fair comparison
- Inner split: train has targets Mar 2013–Jun 2015, validation Jul–Dec 2015, with a 25 h purge. Her documents do not fix this split, so Princy's default stands. **TODO(Vagdevi): confirm.**
- **Station-balanced** samples (her F2): 28,000 training rows per seed and one common 10,000-row evaluation subset. Row IDs are saved (`row_ids_tuning_<setting>.csv.gz`), as her review checklist asks.
- **Seeds 0–4** everywhere (her specs). *Replaced:* 11/22/33/44/55.
- **Tie-break** (her §2): among exact ties, choose the simpler setting: larger α; smaller depth, then larger leaf; larger k, with uniform counted simpler than distance weighting. This applies to tuning and to H1.

## D5. Raw archive contents (observed on download)
- The official UCI zip contains the nested `PRSA2017_Data_20130301-20170228.zip`. It also contains three unrelated top-level files: `data.csv` and `test.csv` (2018 stock prices) and a `.JPG`. These are hashed in `data_provenance.json` and never read.

## D6. Step 5 observations to review
- Selections may sit on the edge of the predeclared grids. The grids were **not** extended, because they are part of the design. See `selected_params.json` and `tuning_summary_*.csv`. **TODO(Vagdevi): discuss in Methods/Discussion if relevant.**
- With `weights=distance`, the k-NN training MAE is 0 by construction (each training row is its own nearest neighbour).

## D7. H1 (MERGED: implemented to `docs/vagdevi/h1_spec.md`)
- **Origins and seeds:** 6 quarterly origins (2014-07-01 … 2015-10-01), seeds 0–4, 28-day future blocks. *Replaced:* Princy's 7 origins, which included 2014-04-01.
- **Validation weeks:** complete Monday–Sunday weeks of target time before the origin.
  - R draws 4 weeks with `numpy.default_rng(seed)`; C takes the latest 4.
  - Validation rows are the history rows (target < O − 25 h) inside those weeks, so C's last week can lose its final hours to the purge before the origin.
  - All split sizes, weeks and purge counts match her answer key `spec_check_h1.csv` exactly (36/36 settings; `tests/test_vagdevi_crosscheck.py`).
- **Budgets:** 28,000 station-balanced training rows (seeded) for R, C and the refit. Validation uses all usable rows, subsampled to the smaller of R's and C's counts. *Replaced:* a 6,000-row cap and uniform sampling.
- **Refit:** every candidate is refit on one common station-balanced sample of the history, so regret uses identical rows.
- **Outputs:** her spec §9 columns: `h1_candidates.csv`, `h1_selections.csv` (overall), `h1_purge_log.csv`. Princy's additions are kept because they serve her analysis plan (§10):
  - within-family selections in `h1_selections_by_family.csv`;
  - season and PM2.5-level mix per block;
  - `optimism_gap`;
  - per-row future predictions.
- Persistence is in the pool (23 candidates).

## D8. H2 (MERGED: implemented to `docs/vagdevi/h2_spec.md`)
- **Evaluation:** one fixed set of 20,000 station-balanced Jan–Jun 2016 rows (seed 0), saved to `h2_eval_rows.csv`. *Replaced:* all 50,837 rows.
- **B1:**
  - natural (all window rows, one run) plus capped (22,000 station-balanced rows, 5 seeds, all models);
  - windows end at 2016-01-01, with the purge;
  - *Kept from Princy:* k-NN also runs in the natural version. Her spec skips it for speed, but the earlier run showed the full window takes seconds.
- **B2:**
  - one-year samples: older Mar 2013–Feb 2014, middle Mar 2014–Feb 2015, newer Jan–Dec 2015 (minus purge);
  - 576 cells (station × target month × 6-hour block), 35 rows per cell, or the smallest count across samples, recorded in `h2_b2_cells.csv`;
  - *Replaced:* Princy's half-year pairs matched on station × hour × month;
  - the optional middle sample is run because it is cheap. Her middle period overlaps the newer one in Jan–Feb 2015, so only newer − older and middle − older are reported.
- **Outputs:** `h2_b1_windows.csv`, `h2_b2_recency.csv`, `h2_balance.csv` (long format, her §6) and `h2_eval_rows.csv`. Princy's additions: `h2_b2_paired.csv` (paired per-row differences, which her §7 asks for), `h2_b2_smd.csv`, `h2_b2_imbalance_note.md` and per-row predictions.

## D9. Locked-test runner
- The freeze carries the SHA-256 of `configs/default.yaml`. The runner refuses if the config changed after the freeze or if any field is still `TODO`.
- The final training window ends at 2016-07-01 (with the purge) and includes final validation. The window length is a joint decision. **TODO(Princy+Vagdevi)**.
- The ZIP excludes `data/`, `.venv/` and the regenerable per-row prediction files. It includes `predictions_final_test.csv.gz`, because the locked test runs only once and the bootstrap, subgroup and report steps need it.

## D10. H2-B2 remaining imbalance
- See `results/REAL_UCI/h2_b2_imbalance_note.md` (generated on every H2 run) and `h2_b2_smd.csv`. Pollution and weather differences between years are expected and are not removed (her §5). They must be reported as alternative explanations. **TODO(Vagdevi): interpretation.**

## D11. Vagdevi's scripts in the shared pipeline
- `src/persistence_analysis.py`, `src/distribution_shift.py` and `src/spec_check.py` are her scripts. The analysis logic, bins and outputs are unchanged. Two things changed:
  - data now come from the shared guarded loader and table;
  - outputs go to `results/REAL_UCI/`.
- `spec_check.py` keeps her own example builder (reindexed grid), written separately from `src/features.py`, so the usable-row and persistence agreement is a real cross-check. The H1 split agreement is weaker evidence: the week selection, purge counting and random draws in `src/splits.py` were rewritten to follow her `spec_check.py`. The 12 identical output files come from her own ported code, so they show a faithful port, not independent replication.
- All 12 of her result files regenerate **identically** (`tests/test_vagdevi_crosscheck.py`, against the copies in `results/REAL_UCI/reference_vagdevi/`).
- Her `data_audit.py` is superseded by `src/data_audit.py`. Hers read test-period rows; ours is guard-safe and also checks the schema, `No` continuity and provenance. Her audit outputs are kept for reference only.

## D12. Completion without Vagdevi (2026-11-23)
- From 2026-11-23, Princy completed the remaining scientific-lead work. The open defaults were **kept as they were**, decided by Princy:
  - the strict-latency purge stays at 25 h;
  - the inner tuning split stays Mar 2013–Jun 2015 / Jul–Dec 2015;
  - the spike threshold stays at the 90th percentile;
  - the bootstrap uses 1/3/7-day blocks, 2,000 resamples, seed 20261.
- **Block bootstrap** (`src/bootstrap.py`): paired per-row loss differences, non-overlapping calendar-day blocks of target time, all stations of a block resampled together, percentile 95% interval. Applied to E1 (model − persistence), H1 (R pick − C pick), H2-B1 (model − persistence per window), H2-B2 (newer − older, middle − older) and, once it exists, the locked test.
- **Subgroup errors** (`src/subgroups.py`): descriptive MAE by station, season, PM2.5 level and recent-change size. No significance-test battery.
- **Results, Discussion and report** are generated by `src/results_writer.py` and `src/build_report.py` from result files only.
- **Freeze proposal:** the 12-month window, by the rank rule in `results/REAL_UCI/freeze_proposal.md`. The rule was written **after** the H2-B1 final-validation window results had been seen, so it is not predeclared. Final validation is the partition the plan assigns to this choice; the locked test played no part.
- **Locked-test sign-off:** the guard still requires both `Princy` and `Vagdevi` in `signed_off_by`. Changing that rule, or how the absence of Vagdevi's signature is recorded, is a decision for Princy to make explicitly. The code was not changed to bypass it, and her name must not be added on her behalf.
