# AirDrift: H2 Experiment Specification (Training-Data Recency)

*Owner: Vagdevi (specification and analysis). Implementation: Princy. Status: DRAFT, to be agreed by both before coding.*

## 1. Question

**H2:** Can more recent training data outperform longer histories, and does any recency advantage remain after controlling for **sample size** and **seasonal/station composition**?

H2 separates three things that usually change together:
1. **Age** of the training data (how long before the evaluation period),
2. **Amount** of training data,
3. **Composition** (which stations, months/seasons and hours of day).

Neither outcome is assumed.

## 2. Common setup for B1 and B2

| Item | Value |
|---|---|
| Training data | Development period only, with **targets up to 2015-12-31 23:00**, minus a **25-hour purge** before 2016-01-01 00:00 |
| Evaluation rows | A **fixed, identical** set from the validation period, **January-June 2016**: 20,000 usable rows, station-balanced (about 1,667 per station), drawn once with seed 0 and saved as `results/h2_eval_rows.csv` |
| Locked test | **Not touched** (July 2016 - February 2017) |
| Models | Persistence (reference), Ridge, decision tree, k-NN |
| Hyperparameters | **Fixed** for each model: the setting selected in the Classical Models stage (development validation). The same setting is used for every window and sample, so only the training data changes |
| Metrics | MAE (primary), RMSE, improvement over persistence on the same rows |
| Seeds | 0, 1, 2, 3, 4 for every sampled training set |

## 3. B1: Practical window policy

Train on windows that all **end** at the end of December 2015 (after the purge):

| Window | Training period (target timestamps) | Approximate usable rows (12 stations) |
|---|---|---|
| 3 months | 2015-10-01 to 2015-12-31 | ~25,000 |
| 6 months | 2015-07-01 to 2015-12-31 | ~50,000 |
| 12 months | 2015-01-01 to 2015-12-31 | ~99,000 |
| Full | 2013-03-01 to 2015-12-31 | ~280,000 |

Two training-size versions:

| Version | Ridge and tree | k-NN |
|---|---|---|
| **B1-natural** | All usable rows in the window (one run; the tree uses seed 0) | Not run (too slow at full size) |
| **B1-capped** | 22,000 station-balanced rows sampled from the window, 5 seeds | 22,000 rows, 5 seeds |

The 22,000 cap (1,834 rows per station) fits inside the smallest window: the spec check (`src/spec_check.py`) found that the 3-month window has at least 1,921 usable rows per station, which was too few for the original 24,000 cap (2,000 per station). B1-capped removes the "more data" effect from B1; B1-natural shows the practical effect of simply using a longer window.

**Caveats (must be stated in the report):**
- The 3- and 6-month windows contain only autumn/summer-autumn months while the evaluation period is winter-spring, so B1 mixes age with season. B2 addresses this.
- The 3-month window (October-December 2015) contains the extreme December 2015 pollution episode (monthly mean PM2.5 about 150 µg/m³), immediately before a much cleaner evaluation period (9.4% of January-June 2016 hours at or above 150 µg/m³). The most recent data are therefore not the most typical, and a short recent window may not perform well for this reason (`src/distribution_shift.py`).

## 4. B2: Controlled recency

Compare two training periods of **one full year each**, so both contain every calendar month:

| Sample | Period (target timestamps) | Age before evaluation start |
|---|---|---|
| **Older** | 2013-03-01 to 2014-02-28 | about 22-34 months |
| **Newer** | 2015-01-01 to 2015-12-31 (minus purge) | about 0-12 months |
| *(Optional) Middle* | 2014-03-01 to 2015-02-28 | about 10-22 months |

**Stratified, equal-size sampling** (per seed):
- Cells = station (12) x calendar month (12) x 6-hour block of the day (00-05, 06-11, 12-17, 18-23) = **576 cells**.
- Draw **35 usable rows per cell** from each period, giving **20,160 rows** per sample.
- If a cell has fewer than 35 usable rows in either period, draw the **same smaller number** from both periods for that cell, and record it.

So the older and newer samples have the **same size and the same station, month and time-of-day mix**; the main remaining difference is when the data were recorded.

All four models are trained on each sample with the fixed hyperparameters and scored on the same 2016 evaluation rows.

## 5. Balance diagnostics (to show what was and was not controlled)

For each B2 sample (and each B1 window), record:
- Row counts per station, per month and per 6-hour block (should match exactly in B2),
- Mean, median and 90th percentile of PM2.5 and of the target,
- Means of TEMP, DEWP, PRES and WSPM,
- Missingness of each feature before imputation.

Differences in pollution levels or weather between the older and newer samples are **expected and are not removed**: they are part of what "older data" means (for example, policy-driven air-quality changes, see Zhang et al., 2017). They must be reported as possible explanations, not hidden.

**Known differences between the two B2 years** (raw data, from `src/distribution_shift.py`):

| | Older year (Mar 2013-Feb 2014) | Newer year (Jan-Dec 2015) |
|---|---|---|
| Mean / median PM2.5 (µg/m³) | 86.7 / 63 | 79.6 / 52 |
| Hours with PM2.5 >= 150 | 18.0% | 15.3% |
| 99th percentile PM2.5 | 370 | 394 (December 2015 episode) |
| Shift score vs older year (Wasserstein / older-year SD) | - | PM2.5 0.11, SO2 0.42, NO2 0.19, CO 0.16, WSPM 0.14 |

**Spec check result:** every one of the 576 cells has at least 120 usable rows in the older year and 135 in the newer year, so both B2 samples contain exactly 20,160 rows with identical station, month and time-of-day composition.

## 6. Outputs (CSV files in `results/`)

**`h2_b1_windows.csv`**: window, version (natural/capped), seed, model, params, n_train, eval_MAE, eval_RMSE, improvement_vs_persistence, fit_seconds, predict_seconds

**`h2_b2_recency.csv`**: seed, sample (older/newer/middle), model, params, n_train, eval_MAE, eval_RMSE, improvement_vs_persistence

**`h2_balance.csv`**: sample or window, statistic, value

**`h2_eval_rows.csv`**: the identifiers (station, target timestamp) of the 20,000 evaluation rows

## 7. Analysis plan (Vagdevi)

| Question | Measure |
|---|---|
| B1: does window length change error? | MAE by window for each model (natural and capped); plot MAE against window length |
| B1: is it size or age? | Compare natural vs capped: if the capped full window is no better than the capped 3-month window, extra data (not age) drove the natural result |
| B2: does recency help once size and mix are fixed? | Paired difference MAE(newer) - MAE(older) per seed and model; mean and standard deviation across seeds |
| Does it depend on the model? | Compare the B2 difference across Ridge, tree and k-NN (k-NN may be most sensitive to shift) |
| What else differs? | Balance table: PM2.5 and weather levels of older vs newer vs evaluation period |

Uncertainty: calendar-block bootstrap (stations kept together) on the paired errors, in the robustness stage.

**Required figures:** (1) MAE vs window length (B1, natural and capped); (2) older vs newer MAE per model with seed spread (B2); (3) balance plot of PM2.5/weather distributions.

**Interpretation rule:** B1 answers "which window should a practitioner use?"; only B2 speaks to recency, and even B2 is not a causal experiment because pollution levels and weather differ between years. State remaining imbalance explicitly.

## 8. To confirm with Princy

1. Fixed hyperparameters: confirm they come from the Classical Models stage and are saved before H2 runs.
2. Is 20,000 evaluation rows fast enough for k-NN (5 seeds x 4 windows + B2)? Fallback: 10,000 rows.
3. Run the optional "middle" B2 sample only if time allows.
