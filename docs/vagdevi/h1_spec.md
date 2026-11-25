# AirDrift: H1 Experiment Specification (Validation Protocol)

*Owner: Vagdevi (specification and analysis). Implementation: Princy. Status: DRAFT, to be agreed by both before coding.*

## 1. Question

**H1:** Do blocked-random and chronological validation select different models or hyperparameters, and do those selections perform differently on the **same** subsequent future period?

Neither outcome is assumed. "No difference" is a valid result.

## 2. Where H1 runs

H1 uses **only the development period, March 2013 to December 2015**. The January-June 2016 validation period and the July 2016-February 2017 locked test are **not touched** by H1.

## 3. Forecast origins

An origin is a pretend "today". Everything before it may be used for training and validation; the 4 weeks after it are the future block.

| Origin | History available before it | Future block (4 weeks = 28 days) |
|---|---|---|
| O1: 2014-07-01 00:00 | Mar 2013 - Jun 2014 (16 months) | 2014-07-01 to 2014-07-28 |
| O2: 2014-10-01 00:00 | 19 months | 2014-10-01 to 2014-10-28 |
| O3: 2015-01-01 00:00 | 22 months | 2015-01-01 to 2015-01-28 |
| O4: 2015-04-01 00:00 | 25 months | 2015-04-01 to 2015-04-28 |
| O5: 2015-07-01 00:00 | 28 months | 2015-07-01 to 2015-07-28 |
| O6: 2015-10-01 00:00 | 31 months | 2015-10-01 to 2015-10-28 |

Quarterly origins cover all four seasons, and every origin has at least 16 months of history.

**Timing rule:** an example belongs to the period of its **target** timestamp (t+1). History = examples whose target is before the origin, minus the purge (Section 5). Future block = examples whose target falls in the 28 days after the origin.

## 4. The two validation protocols

Both protocols use the same history, the same candidate grid and the same budgets. The only difference is **which history weeks are used for validation**.

| | Protocol R (blocked-random) | Protocol C (chronological) |
|---|---|---|
| Validation | 4 complete calendar weeks (Monday 00:00 to Sunday 23:00) chosen at random from the history, using the seed | The 4 complete calendar weeks immediately before the origin |
| Training pool | All other history, minus purges around each validation week | All history before the validation weeks, minus the purge |
| Training may include dates after validation dates? | Yes (this is the point of the comparison) | No |

Validation weeks contain all 12 stations.

## 5. Purge rule (leakage control)

Remove from the training pool every example whose target timestamp is within **25 hours** of any validation week (before or after it), and every example within 25 hours before the origin. Reason: features reach 24 hours back and the target 1 hour ahead, so neighbouring examples share hours. Record the number of purged examples per origin and protocol.

## 6. Matched budgets

| Item | Value | Applies to |
|---|---|---|
| Training rows per fit | 28,000, sampled from the training pool with the seed, station-balanced (about 2,333 per station) | Both protocols |
| Validation rows | All usable rows of the 4 validation weeks, then subsampled to the **smaller** of the two protocols' counts for that origin and seed | Both protocols |
| Candidate grid | Persistence + Ridge (5) + tree (9) + k-NN (8) = **23 candidates** | Both protocols |
| Selection metric | Validation MAE (tie: simpler setting) | Both protocols |

## 7. Seeds and repeats

Seeds 0, 1, 2, 3, 4. The seed controls the random validation weeks (R) and the training subsample (both). Protocol C's validation weeks are the same for every seed; only its training sample changes.

Total: 6 origins x 5 seeds x 2 protocols = 60 selections, each scoring 23 candidates.

## 8. Refit and future evaluation

1. Each protocol selects its best candidate.
2. **Refit** the selected candidate on the **same** refit pool for both protocols: all history before the origin (minus the 25-hour purge before the origin), sampled to 28,000 station-balanced rows with the same seed.
3. Score it on **all usable rows of the 4-week future block** (identical rows for R and C).
4. Also score **every** candidate refitted the same way on the future block, so we know the best possible choice (needed for regret).

## 9. Outputs (CSV files in `results/`)

**`h1_candidates.csv`**, one row per origin x seed x protocol x candidate:
origin, seed, protocol, model, params, validation_MAE, validation_RMSE, future_MAE, future_RMSE, n_train, n_validation, n_future, fit_seconds, predict_seconds

**`h1_selections.csv`**, one row per origin x seed x protocol:
origin, seed, protocol, selected_model, selected_params, validation_MAE, future_MAE, best_possible_future_MAE, regret (= future_MAE - best_possible_future_MAE), validation_weeks (list of week start dates)

**`h1_purge_log.csv`**: origin, seed, protocol, n_purged

## 10. Analysis plan (Vagdevi)

| Question | Measure |
|---|---|
| Do R and C choose differently? | % of (origin, seed) pairs where the selected model or parameters differ; selection frequency per protocol |
| Does it matter for the future? | Paired difference future_MAE(R) - future_MAE(C) per (origin, seed); mean and spread across seeds |
| Which validation estimate is more honest? | Optimism gap = future_MAE - validation_MAE, per protocol |
| How costly is each protocol's choice? | Regret per protocol |
| Alternative explanations | Season and PM2.5 level of R's random weeks vs C's recent weeks vs the future block |

Uncertainty: calendar-block bootstrap (stations kept together) on the paired future errors, done in the robustness stage.

**Required figures:** (1) timeline of origins, validation weeks and future blocks; (2) validation MAE vs future MAE per protocol; (3) selection frequency per protocol.

**Interpretation rule:** report whether choices and outcomes differ. Do not conclude that random splitting is "wrong" in general, and do not claim causes from error differences alone.

## 11. To confirm with Princy

1. Is 28,000 training rows fast enough for k-NN across 60 x 8 k-NN fits? If not, reduce the budget for all models equally.
2. Are 6 origins and 5 seeds feasible in time? Fallback: 4 origins (O1, O3, O4, O6) x 3 seeds.
3. Calendar weeks: confirm Monday-start weeks and that partial weeks at the edges are excluded.
