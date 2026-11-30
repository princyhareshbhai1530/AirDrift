# AirDrift: Model Assumptions and Fair-Comparison Audit

*Owner: Vagdevi (milestone "Classical Models", Analyze column). Pairs with Princy's model scripts.*

All four approaches predict the same target, PM2.5 at the same station one hour later (t+1), from information available at hour t.

## 1. What each model assumes

### 1.1 Persistence (baseline)
- **Rule:** prediction for t+1 = PM2.5 at t.
- **Assumes:** pollution changes slowly from one hour to the next (strong hour-to-hour autocorrelation).
- **No training, no tuning, no scaling.**
- **Expected weakness:** sudden changes, such as a pollution spike building up or a weather front clearing the air.
- **Diagnostic:** error against the actual change |PM2.5(t+1) - PM2.5(t)|; compare stable hours with fast-changing hours.
- **Why it matters:** a learned model is only useful if it beats this. Every result is reported as improvement over persistence.

### 1.2 Ridge regression (DS8002: multivariate linear regression, regularization)
- **Rule:** a weighted sum of the features, with a penalty alpha * ||w||^2 that shrinks the weights.
- **Assumes:** the relationship between features and next-hour PM2.5 is roughly **linear and additive**; the same weights apply across stations and seasons.
- **Why the penalty:** many features are correlated (PM2.5 and its lags, PM2.5 and PM10, TEMP and DEWP). The penalty keeps the weights stable when features overlap.
- **Needs scaling:** yes. The penalty treats all weights equally, so features must be on comparable scales (standardize, fitted on training data only).
- **Needs complete inputs:** yes, missing values must be imputed first.
- **Expected weakness:** nonlinear effects, for example wind speed clearing pollution only above a certain speed.
- **Diagnostics:** standardized coefficients and whether they change between periods (a sign of shift); residuals against predicted values.

### 1.3 Decision tree (DS8002: regression trees, pruning/complexity)
- **Rule:** if-then splits on single features; each leaf predicts the mean PM2.5 of its training rows (a step function).
- **Assumes:** the target can be approximated by axis-aligned boxes; little else (no linearity, no distribution).
- **Needs scaling:** no. Splits depend only on the order of values.
- **Complexity knobs:** maximum depth and minimum leaf size. Deep trees with small leaves overfit noise; shallow trees underfit.
- **Expected weakness:** high variance; it cannot predict values outside the range seen in training, so unusually high future pollution is capped.
- **Diagnostics:** training versus validation MAE across depth and leaf size (bias-variance); number of leaves.

### 1.4 Distance-weighted k-NN (DS8002: nonparametric methods)
- **Rule:** find the k past hours with the most similar features and average their next-hour PM2.5, giving closer neighbours more weight.
- **Assumes:** hours with similar conditions are followed by similar PM2.5 (a local smoothness assumption), and that the chosen distance measures "similar" sensibly.
- **Needs scaling:** yes, essential. Without it, PRES (around 1,000 hPa) or CO (hundreds to thousands of µg/m³) would dominate the distance.
- **Needs complete inputs:** yes.
- **Lazy and expensive:** no training, but every prediction searches the training rows, so the training sample size must be capped (matched sampling).
- **Sensitive to dimensionality:** every extra feature dilutes the distance. One-hot encodings (12 station columns, 16 wind-direction columns) add many dimensions; this favours a compact wind encoding (sin/cos).
- **Expected weakness:** in future months, the nearest past neighbours may be less similar than usual (distribution shift).
- **Diagnostics:** average distance to the k nearest neighbours in training-period versus future queries; sensitivity to k and to uniform versus distance weighting.

## 2. Hyperparameter grids (fixed in advance, from the roadmap)

| Model | Grid | Number of candidates |
|---|---|---|
| Persistence | none | 1 |
| Ridge | alpha in {0.01, 0.1, 1, 10, 100} | 5 |
| Decision tree | max_depth in {6, 12, 18} x min_samples_leaf in {20, 40, 80} | 9 |
| k-NN | k in {5, 10, 25, 50} x weights in {distance, uniform} | 8 |

Selection metric: validation MAE. Ties: choose the simpler setting (larger alpha, smaller depth/larger leaf, larger k).

## 3. Fair-comparison rules

| # | Rule | Why |
|---|---|---|
| F1 | All models are evaluated on the **same evaluation rows** | Otherwise differences could come from easier or harder rows |
| F2 | All learned models train on the **same training rows** in the main comparison (illustrative budget: 28,000 rows, same seed) | k-NN cannot use all rows; giving Ridge/tree more data would mix data size with model choice |
| F3 | Larger/full-data Ridge and tree runs are reported **separately** as supplementary | Keeps the main ranking fair |
| F4 | Each model gets its **predeclared grid** only, tuned on the same validation data with the same metric | No model gets extra tuning effort |
| F5 | Imputation, encoding and scaling are fitted **inside a pipeline on training rows only** | Prevents leakage (see leakage rule L5) |
| F6 | Same feature set for all learned models (primary setting); the strict t-1 setting is run for all models too | Feature differences must not explain model differences |
| F7 | Fixed, recorded seeds; repeat sampled comparisons with 5-10 seeds; report mean and standard deviation | Separates real differences from sampling luck |
| F8 | Report MAE (primary), RMSE, improvement over persistence, and training/prediction runtime | Matches the proposal |
| F9 | Log every candidate's score, the selected setting and the number of fits | Makes the comparison reproducible and checkable |

## 4. Review checklist for Princy's model code

Tick each item when checked in the uploaded scripts.

- [ ] Persistence uses PM2.5 at t, not t+1, and is scored on the same rows as the other models.
- [ ] Ridge and k-NN pipelines include a scaler; the tree pipeline may skip it.
- [ ] Scaler, imputer and encoder are inside the pipeline (fit on training rows only).
- [ ] The grids match Section 2 exactly.
- [ ] Training and evaluation row indices are identical across models and saved to a file.
- [ ] Seeds are fixed and recorded.
- [ ] Validation MAE is used for selection; the locked test period is not touched.
- [ ] Output tables include MAE, RMSE, improvement over persistence and runtime per model.
- [ ] Feature list excludes `No`, raw `year` and anything after hour t.

## 5. Questions to raise with Princy

1. Which wind-direction encoding did she use? (sin/cos keeps k-NN's dimensionality low.)
2. How are evaluation rows chosen, and where are the indices saved?
3. Is k-NN prediction time acceptable at the 28,000-row budget, or does the budget need to drop?
