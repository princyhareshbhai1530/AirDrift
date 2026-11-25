# Contribution statement (draft for the final report)

*Draft by Princy. Vagdevi should edit or replace her part, and both should agree on the final wording. It describes the work in the repository and contains no results.*

## Princy Patel: implementation lead
- **Data pipeline:**
  - download with SHA-256 provenance and a guard-safe Gate E0 audit;
  - a complete station-hour grid with targets and lags built from exact timestamp joins;
  - partitions by target time with the 25-hour calendar purge;
  - the strict-latency feature set;
  - the exclusion log.
- **Tests:** an automated pytest suite covering:
  - target and lag timing, including the missing-hour case;
  - station consistency and purge overlap;
  - training-only preprocessing statistics and the locked-test guard;
  - cross-checks against Vagdevi's separately written example builder.
- **Models:** the persistence, Ridge, decision-tree and k-NN pipelines; station-balanced matched sampling; tuning with every candidate logged; supplementary full-size runs.
- **Experiments:** implemented the H1 split generators and refit logic, the H2 natural/capped windows and the cell-matched one-year samples, all following Vagdevi's specifications.
- **Analysis code:** the learning-curve and model-diagnostic scripts, the per-row prediction exports and the report-table generation.
- **Final test and reproducibility:**
  - the freeze template and proposal, and the run-once locked-test runner;
  - the one-command pipeline, the clean-environment reproduction check, the README and the code ZIP.
- **Report:** wrote Methods and the code appendix.

## Katepalli Lakshmi Vagdevi: scientific lead
- **Data and fairness rules:** the data dictionary and leakage checklist (Gate E0); the model-assumption and fair-comparison audit; the usable-row, imputation and wind-encoding rules.
- **Experiment design:** the H1 specification (origins, protocols, budgets, outputs, analysis plan) and the H2 specification (B1 natural/capped, B2 576-cell design, balance diagnostics), with a feasibility answer key (`spec_check.py`).
- **Analysis code:** the persistence error-pattern analysis and the distribution-shift diagnostics (Wasserstein distances, same-season ECDFs, monthly PM2.5).
- **Results and writing:** *[to be completed by Vagdevi: block bootstrap, subgroup/shift analysis, interpretation of H1/H2, Results, Discussion, related work, final PDF assembly]*

## Shared
- Both reviewed each other's work. The code reproduces Vagdevi's own outputs exactly (`tests/test_vagdevi_crosscheck.py`).
- Both jointly froze the experiment and signed `configs/experiment_freeze.json` before the single locked-test run. *[confirm when done]*
