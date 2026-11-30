# Project status (formerly the Vagdevi hand-off)

As of 2026-11-23, Princy is completing the project. Vagdevi's earlier work is integrated: her specs and documents are in `docs/vagdevi/`, and her analyses are in `src/persistence_analysis.py`, `src/distribution_shift.py` and `src/spec_check.py`. See `docs/DECISIONS.md` D11–D12.

## Done
- Data pipeline, audit, leakage tests (55 passing), the matched model comparison and tuning.
- H1 and H2, implemented to her specs, with her answer key matched.
- Learning curves, diagnostics, the calendar-block bootstrap and subgroup errors.
- Methods, Results, Discussion and the assembled report (`docs/final_report.pdf`). Every number is generated from `results/REAL_UCI/`.
- The freeze proposal (unsigned): `results/REAL_UCI/freeze_proposal.md` and `configs/experiment_freeze.draft.json`.

## Locked test: done
- The freeze was signed by Princy and Vagdevi (Vagdevi's approval was given to Princy on 2026-11-23), committed at `ce70ac7` and run once by Princy on 2026-11-23 (`results/REAL_UCI/final_test_manifest.json`).
- The locked-test bootstrap, subgroup errors and report sections were regenerated afterwards. No setting was changed after the test.

## Remaining before submission
- Re-read the generated report and adjust the wording if needed. Change the generators or templates rather than the generated files.
- Run `bash scripts/clean_reproduce.sh`, then submit `docs/final_report.pdf` and `airdrift_code.zip` on D2L.
