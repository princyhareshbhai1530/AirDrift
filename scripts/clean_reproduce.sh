#!/usr/bin/env bash
# Clean-environment reproduction: fresh venv -> install pinned requirements -> tests -> full
# pipeline (locked test excluded) -> check expected outputs -> build airdrift_code.zip.
# Usage (from the project root):  bash scripts/clean_reproduce.sh [--keep-env]
set -euo pipefail
cd "$(dirname "$0")/.."
PY_BOOT="${PYTHON:-python3}"
command -v "$PY_BOOT" >/dev/null 2>&1 || PY_BOOT=python
ENV_DIR="build/clean_env"

rm -rf "$ENV_DIR"
"$PY_BOOT" -m venv "$ENV_DIR"
if [ -x "$ENV_DIR/bin/python" ]; then PY="$ENV_DIR/bin/python"; else PY="$ENV_DIR/Scripts/python"; fi
"$PY" -c 'import sys; assert sys.version_info >= (3, 11), sys.version; print("python", sys.version.split()[0])'
"$PY" -m pip install --quiet --upgrade pip
"$PY" -m pip install --quiet -r requirements.txt

"$PY" -m src.run_all          # includes the pytest step; stops on the first failure

expected=(
  data_provenance.json data_audit.json missingness_by_station.csv exclusion_summary.csv
  feature_table_summary.json tuning_log.csv model_comparison_primary.csv model_comparison_strict_latency.csv
  selected_params.json predictions_tuning_primary.csv.gz
  h1_selections.csv h1_candidates.csv h1_splits.csv predictions_h1.csv.gz
  h1_purge_log.csv h1_selections_by_family.csv
  h2_eval_rows.csv h2_b1_windows.csv h2_b2_recency.csv h2_b2_paired.csv h2_b2_cells.csv h2_balance.csv predictions_h2_b2.csv.gz
  persistence_by_period.csv shift_wasserstein.csv spec_check_h1.csv row_ids_tuning_primary.csv.gz
  learning_curves.csv diag_error_by_delta.csv diag_tree_complexity.csv diag_knn_distances.csv
  report_tables.md run_all_timings.json figures/h1_timeline.png figures/h2_b1_windows.png
)
missing=0
for f in "${expected[@]}"; do
  if [ ! -s "results/REAL_UCI/$f" ]; then echo "MISSING: results/REAL_UCI/$f"; missing=1; fi
done
if [ -e results/REAL_UCI/final_test_manifest.json ]; then
  echo "NOTE: final_test_manifest.json exists (locked test was run separately by the team)."
fi
[ "$missing" -eq 0 ] || { echo "clean reproduction FAILED: missing outputs"; exit 1; }
[ -s deliverables/DS8002_project_code_Patel_Katepalli.zip ] || { echo "code ZIP not built"; exit 1; }
[ -s deliverables/DS8002_project_report_Patel_Katepalli.pdf ] || { echo "report PDF not built"; exit 1; }
echo "clean reproduction OK; deliverables/ built"
[ "${1:-}" = "--keep-env" ] || rm -rf "$ENV_DIR"
