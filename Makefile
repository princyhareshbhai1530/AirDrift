# AirDrift. On Windows without make, use the python commands shown in README.md.
PY ?= python

.PHONY: install test download audit features tune h1 h2 curves diagnostics report all zip reproduce final-test dashboard-data dashboard dashboard-dev

install:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest

download:
	$(PY) -m src.data_download

audit:
	$(PY) -m src.data_audit

features:
	$(PY) -m src.features

tune:
	$(PY) -m src.tuning

h1:
	$(PY) -m src.experiments_h1

h2:
	$(PY) -m src.experiments_h2

curves:
	$(PY) -m src.learning_curves

diagnostics:
	$(PY) -m src.diagnostics

report:
	$(PY) -m src.reporting

all:
	$(PY) -m src.run_all
	$(MAKE) dashboard-data

zip:
	$(PY) -m src.run_all --only zip

reproduce:
	bash scripts/clean_reproduce.sh

# Locked test: refuses to run without a signed configs/experiment_freeze.json.
final-test:
	$(PY) -m src.final_test --final-test

# Presentation page (dashboard/). Never runs the final test.
dashboard-data:
	$(PY) -m src.export_dashboard

dashboard: dashboard-data
	cd dashboard && npm ci && npm run build

dashboard-dev: dashboard-data
	cd dashboard && npm ci && npm run dev
