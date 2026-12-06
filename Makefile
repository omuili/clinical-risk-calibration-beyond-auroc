# Convenience targets. Everything here just calls the scripts; nothing is
# hidden in the Makefile.

PYTHON ?= python3

.PHONY: help install test check data data-offline run run-full analyze \
        supplementary all clean

help:
	@echo "make install      install dependencies"
	@echo "make test         run the test suite (leakage, metrics, loaders, pipeline)"
	@echo "make check        offline end-to-end check on synthetic data (~1 min)"
	@echo "make data         download and prepare NHANES and BRFSS"
	@echo "make run          experiments, quick profile"
	@echo "make run-full     experiments, full profile (hours)"
	@echo "make analyze      statistics, tables and figures"
	@echo "make supplementary  class weighting, feature importance, learning curves"
	@echo "make all          data + full run + analysis"
	@echo "make clean        remove generated outputs (keeps downloaded data)"

install:
	$(PYTHON) -m pip install -r requirements.txt

test:
	$(PYTHON) -m pytest tests/ -v

# Proves the pipeline works without touching the network.
check:
	$(PYTHON) scripts/01_prepare_data.py --datasets synthetic
	$(PYTHON) scripts/02_run_experiments.py --profile quick
	$(PYTHON) scripts/03_analyze.py

data:
	$(PYTHON) scripts/01_prepare_data.py --datasets nhanes brfss

data-offline:
	$(PYTHON) scripts/01_prepare_data.py --datasets synthetic

run:
	$(PYTHON) scripts/02_run_experiments.py --profile quick

run-full:
	$(PYTHON) scripts/02_run_experiments.py --profile full

analyze:
	$(PYTHON) scripts/03_analyze.py

# Refits models, so it is separate from analyze. Reduced protocol: see
# the 'supplementary' profile in config/experiment.yaml.
supplementary:
	$(PYTHON) scripts/04_supplementary.py

all: data run-full analyze supplementary

clean:
	rm -rf results/*.csv results/*.json results/*.parquet results/*.md
	rm -rf figures/*.png
	rm -rf data/processed/*.parquet data/processed/*.npy
	rm -rf data/processed/*.json data/processed/*.csv
	find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
	find . -name ".pytest_cache" -type d -exec rm -rf {} + 2>/dev/null || true
	@echo "cleaned (downloaded files in data/raw kept)"
