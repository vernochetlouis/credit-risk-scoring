# Makefile for the Explainable Credit Risk Scoring Engine
# Works with GNU make on Linux/macOS and with `make` on Windows when available.
# All paths are relative to the project root.

PYTHON ?= python
ENV_NAME ?= credit_risk_scoring_env

.PHONY: help env install data sample features train evaluate explain pipeline \
        test lint app pdf clean

help:
	@echo "Targets:"
	@echo "  env        Create conda env $(ENV_NAME)"
	@echo "  install    Install Python deps into the active env"
	@echo "  sample     Generate synthetic Home Credit-like sample in data/raw/"
	@echo "  features   Build modeling table (data/processed/)"
	@echo "  train      Train baseline + champion models"
	@echo "  evaluate   Compute metrics and figures"
	@echo "  explain    Generate SHAP figures and explanations"
	@echo "  pipeline   Run full pipeline end-to-end"
	@echo "  test       Run unit tests"
	@echo "  app        Launch the Streamlit application"
	@echo "  pdf        Render the executive PDF report"
	@echo "  clean      Remove caches, models, figures, processed data"

env:
	conda create -n $(ENV_NAME) python=3.11 -y

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

sample:
	$(PYTHON) -m credit_risk_scoring.data_loading --generate-sample

features:
	$(PYTHON) -m credit_risk_scoring.feature_engineering

train:
	$(PYTHON) -m credit_risk_scoring.train

evaluate:
	$(PYTHON) -m credit_risk_scoring.evaluate

explain:
	$(PYTHON) -m credit_risk_scoring.explain

pipeline: sample features train evaluate explain

test:
	$(PYTHON) -m pytest

app:
	streamlit run app/streamlit_app.py

pdf:
	$(PYTHON) -m credit_risk_scoring.reporting --build-pdf

clean:
	$(PYTHON) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in [pathlib.Path('.pytest_cache'), pathlib.Path('.ruff_cache')]]"
	$(PYTHON) -c "import pathlib; [p.unlink() for p in pathlib.Path('reports/figures').glob('*.png')]"
	$(PYTHON) -c "import pathlib; [p.unlink() for p in pathlib.Path('models').glob('*.pkl')]"
