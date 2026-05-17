"""Centralised configuration for the credit risk scoring pipeline.

All paths and tuneable parameters are defined here. Environment variables
prefixed with ``CREDIT_RISK_`` override the defaults so that nothing is
hard-coded to a specific machine.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional dependency: load .env if present
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - dotenv is optional
    pass


def _project_root() -> Path:
    """Return the absolute path to the project root."""
    return Path(__file__).resolve().parents[1]


def _path_from_env(key: str, default: Path) -> Path:
    value = os.environ.get(key)
    return Path(value).expanduser().resolve() if value else default


def _int_from_env(key: str, default: int) -> int:
    value = os.environ.get(key)
    try:
        return int(value) if value is not None else default
    except ValueError:
        return default


@dataclass(frozen=True)
class Paths:
    """All filesystem locations used by the project."""

    project_root: Path = field(default_factory=_project_root)
    data_raw: Path = field(default_factory=lambda: _path_from_env(
        "CREDIT_RISK_DATA_RAW", _project_root() / "data" / "raw"
    ))
    data_interim: Path = field(default_factory=lambda: _path_from_env(
        "CREDIT_RISK_DATA_INTERIM", _project_root() / "data" / "interim"
    ))
    data_processed: Path = field(default_factory=lambda: _path_from_env(
        "CREDIT_RISK_DATA_PROCESSED", _project_root() / "data" / "processed"
    ))
    models_dir: Path = field(default_factory=lambda: _path_from_env(
        "CREDIT_RISK_MODELS_DIR", _project_root() / "models"
    ))
    figures_dir: Path = field(default_factory=lambda: _path_from_env(
        "CREDIT_RISK_FIGURES_DIR", _project_root() / "reports" / "figures"
    ))
    reports_dir: Path = field(default_factory=lambda: _path_from_env(
        "CREDIT_RISK_REPORTS_DIR", _project_root() / "reports"
    ))
    docs_dir: Path = field(default_factory=lambda: _path_from_env(
        "CREDIT_RISK_DOCS_DIR", _project_root() / "docs"
    ))

    def modeling_table(self) -> Path:
        return self.data_processed / "modeling_table.parquet"

    def metrics_json(self) -> Path:
        return self.reports_dir / "metrics.json"

    def ensure(self) -> None:
        for p in (
            self.data_raw,
            self.data_interim,
            self.data_processed,
            self.models_dir,
            self.figures_dir,
            self.reports_dir,
        ):
            p.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Dataset configuration
# ---------------------------------------------------------------------------

# Expected raw files from the Home Credit Default Risk Kaggle competition.
HOME_CREDIT_FILES: tuple[str, ...] = (
    "application_train.csv",
    "application_test.csv",
    "bureau.csv",
    "bureau_balance.csv",
    "previous_application.csv",
    "installments_payments.csv",
    "credit_card_balance.csv",
    "POS_CASH_balance.csv",
    "HomeCredit_columns_description.csv",
)

KAGGLE_COMPETITION = "home-credit-default-risk"
KAGGLE_DATA_URL = (
    "https://www.kaggle.com/competitions/home-credit-default-risk/data"
)

TARGET_COLUMN = "TARGET"
ID_COLUMN = "SK_ID_CURR"

# Columns reserved for joins / leakage guards — never used as features.
NON_FEATURE_COLUMNS: tuple[str, ...] = (TARGET_COLUMN, ID_COLUMN)


# ---------------------------------------------------------------------------
# Modelling configuration
# ---------------------------------------------------------------------------

RANDOM_STATE: int = _int_from_env("CREDIT_RISK_RANDOM_STATE", 42)
SAMPLE_ROWS: int = _int_from_env("CREDIT_RISK_SAMPLE_ROWS", 8000)

# Train / val / test ratios (sum to 1).
TRAIN_RATIO: float = 0.7
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15

# Default LightGBM parameters — moderate complexity, suitable for tabular data.
LGBM_PARAMS: dict = {
    "objective": "binary",
    "metric": "auc",
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": -1,
    "min_child_samples": 50,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.9,
    "bagging_freq": 5,
    "n_estimators": 400,
    "verbose": -1,
    "random_state": RANDOM_STATE,
}

# Regularised logistic regression baseline.
# scikit-learn >= 1.8 deprecated explicit `penalty=` in favour of `l1_ratio` —
# we keep `C` (inverse regularisation strength) and let the default solver pick
# an L2 penalty (l1_ratio=0).
LOGREG_PARAMS: dict = {
    "C": 0.5,
    "max_iter": 2000,
    "random_state": RANDOM_STATE,
}


# ---------------------------------------------------------------------------
# Business decision thresholds
# ---------------------------------------------------------------------------

# Default Probability-of-Default thresholds for the decision policy.
# These are illustrative defaults — re-calibrate against business KPIs.
DECISION_THRESHOLDS: dict = {
    "accept_max_pd": 0.10,     # below -> automatic acceptance
    "review_max_pd": 0.30,     # between -> manual review zone
    # above review_max_pd -> automatic refusal
}

# Cost matrix used to score decision policies (per loan).
# Positive values = profit, negative = loss.
COST_MATRIX: dict = {
    "accept_good": 1.0,        # interest revenue on a good loan
    "accept_default": -8.0,    # loss given default
    "refuse_good": -0.2,       # opportunity cost
    "refuse_default": 0.0,     # avoided loss
    "review_any": -0.05,       # operational cost per manual review
}

# Score-card mapping: convert PD into a 300-850 credit score (FICO-like).
SCORE_MIN: int = 300
SCORE_MAX: int = 850


# ---------------------------------------------------------------------------
# Public singletons
# ---------------------------------------------------------------------------

PATHS = Paths()


def get_paths() -> Paths:
    """Return the configured Paths instance (project-wide singleton)."""
    return PATHS


__all__ = [
    "PATHS",
    "Paths",
    "get_paths",
    "HOME_CREDIT_FILES",
    "KAGGLE_COMPETITION",
    "KAGGLE_DATA_URL",
    "TARGET_COLUMN",
    "ID_COLUMN",
    "NON_FEATURE_COLUMNS",
    "RANDOM_STATE",
    "SAMPLE_ROWS",
    "TRAIN_RATIO",
    "VAL_RATIO",
    "TEST_RATIO",
    "LGBM_PARAMS",
    "LOGREG_PARAMS",
    "DECISION_THRESHOLDS",
    "COST_MATRIX",
    "SCORE_MIN",
    "SCORE_MAX",
]
