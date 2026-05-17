"""Scoring helpers used by the Streamlit app and any external integration.

Given a saved pipeline (preprocessor + estimator, optionally calibrated)
this module exposes a thin function-based API:

    * :func:`load_champion` — load the calibrated champion model.
    * :func:`score_record` — score a single applicant (dict-like) and
      return PD, score band, decision.
    * :func:`score_dataframe` — vectorised scoring for a DataFrame.

The decision policy uses the thresholds defined in
:mod:`credit_risk_scoring.config` (``DECISION_THRESHOLDS``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import joblib
import numpy as np
import pandas as pd

from credit_risk_scoring import config, feature_engineering


# Core application-form fields that must always be supplied by the caller.
# Aggregate-derived columns (bureau / installments / previous applications)
# may legitimately be missing for single-record scoring — they will be
# back-filled with NaN and imputed by the preprocessing pipeline.
REQUIRED_APPLICATION_FIELDS: tuple[str, ...] = (
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "CNT_CHILDREN",
    "CNT_FAM_MEMBERS",
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
    "NAME_CONTRACT_TYPE",
    "CODE_GENDER",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_INCOME_TYPE",
)


@dataclass
class ScoringResult:
    probability_of_default: float
    credit_score: int
    decision: str
    band: str
    explanation: str | None = None


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_champion(models_dir: Path | None = None):
    """Load the calibrated champion model.

    Falls back to the uncalibrated LightGBM, then to the logistic regression
    so that the app still works in degraded environments.
    """
    models_dir = models_dir or config.PATHS.models_dir
    for filename in (
        "calibrated_model.pkl",
        "lightgbm_model.pkl",
        "baseline_logistic.pkl",
    ):
        path = models_dir / filename
        if path.exists():
            return joblib.load(path), filename
    raise FileNotFoundError(
        "No trained model found in "
        f"{models_dir}. Run `python -m credit_risk_scoring.train` first."
    )


# ---------------------------------------------------------------------------
# Score / decision conversion
# ---------------------------------------------------------------------------

def probability_to_score(
    pd_value: float,
    score_min: int = config.SCORE_MIN,
    score_max: int = config.SCORE_MAX,
) -> int:
    """Map a probability of default to a 300-850 (FICO-like) score."""
    pd_value = float(np.clip(pd_value, 1e-6, 1 - 1e-6))
    score = score_max - (score_max - score_min) * pd_value
    return int(round(score))


def score_to_band(score: int) -> str:
    """Translate a credit score to a qualitative band."""
    if score >= 800:
        return "Excellent"
    if score >= 740:
        return "Very Good"
    if score >= 670:
        return "Good"
    if score >= 580:
        return "Fair"
    return "Poor"


def decision_from_pd(
    pd_value: float,
    thresholds: Mapping[str, float] | None = None,
) -> str:
    """Apply the accept / review / refuse policy from the config."""
    thr = dict(thresholds or config.DECISION_THRESHOLDS)
    if pd_value < thr["accept_max_pd"]:
        return "accept"
    if pd_value < thr["review_max_pd"]:
        return "review"
    return "refuse"


# ---------------------------------------------------------------------------
# Vectorised scoring
# ---------------------------------------------------------------------------

def _expected_feature_columns(model) -> list[str] | None:
    """Return the feature columns the underlying preprocessor was fit with.

    Falls back to ``None`` when the columns cannot be retrieved — in that
    case ``score_dataframe`` won't try to realign the input.
    """
    inner = model
    # Calibrated wrapper or FrozenEstimator -> drill down.
    for attr in ("estimator", "estimator_"):
        if hasattr(inner, attr):
            candidate = getattr(inner, attr)
            if candidate is not None and candidate is not inner:
                inner = candidate
                break
    if hasattr(inner, "calibrated_classifiers_") and inner.calibrated_classifiers_:
        first = inner.calibrated_classifiers_[0]
        for attr in ("estimator", "estimator_"):
            if hasattr(first, attr):
                inner = getattr(first, attr) or inner
                break
    # Unwrap FrozenEstimator if present
    if hasattr(inner, "estimator") and not hasattr(inner, "named_steps"):
        candidate = inner.estimator
        if candidate is not None:
            inner = candidate
    if hasattr(inner, "named_steps") and "preprocessor" in inner.named_steps:
        pre = inner.named_steps["preprocessor"]
        names = getattr(pre, "feature_names_in_", None)
        if names is not None:
            return list(names)
    return None


def _align_to_schema(df: pd.DataFrame, expected: list[str]) -> pd.DataFrame:
    """Add missing aggregate columns (as NaN) and drop extras to match ``expected``.

    Required application-form fields (see ``REQUIRED_APPLICATION_FIELDS``) are
    *not* silently imputed: if any of them is absent from ``df`` we raise
    ``ValueError``. Only aggregate-derived columns (bureau / installments /
    previous applications) — which are legitimately missing for single-record
    scoring — are back-filled with NaN and handed to the preprocessing
    imputer.
    """
    missing_required = [
        col for col in REQUIRED_APPLICATION_FIELDS
        if col in expected and col not in df.columns
    ]
    if missing_required:
        raise ValueError(
            "Missing required application fields for scoring: "
            f"{missing_required}. Aggregate columns (bureau / installments / "
            "previous applications) may be omitted — they will be imputed."
        )

    aligned = df.copy()
    for col in expected:
        if col not in aligned.columns:
            aligned[col] = np.nan
    return aligned[expected]


def prepare_features_for_model(
    df: pd.DataFrame,
    model=None,
    add_engineered_features: bool = True,
) -> pd.DataFrame:
    """Return the feature matrix expected by ``model``.

    Performs the same alignment as :func:`score_dataframe` but returns the
    raw features instead of scoring them. Useful for callers that need to
    re-use the aligned matrix (e.g. SHAP local explanations).
    """
    if model is None:
        model, _ = load_champion()

    missing_required = [c for c in REQUIRED_APPLICATION_FIELDS if c not in df.columns]
    if missing_required:
        raise ValueError(
            "Missing required application fields for scoring: "
            f"{missing_required}. See credit_risk_scoring.scoring.REQUIRED_APPLICATION_FIELDS."
        )

    enriched = df.copy()
    if add_engineered_features:
        enriched = feature_engineering.add_application_ratios(enriched)
    drop = [c for c in config.NON_FEATURE_COLUMNS if c in enriched.columns]
    X = enriched.drop(columns=drop, errors="ignore")

    expected = _expected_feature_columns(model)
    if expected is not None:
        X = _align_to_schema(X, expected)
    return X


def score_dataframe(
    df: pd.DataFrame,
    model=None,
    add_engineered_features: bool = True,
) -> pd.DataFrame:
    """Return ``df`` enriched with PD, score, decision columns.

    The frame must contain the *raw* application columns
    (``REQUIRED_APPLICATION_FIELDS``). If ``add_engineered_features`` is
    True, the application-level ratios are computed on the fly. Missing
    aggregates (bureau / installments / previous applications) are inserted
    as NaN and imputed by the preprocessing pipeline — so the scoring
    function works for single-record inference as well as for a full batch
    with all joined tables.
    """
    if model is None:
        model, _ = load_champion()

    X = prepare_features_for_model(df, model=model, add_engineered_features=add_engineered_features)

    enriched = df.copy()
    if add_engineered_features:
        enriched = feature_engineering.add_application_ratios(enriched)

    proba = model.predict_proba(X)[:, 1]
    enriched["pd"] = proba
    enriched["credit_score"] = [probability_to_score(p) for p in proba]
    enriched["score_band"] = enriched["credit_score"].map(score_to_band)
    enriched["decision"] = [decision_from_pd(p) for p in proba]
    return enriched


def score_record(
    record: Mapping[str, object],
    model=None,
    add_engineered_features: bool = True,
) -> ScoringResult:
    """Score a single applicant supplied as a mapping (dict-like)."""
    df = pd.DataFrame([dict(record)])
    out = score_dataframe(df, model=model, add_engineered_features=add_engineered_features)
    row = out.iloc[0]
    return ScoringResult(
        probability_of_default=float(row["pd"]),
        credit_score=int(row["credit_score"]),
        decision=str(row["decision"]),
        band=str(row["score_band"]),
    )


__all__ = [
    "ScoringResult",
    "REQUIRED_APPLICATION_FIELDS",
    "load_champion",
    "probability_to_score",
    "score_to_band",
    "decision_from_pd",
    "prepare_features_for_model",
    "score_dataframe",
    "score_record",
]
