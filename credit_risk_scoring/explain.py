"""Model explainability: global feature importance and local SHAP explanations.

Designed to work both with tree models (LightGBM / RandomForest) where the
TreeExplainer is fast and exact, and with linear models where we fall back to
coefficient-based explanations.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless backend — safe for batch runs and CI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from credit_risk_scoring import config
from credit_risk_scoring.utils import get_logger

LOGGER = get_logger(__name__)


@dataclass
class LocalExplanation:
    feature_names: list[str]
    contributions: np.ndarray
    base_value: float
    prediction: float


# ---------------------------------------------------------------------------
# Helpers to unwrap calibrated / pipeline models
# ---------------------------------------------------------------------------

def _unwrap(model) -> tuple[Pipeline, Any]:
    """Return ``(pipeline_or_estimator, leaf_estimator)``.

    Handles raw Pipelines, ``CalibratedClassifierCV`` wrappers and the
    sklearn 1.6+ ``FrozenEstimator`` indirection used during calibration.
    """
    inner = model
    # Drill through CalibratedClassifierCV.
    if hasattr(model, "estimator") and getattr(model, "calibrated_classifiers_", None):
        inner = model.estimator if model.estimator is not None else model.calibrated_classifiers_[0].estimator

    # FrozenEstimator wraps another estimator under `.estimator` without a
    # `named_steps` attribute — unwrap until we reach a Pipeline or leaf.
    for _ in range(3):
        if isinstance(inner, Pipeline):
            break
        if hasattr(inner, "estimator") and inner.estimator is not None and inner.estimator is not inner:
            inner = inner.estimator
            continue
        break

    if isinstance(inner, Pipeline):
        leaf = inner.named_steps.get("model", None) or list(inner.named_steps.values())[-1]
        return inner, leaf
    return inner, inner


def _transform_features(pipeline: Pipeline, X: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Apply the preprocessor and return (matrix, feature_names)."""
    if not isinstance(pipeline, Pipeline) or "preprocessor" not in pipeline.named_steps:
        return X.values, list(X.columns)
    pre = pipeline.named_steps["preprocessor"]
    matrix = pre.transform(X)
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    try:
        names = list(pre.get_feature_names_out())
    except Exception:
        names = [f"f{i}" for i in range(matrix.shape[1])]
    return matrix, names


# ---------------------------------------------------------------------------
# Global importance
# ---------------------------------------------------------------------------

def global_feature_importance(
    model,
    X_sample: pd.DataFrame,
    top_n: int = 25,
) -> pd.DataFrame:
    """Return a DataFrame of feature -> importance (descending)."""
    pipeline, leaf = _unwrap(model)
    matrix, names = _transform_features(pipeline, X_sample)
    if hasattr(leaf, "feature_importances_"):
        importance = np.asarray(leaf.feature_importances_)
    elif hasattr(leaf, "coef_"):
        importance = np.abs(np.asarray(leaf.coef_)).reshape(-1)
    else:
        LOGGER.warning("Estimator has no feature_importances_/coef_ — using zeros")
        importance = np.zeros(matrix.shape[1])
    if importance.shape[0] != len(names):
        # Fallback when preprocessor + estimator features misalign.
        names = [f"feature_{i}" for i in range(importance.shape[0])]
    df = (
        pd.DataFrame({"feature": names, "importance": importance})
        .sort_values("importance", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return df


# ---------------------------------------------------------------------------
# SHAP-based explanations
# ---------------------------------------------------------------------------

def shap_values_sample(
    model,
    X_sample: pd.DataFrame,
    background_size: int = 200,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Compute SHAP values for ``X_sample``.

    Returns ``(shap_values, feature_names, transformed_X)``.
    """
    import shap  # local import to keep cold start fast

    pipeline, leaf = _unwrap(model)
    matrix, names = _transform_features(pipeline, X_sample)

    if _is_tree_model(leaf):
        explainer = shap.TreeExplainer(leaf)
        values = explainer.shap_values(matrix)
        if isinstance(values, list):
            values = values[1] if len(values) > 1 else values[0]
    else:
        bg = matrix[: min(background_size, matrix.shape[0])]
        explainer = shap.LinearExplainer(leaf, bg, feature_names=names)
        values = explainer.shap_values(matrix)

    return np.asarray(values), names, matrix


def save_shap_summary(
    model,
    X_sample: pd.DataFrame,
    out_path: Path | None = None,
    *,
    title: str = "SHAP summary",
) -> Path:
    """Persist a SHAP bar+beeswarm summary chart."""
    import shap  # local import

    out_path = out_path or (config.PATHS.figures_dir / "shap_summary.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    values, names, matrix = shap_values_sample(model, X_sample)

    plt.figure(figsize=(10, 7))
    shap.summary_plot(values, matrix, feature_names=names, show=False)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return out_path


def local_explanation(
    model,
    record: pd.DataFrame | pd.Series,
    top_n: int = 8,
) -> LocalExplanation:
    """Return a SHAP-based local explanation for a single record."""
    import shap  # local import

    if isinstance(record, pd.Series):
        record = record.to_frame().T

    pipeline, leaf = _unwrap(model)
    matrix, names = _transform_features(pipeline, record)

    if _is_tree_model(leaf):
        explainer = shap.TreeExplainer(leaf)
        sv = explainer.shap_values(matrix)
        if isinstance(sv, list):
            sv = sv[1] if len(sv) > 1 else sv[0]
        base = explainer.expected_value
        if isinstance(base, (list, np.ndarray)):
            base = float(np.atleast_1d(base)[-1])
    else:
        # Use the same single row as background — coefficient-based explainer.
        explainer = shap.LinearExplainer(leaf, matrix, feature_names=names)
        sv = explainer.shap_values(matrix)
        base = float(np.atleast_1d(explainer.expected_value)[-1])

    contributions = np.asarray(sv).reshape(-1)
    proba = float(model.predict_proba(record)[:, 1][0])
    return LocalExplanation(
        feature_names=names,
        contributions=contributions,
        base_value=float(base),
        prediction=proba,
    )


def explanation_to_text(explanation: LocalExplanation, top_n: int = 5) -> str:
    """Translate a local SHAP explanation into a short business-friendly summary."""
    pairs = list(zip(explanation.feature_names, explanation.contributions))
    pairs.sort(key=lambda x: x[1])
    decreasers = pairs[:top_n]
    increasers = sorted(pairs, key=lambda x: -x[1])[:top_n]
    lines = [f"Predicted PD = {explanation.prediction:.2%}.", ""]
    lines.append("Top factors increasing the risk:")
    for name, contrib in increasers:
        if contrib <= 0:
            break
        lines.append(f"  • {name}: +{contrib:.3f}")
    lines.append("")
    lines.append("Top factors decreasing the risk:")
    for name, contrib in decreasers:
        if contrib >= 0:
            break
        lines.append(f"  • {name}: {contrib:.3f}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------

def _is_tree_model(estimator) -> bool:
    name = type(estimator).__name__
    return any(
        token in name
        for token in (
            "LGBMClassifier",
            "LGBMRegressor",
            "XGB",
            "RandomForest",
            "ExtraTrees",
            "GradientBoosting",
            "HistGradientBoosting",
            "DecisionTree",
        )
    )


# ---------------------------------------------------------------------------
# CLI entry-point — generates the default SHAP summary plot
# ---------------------------------------------------------------------------

def main() -> int:
    """Standalone explainability run: regenerate SHAP summary from saved artefacts."""
    import joblib

    from credit_risk_scoring import preprocessing
    from credit_risk_scoring.train import load_or_build_modeling_table

    LOGGER.info("Loading champion model and modeling table")
    model_path = config.PATHS.models_dir / "lightgbm_model.pkl"
    if not model_path.exists():
        LOGGER.error("Model not found at %s — run `python -m credit_risk_scoring.train` first", model_path)
        return 1
    model = joblib.load(model_path)
    table = load_or_build_modeling_table()
    split = preprocessing.stratified_split(table)

    out = save_shap_summary(model, split.X_val.head(500))
    LOGGER.info("SHAP summary saved to %s", out)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "LocalExplanation",
    "global_feature_importance",
    "shap_values_sample",
    "save_shap_summary",
    "local_explanation",
    "explanation_to_text",
]
