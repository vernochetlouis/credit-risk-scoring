"""Training pipeline.

Steps performed:

    1. Load the modeling table from ``data/processed`` (build it on the fly
       if it is missing).
    2. Stratified train/val/test split with consistent random state.
    3. Train baseline models (Dummy, Logistic Regression — vanilla and
       class-weighted), an ensemble baseline (Random Forest) and a champion
       LightGBM model.
    4. Calibrate the champion's probabilities (sigmoid by default).
    5. Persist every model, the preprocessing pipeline and the metadata.
    6. Compute evaluation metrics on the validation and test sets and save
       them under ``reports/metrics.json``.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from credit_risk_scoring import config, evaluate, feature_engineering, preprocessing
from credit_risk_scoring.utils import get_logger, set_global_seed, write_json

LOGGER = get_logger(__name__)


def load_or_build_modeling_table() -> pd.DataFrame:
    """Load the cached modeling table, rebuilding it if the raw data is fresher.

    The parquet cache is invalidated automatically when any CSV in
    ``data/raw/`` was modified more recently than the cache — protects
    against running on stale features after the user re-generated or
    re-downloaded the raw data.
    """
    path = config.PATHS.modeling_table()
    raw_dir = config.PATHS.data_raw

    if path.exists():
        cache_mtime = path.stat().st_mtime
        raw_csv_mtimes = [p.stat().st_mtime for p in raw_dir.glob("*.csv")]
        if raw_csv_mtimes and max(raw_csv_mtimes) > cache_mtime:
            LOGGER.info("Raw data is fresher than cache — rebuilding modeling table")
        else:
            LOGGER.info("Loading existing modeling table from %s", path)
            return pd.read_parquet(path)
    else:
        LOGGER.info("Modeling table not found — building it from raw data")

    df = feature_engineering.build_modeling_table()
    feature_engineering.save_modeling_table(df, path)
    return df


def _wrap(preprocessor, estimator) -> Pipeline:
    """Build a fresh Pipeline.

    The preprocessor is cloned so that two pipelines never share a fitted
    state — a precaution against subtle bugs if someone later trains them on
    different ``X``.
    """
    return Pipeline(steps=[("preprocessor", clone(preprocessor)), ("model", estimator)])


def _build_lightgbm():
    try:
        from lightgbm import LGBMClassifier  # type: ignore

        return LGBMClassifier(**config.LGBM_PARAMS)
    except Exception as exc:
        LOGGER.warning("LightGBM unavailable (%s) — falling back to GradientBoosting", exc)
        from sklearn.ensemble import GradientBoostingClassifier

        return GradientBoostingClassifier(random_state=config.RANDOM_STATE)


def train_all(
    split: preprocessing.SplitData,
) -> dict[str, Pipeline]:
    """Train every model on the supplied split. Returns a dict name -> pipeline."""
    pre_scaled = preprocessing.build_preprocessor(
        split.numeric_columns, split.categorical_columns, scale=True
    )
    pre_tree = preprocessing.build_preprocessor(
        split.numeric_columns, split.categorical_columns, scale=False
    )

    models: dict[str, Pipeline] = {}

    LOGGER.info("Training DummyClassifier")
    models["dummy"] = _wrap(pre_scaled, DummyClassifier(strategy="prior")).fit(
        split.X_train, split.y_train
    )

    LOGGER.info("Training Logistic Regression (vanilla)")
    models["logreg"] = _wrap(
        pre_scaled, LogisticRegression(**config.LOGREG_PARAMS)
    ).fit(split.X_train, split.y_train)

    LOGGER.info("Training Logistic Regression (class-balanced)")
    models["logreg_balanced"] = _wrap(
        pre_scaled,
        LogisticRegression(**{**config.LOGREG_PARAMS, "class_weight": "balanced"}),
    ).fit(split.X_train, split.y_train)

    LOGGER.info("Training Random Forest")
    models["random_forest"] = _wrap(
        pre_tree,
        RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_leaf=20,
            n_jobs=-1,
            class_weight="balanced",
            random_state=config.RANDOM_STATE,
        ),
    ).fit(split.X_train, split.y_train)

    LOGGER.info("Training LightGBM (champion candidate)")
    models["lightgbm"] = _wrap(pre_tree, _build_lightgbm()).fit(
        split.X_train, split.y_train
    )

    LOGGER.info("Calibrating champion (LightGBM) on validation set")
    models["lightgbm_calibrated"] = _calibrate(
        models["lightgbm"], split.X_val, split.y_val, method="sigmoid"
    )

    return models


def _calibrate(pipeline: Pipeline, X_val, y_val, *, method: str = "sigmoid") -> CalibratedClassifierCV:
    """Wrap a fitted pipeline in a calibration layer using the validation set.

    scikit-learn 1.8 removed ``cv="prefit"``; the replacement is to wrap the
    already-fitted estimator in :class:`sklearn.frozen.FrozenEstimator`.
    """
    try:
        from sklearn.frozen import FrozenEstimator  # sklearn >= 1.6

        frozen = FrozenEstimator(pipeline)
        calibrated = CalibratedClassifierCV(estimator=frozen, method=method)
    except Exception:
        # Older sklearn: fall back to the legacy 'prefit' string.
        calibrated = CalibratedClassifierCV(estimator=pipeline, method=method, cv="prefit")
    calibrated.fit(X_val, y_val)
    return calibrated


def evaluate_all(models: dict, split: preprocessing.SplitData) -> dict:
    """Evaluate every model on validation AND test.

    The calibrated champion is *fit* on the validation set, so reporting
    its validation metrics would be optimistic. We omit those and only
    keep its (truly held-out) test metrics. Other models keep both.
    """
    payload: dict[str, dict] = {}
    for name, model in models.items():
        proba_test = _proba(model, split.X_test)
        res_test = evaluate.evaluate_model(split.y_test, proba_test)
        entry: dict = {
            "test": res_test.metrics,
            "confusion_test": res_test.confusion,
        }
        if name == "lightgbm_calibrated":
            entry["note"] = "Validation set was used for calibration — no validation metrics reported."
        else:
            proba_val = _proba(model, split.X_val)
            res_val = evaluate.evaluate_model(split.y_val, proba_val)
            entry["validation"] = res_val.metrics
        payload[name] = entry
    return payload


def _proba(model, X) -> np.ndarray:
    """Return the positive-class probability vector."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        # Squash to [0,1] via logistic for models without predict_proba.
        from scipy.special import expit  # type: ignore

        return expit(model.decision_function(X))
    return model.predict(X).astype(float)


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_models(models: dict, models_dir: Path | None = None) -> dict[str, Path]:
    models_dir = models_dir or config.PATHS.models_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    name_map = {
        "logreg": "baseline_logistic.pkl",
        "logreg_balanced": "baseline_logistic_balanced.pkl",
        "random_forest": "random_forest.pkl",
        "lightgbm": "lightgbm_model.pkl",
        "lightgbm_calibrated": "calibrated_model.pkl",
        "dummy": "dummy_classifier.pkl",
    }
    for name, model in models.items():
        path = models_dir / name_map.get(name, f"{name}.pkl")
        joblib.dump(model, path)
        paths[name] = path
        LOGGER.info("Saved %s -> %s", name, path)
    return paths


def save_split_metadata(split: preprocessing.SplitData, path: Path) -> None:
    """Persist columns / dtypes so that scoring can rebuild compatible inputs."""
    meta = {
        "feature_columns": split.feature_columns,
        "numeric_columns": split.numeric_columns,
        "categorical_columns": split.categorical_columns,
        "n_train": int(len(split.y_train)),
        "n_val": int(len(split.y_val)),
        "n_test": int(len(split.y_test)),
        "positive_rate_train": float(split.y_train.mean()),
    }
    write_json(path, meta)


# ---------------------------------------------------------------------------
# Pipeline entry-point
# ---------------------------------------------------------------------------

def run_pipeline() -> dict:
    """Top-level wrapper: build features, train, evaluate, persist."""
    config.PATHS.ensure()
    set_global_seed(config.RANDOM_STATE)

    table = load_or_build_modeling_table()
    split = preprocessing.stratified_split(table)
    LOGGER.info(
        "Train/Val/Test sizes: %d / %d / %d (positives: %.2f%%)",
        len(split.y_train),
        len(split.y_val),
        len(split.y_test),
        100 * split.y_train.mean(),
    )

    models = train_all(split)
    metrics = evaluate_all(models, split)

    save_models(models)
    save_split_metadata(split, config.PATHS.reports_dir / "split_metadata.json")
    write_json(config.PATHS.metrics_json(), metrics)

    LOGGER.info("Metrics written to %s", config.PATHS.metrics_json())
    return metrics


def main() -> int:
    run_pipeline()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = ["run_pipeline", "train_all", "evaluate_all", "save_models"]
