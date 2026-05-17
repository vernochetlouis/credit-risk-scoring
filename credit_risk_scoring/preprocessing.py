"""Preprocessing: train/val/test split, imputation, encoding, scaling.

All transformers are fit on the *training* set only — the validation and
test sets are transformed with statistics learned from train to avoid
leakage. The Pipeline returned by :func:`build_preprocessor` is therefore
safe to persist and re-use at scoring time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from credit_risk_scoring import config


@dataclass
class SplitData:
    """Bundle of train/val/test arrays plus feature metadata."""

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    feature_columns: list[str]
    numeric_columns: list[str]
    categorical_columns: list[str]
    id_train: pd.Series
    id_val: pd.Series
    id_test: pd.Series


def split_features_target(
    modeling_table: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return ``X``, ``y`` and the SK_ID_CURR series."""
    y = modeling_table[config.TARGET_COLUMN].astype(int)
    ids = modeling_table[config.ID_COLUMN]
    drop_cols = [c for c in config.NON_FEATURE_COLUMNS if c in modeling_table.columns]
    X = modeling_table.drop(columns=drop_cols)
    return X, y, ids


def stratified_split(
    modeling_table: pd.DataFrame,
    train_ratio: float | None = None,
    val_ratio: float | None = None,
    test_ratio: float | None = None,
    random_state: int | None = None,
) -> SplitData:
    """Three-way stratified split with consistent ratios."""
    tr = train_ratio if train_ratio is not None else config.TRAIN_RATIO
    vr = val_ratio if val_ratio is not None else config.VAL_RATIO
    te = test_ratio if test_ratio is not None else config.TEST_RATIO
    rs = random_state if random_state is not None else config.RANDOM_STATE

    if not np.isclose(tr + vr + te, 1.0):
        raise ValueError(f"train+val+test must sum to 1, got {tr + vr + te:.3f}")

    X, y, ids = split_features_target(modeling_table)

    # First split out the test set, then split train+val.
    X_temp, X_test, y_temp, y_test, id_temp, id_test = train_test_split(
        X, y, ids, test_size=te, stratify=y, random_state=rs
    )
    val_size_within_temp = vr / (tr + vr)
    X_train, X_val, y_train, y_val, id_train, id_val = train_test_split(
        X_temp,
        y_temp,
        id_temp,
        test_size=val_size_within_temp,
        stratify=y_temp,
        random_state=rs,
    )

    numeric_columns = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = [c for c in X_train.columns if c not in numeric_columns]

    return SplitData(
        X_train=X_train.reset_index(drop=True),
        X_val=X_val.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_train=y_train.reset_index(drop=True),
        y_val=y_val.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
        feature_columns=X_train.columns.tolist(),
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        id_train=id_train.reset_index(drop=True),
        id_val=id_val.reset_index(drop=True),
        id_test=id_test.reset_index(drop=True),
    )


def build_preprocessor(
    numeric_columns: list[str],
    categorical_columns: list[str],
    *,
    scale: bool = True,
) -> ColumnTransformer:
    """Return a ColumnTransformer.

    Numeric columns: median imputation (+ optional scaling).
    Categorical columns: most-frequent imputation + one-hot encoding.

    Set ``scale=False`` for tree-based models (LightGBM/XGBoost), where
    scaling adds nothing and breaks built-in NaN handling.
    """
    numeric_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(steps=numeric_steps)

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_columns),
            ("cat", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def expanded_feature_names(
    preprocessor: ColumnTransformer,
) -> list[str]:
    """Return the column names produced by the fitted preprocessor."""
    if hasattr(preprocessor, "get_feature_names_out"):
        return list(preprocessor.get_feature_names_out())
    raise RuntimeError("Fit the preprocessor before requesting feature names")


__all__ = [
    "SplitData",
    "split_features_target",
    "stratified_split",
    "build_preprocessor",
    "expanded_feature_names",
]
