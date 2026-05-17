"""Unit tests for the preprocessing & splitting layer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from credit_risk_scoring import config, feature_engineering, preprocessing


def test_stratified_split_shapes(synthetic_raw_dir) -> None:
    df = feature_engineering.build_modeling_table(raw_dir=synthetic_raw_dir)
    split = preprocessing.stratified_split(df)
    n = len(df)
    assert len(split.y_train) + len(split.y_val) + len(split.y_test) == n
    # Stratification preserves the positive rate within a tolerance
    overall_rate = df[config.TARGET_COLUMN].mean()
    assert abs(split.y_train.mean() - overall_rate) < 0.03
    assert abs(split.y_val.mean() - overall_rate) < 0.05
    assert abs(split.y_test.mean() - overall_rate) < 0.05


def test_no_target_leakage_in_features(synthetic_raw_dir) -> None:
    df = feature_engineering.build_modeling_table(raw_dir=synthetic_raw_dir)
    split = preprocessing.stratified_split(df)
    assert config.TARGET_COLUMN not in split.X_train.columns
    assert config.ID_COLUMN not in split.X_train.columns


def test_invalid_ratios_rejected() -> None:
    table = pd.DataFrame(
        {
            "SK_ID_CURR": range(20),
            "TARGET": [0, 1] * 10,
            "AMT_INCOME_TOTAL": np.random.rand(20) * 1e5 + 1,
            "AMT_CREDIT": np.random.rand(20) * 1e5 + 1,
            "CODE_GENDER": ["M"] * 10 + ["F"] * 10,
        }
    )
    with pytest.raises(ValueError):
        preprocessing.stratified_split(table, train_ratio=0.5, val_ratio=0.4, test_ratio=0.2)


def test_preprocessor_handles_missing_values(synthetic_raw_dir) -> None:
    df = feature_engineering.build_modeling_table(raw_dir=synthetic_raw_dir)
    split = preprocessing.stratified_split(df)
    pre = preprocessing.build_preprocessor(split.numeric_columns, split.categorical_columns)
    pre.fit(split.X_train)
    transformed = pre.transform(split.X_val)
    # No NaN should remain after imputation
    assert not np.isnan(np.asarray(transformed)).any()


def test_categorical_unknown_value_does_not_raise(synthetic_raw_dir) -> None:
    """One-hot must tolerate categories unseen during fit."""
    df = feature_engineering.build_modeling_table(raw_dir=synthetic_raw_dir)
    split = preprocessing.stratified_split(df)
    pre = preprocessing.build_preprocessor(split.numeric_columns, split.categorical_columns)
    pre.fit(split.X_train)
    perturbed = split.X_val.copy()
    if split.categorical_columns:
        col = split.categorical_columns[0]
        perturbed.loc[perturbed.index[:5], col] = "BRAND_NEW_VALUE"
    pre.transform(perturbed)  # must not raise
