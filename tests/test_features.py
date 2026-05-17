"""Unit tests for the feature engineering layer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from credit_risk_scoring import feature_engineering as fe


def test_application_ratios_present(application_df: pd.DataFrame) -> None:
    out = fe.add_application_ratios(application_df)
    expected = {
        "credit_to_income_ratio",
        "annuity_to_income_ratio",
        "goods_price_to_credit_ratio",
        "income_per_child",
        "income_per_family_member",
        "employment_to_age_ratio",
        "credit_term",
        "age_years",
        "years_employed",
    }
    assert expected.issubset(out.columns)


def test_ratios_have_expected_signs(application_df: pd.DataFrame) -> None:
    out = fe.add_application_ratios(application_df)
    # AMT_INCOME_TOTAL > 0 => credit_to_income_ratio > 0
    assert (out["credit_to_income_ratio"].dropna() > 0).all()
    # annuity_to_income should be < credit_to_income (annuity << credit)
    diff = out["credit_to_income_ratio"].dropna() - out["annuity_to_income_ratio"].dropna()
    assert (diff > 0).mean() > 0.95


def test_zero_income_returns_nan() -> None:
    df = pd.DataFrame(
        {
            "AMT_INCOME_TOTAL": [0.0, 50000.0],
            "AMT_CREDIT": [10000.0, 100000.0],
            "AMT_ANNUITY": [1000.0, 5000.0],
            "AMT_GOODS_PRICE": [9000.0, 95000.0],
            "CNT_CHILDREN": [0, 2],
            "CNT_FAM_MEMBERS": [1, 4],
            "DAYS_BIRTH": [-10000, -15000],
            "DAYS_EMPLOYED": [-500, -3000],
        }
    )
    out = fe.add_application_ratios(df)
    assert pd.isna(out.loc[0, "credit_to_income_ratio"])
    assert out.loc[1, "credit_to_income_ratio"] == pytest.approx(2.0)


def test_bureau_aggregates(synthetic_raw_dir) -> None:
    bureau = pd.read_csv(synthetic_raw_dir / "bureau.csv")
    agg = fe.aggregate_bureau(bureau)
    assert "bureau_n_credits" in agg.columns
    assert "bureau_active_share" in agg.columns
    # Active share must be in [0, 1]
    valid = agg["bureau_active_share"].dropna()
    assert ((valid >= 0) & (valid <= 1)).all()


def test_installments_aggregates(synthetic_raw_dir) -> None:
    inst = pd.read_csv(synthetic_raw_dir / "installments_payments.csv")
    agg = fe.aggregate_installments(inst)
    assert "installments_late_share" in agg.columns
    assert (agg["installments_late_share"].dropna() >= 0).all()


def test_build_modeling_table(synthetic_raw_dir) -> None:
    df = fe.build_modeling_table(raw_dir=synthetic_raw_dir)
    assert "TARGET" in df.columns
    assert "SK_ID_CURR" in df.columns
    assert df["SK_ID_CURR"].is_unique
    # Engineered ratios should be present
    assert "credit_to_income_ratio" in df.columns
    # Bureau aggregates should be merged (left join -> may have NaN)
    assert "bureau_n_credits" in df.columns
