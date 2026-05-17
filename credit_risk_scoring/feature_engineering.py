"""Feature engineering for the credit risk scoring pipeline.

This module turns the Home Credit relational tables into a flat per-client
modeling table. Every aggregate is computed *only on data available before the
application decision* — no future-looking columns — to avoid data leakage.

The produced features mirror those listed in the project specification:

    * Financial ratios on the application form.
    * Bureau aggregates (active / closed / total / overdue credits, debt).
    * Previous-application aggregates (acceptance / refusal / amounts).
    * Installment-payment behaviour (late payments, paid/due ratio).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from credit_risk_scoring import config, data_loading
from credit_risk_scoring.utils import get_logger

LOGGER = get_logger(__name__)


# ---------------------------------------------------------------------------
# Application-level ratios
# ---------------------------------------------------------------------------

def add_application_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Add business ratios computed from the application form."""
    out = df.copy()

    # Safe divisions: replace 0 / NaN denominator with NaN to avoid inf.
    out["credit_to_income_ratio"] = _safe_div(out["AMT_CREDIT"], out["AMT_INCOME_TOTAL"])
    out["annuity_to_income_ratio"] = _safe_div(out["AMT_ANNUITY"], out["AMT_INCOME_TOTAL"])
    out["goods_price_to_credit_ratio"] = _safe_div(out["AMT_GOODS_PRICE"], out["AMT_CREDIT"])
    out["income_per_child"] = _safe_div(out["AMT_INCOME_TOTAL"], out["CNT_CHILDREN"].fillna(0) + 1)
    out["income_per_family_member"] = _safe_div(out["AMT_INCOME_TOTAL"], out["CNT_FAM_MEMBERS"])
    # DAYS_BIRTH / DAYS_EMPLOYED are negative -> ratio is between 0 and 1.
    out["employment_to_age_ratio"] = _safe_div(out["DAYS_EMPLOYED"], out["DAYS_BIRTH"])
    out["credit_term"] = _safe_div(out["AMT_ANNUITY"], out["AMT_CREDIT"])

    # Age in years (positive number, business-friendly).
    out["age_years"] = (-out["DAYS_BIRTH"] / 365.25).round(2)
    out["years_employed"] = (-out["DAYS_EMPLOYED"] / 365.25).clip(lower=0).round(2)

    return out


# ---------------------------------------------------------------------------
# Bureau aggregates
# ---------------------------------------------------------------------------

def aggregate_bureau(bureau: pd.DataFrame) -> pd.DataFrame:
    """Per-client aggregates over the credit-bureau table."""
    if bureau.empty:
        return pd.DataFrame(columns=["SK_ID_CURR"]).set_index("SK_ID_CURR")

    bureau = bureau.copy()
    is_active = (bureau["CREDIT_ACTIVE"] == "Active").astype(int)
    is_closed = (bureau["CREDIT_ACTIVE"] == "Closed").astype(int)
    is_overdue = (bureau["CREDIT_DAY_OVERDUE"].fillna(0) > 0).astype(int)
    bureau["_is_active"] = is_active
    bureau["_is_closed"] = is_closed
    bureau["_is_overdue"] = is_overdue

    agg = bureau.groupby("SK_ID_CURR").agg(
        bureau_n_credits=("SK_ID_BUREAU", "count"),
        bureau_n_active=("_is_active", "sum"),
        bureau_n_closed=("_is_closed", "sum"),
        bureau_n_overdue=("_is_overdue", "sum"),
        bureau_total_debt=("AMT_CREDIT_SUM_DEBT", "sum"),
        bureau_total_credit=("AMT_CREDIT_SUM", "sum"),
        bureau_mean_credit=("AMT_CREDIT_SUM", "mean"),
        bureau_max_overdue=("AMT_CREDIT_SUM_OVERDUE", "max"),
        bureau_mean_days_credit=("DAYS_CREDIT", "mean"),
    )

    agg["bureau_active_share"] = _safe_div(agg["bureau_n_active"], agg["bureau_n_credits"])
    agg["bureau_overdue_share"] = _safe_div(agg["bureau_n_overdue"], agg["bureau_n_credits"])
    agg["bureau_debt_to_credit"] = _safe_div(agg["bureau_total_debt"], agg["bureau_total_credit"])
    return agg


# ---------------------------------------------------------------------------
# Previous-application aggregates
# ---------------------------------------------------------------------------

def aggregate_previous_application(prev: pd.DataFrame) -> pd.DataFrame:
    if prev.empty:
        return pd.DataFrame(columns=["SK_ID_CURR"]).set_index("SK_ID_CURR")

    prev = prev.copy()
    prev["_is_approved"] = (prev["NAME_CONTRACT_STATUS"] == "Approved").astype(int)
    prev["_is_refused"] = (prev["NAME_CONTRACT_STATUS"] == "Refused").astype(int)
    prev["_is_canceled"] = (prev["NAME_CONTRACT_STATUS"] == "Canceled").astype(int)
    prev["_amount_gap"] = prev["AMT_APPLICATION"] - prev["AMT_CREDIT"]

    agg = prev.groupby("SK_ID_CURR").agg(
        prev_n_applications=("SK_ID_PREV", "count"),
        prev_n_approved=("_is_approved", "sum"),
        prev_n_refused=("_is_refused", "sum"),
        prev_n_canceled=("_is_canceled", "sum"),
        prev_mean_amount_asked=("AMT_APPLICATION", "mean"),
        prev_mean_amount_gap=("_amount_gap", "mean"),
        prev_min_days_decision=("DAYS_DECISION", "max"),  # closest to today
    )
    agg["prev_acceptance_rate"] = _safe_div(agg["prev_n_approved"], agg["prev_n_applications"])
    agg["prev_refusal_rate"] = _safe_div(agg["prev_n_refused"], agg["prev_n_applications"])
    return agg


# ---------------------------------------------------------------------------
# Installments-payments aggregates
# ---------------------------------------------------------------------------

def aggregate_installments(installments: pd.DataFrame) -> pd.DataFrame:
    if installments.empty:
        return pd.DataFrame(columns=["SK_ID_CURR"]).set_index("SK_ID_CURR")

    inst = installments.copy()
    inst["_dpd"] = (inst["DAYS_ENTRY_PAYMENT"] - inst["DAYS_INSTALMENT"]).clip(lower=0)
    inst["_is_late"] = (inst["_dpd"] > 0).astype(int)
    inst["_payment_ratio"] = _safe_div(inst["AMT_PAYMENT"], inst["AMT_INSTALMENT"])

    agg = inst.groupby("SK_ID_CURR").agg(
        installments_count=("NUM_INSTALMENT_NUMBER", "count"),
        installments_mean_dpd=("_dpd", "mean"),
        installments_max_dpd=("_dpd", "max"),
        installments_n_late=("_is_late", "sum"),
        installments_payment_ratio_mean=("_payment_ratio", "mean"),
        installments_payment_ratio_std=("_payment_ratio", "std"),
    )
    agg["installments_late_share"] = _safe_div(agg["installments_n_late"], agg["installments_count"])
    return agg


# ---------------------------------------------------------------------------
# Master pipeline
# ---------------------------------------------------------------------------

def build_modeling_table(raw_dir: Path | None = None) -> pd.DataFrame:
    """Assemble the per-client modeling table from all available raw files."""
    raw_dir = raw_dir or config.PATHS.data_raw

    LOGGER.info("Building modeling table from %s", raw_dir)
    application = data_loading.load_table("application_train", raw_dir=raw_dir)
    application = add_application_ratios(application)

    # Optional tables — be tolerant of missing files (useful for test sandboxes).
    parts: list[pd.DataFrame] = []
    for fname, fn in [
        ("bureau.csv", aggregate_bureau),
        ("previous_application.csv", aggregate_previous_application),
        ("installments_payments.csv", aggregate_installments),
    ]:
        path = raw_dir / fname
        if not path.exists():
            LOGGER.warning("Optional file %s missing — skipping aggregate", fname)
            continue
        df = pd.read_csv(path, low_memory=False)
        parts.append(fn(df))

    merged = application.set_index(config.ID_COLUMN)
    for agg in parts:
        merged = merged.join(agg, how="left")

    merged = merged.reset_index()
    LOGGER.info("Modeling table shape: %s", merged.shape)
    return merged


def save_modeling_table(df: pd.DataFrame, path: Path | None = None) -> Path:
    """Persist the modeling table in Parquet."""
    path = path or config.PATHS.modeling_table()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    LOGGER.info("Saved modeling table to %s", path)
    return path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_div(numerator, denominator):
    """Elementwise division that returns NaN when the denominator is 0/NaN."""
    num = pd.Series(numerator).astype(float) if not isinstance(numerator, pd.Series) else numerator.astype(float)
    den = pd.Series(denominator).astype(float) if not isinstance(denominator, pd.Series) else denominator.astype(float)
    den = den.replace({0: np.nan})
    return num / den


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def main() -> int:
    config.PATHS.ensure()
    df = build_modeling_table()
    save_modeling_table(df)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
