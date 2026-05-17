"""Unit tests for scoring & decision logic."""

from __future__ import annotations

import math

import pytest

from credit_risk_scoring import config, scoring


def test_probability_to_score_bounds() -> None:
    assert scoring.probability_to_score(0.0) == config.SCORE_MAX
    assert scoring.probability_to_score(1.0) == config.SCORE_MIN
    # Probability in (0,1) -> score strictly inside the range.
    score = scoring.probability_to_score(0.5)
    assert config.SCORE_MIN < score < config.SCORE_MAX


def test_probability_to_score_monotonic() -> None:
    """Higher PD -> lower score."""
    a = scoring.probability_to_score(0.05)
    b = scoring.probability_to_score(0.30)
    c = scoring.probability_to_score(0.70)
    assert a > b > c


def test_score_to_band_thresholds() -> None:
    assert scoring.score_to_band(820) == "Excellent"
    assert scoring.score_to_band(750) == "Very Good"
    assert scoring.score_to_band(700) == "Good"
    assert scoring.score_to_band(600) == "Fair"
    assert scoring.score_to_band(550) == "Poor"


def test_decision_from_pd_uses_config_thresholds() -> None:
    accept = config.DECISION_THRESHOLDS["accept_max_pd"] - 0.001
    review = (config.DECISION_THRESHOLDS["accept_max_pd"] + config.DECISION_THRESHOLDS["review_max_pd"]) / 2
    refuse = config.DECISION_THRESHOLDS["review_max_pd"] + 0.001

    assert scoring.decision_from_pd(accept) == "accept"
    assert scoring.decision_from_pd(review) == "review"
    assert scoring.decision_from_pd(refuse) == "refuse"


def test_decision_custom_thresholds() -> None:
    overrides = {"accept_max_pd": 0.05, "review_max_pd": 0.10}
    assert scoring.decision_from_pd(0.04, overrides) == "accept"
    assert scoring.decision_from_pd(0.08, overrides) == "review"
    assert scoring.decision_from_pd(0.12, overrides) == "refuse"


def test_load_champion_returns_model() -> None:
    """End-to-end sanity check: load champion + score a synthetic record."""
    try:
        model, name = scoring.load_champion()
    except FileNotFoundError:
        pytest.skip("Champion model not trained yet — run `python -m credit_risk_scoring.train`.")
    assert name.endswith(".pkl")

    record = {
        "NAME_CONTRACT_TYPE": "Cash loans",
        "CODE_GENDER": "F",
        "NAME_EDUCATION_TYPE": "Higher education",
        "NAME_FAMILY_STATUS": "Married",
        "NAME_INCOME_TYPE": "Working",
        "FLAG_OWN_CAR": "Y",
        "FLAG_OWN_REALTY": "Y",
        "CNT_CHILDREN": 1,
        "CNT_FAM_MEMBERS": 3,
        "AMT_INCOME_TOTAL": 180_000,
        "AMT_CREDIT": 450_000,
        "AMT_ANNUITY": 25_000,
        "AMT_GOODS_PRICE": 400_000,
        "DAYS_BIRTH": -12000,
        "DAYS_EMPLOYED": -3000,
        "REGION_RATING_CLIENT": 2,
        "EXT_SOURCE_1": 0.6,
        "EXT_SOURCE_2": 0.7,
        "EXT_SOURCE_3": 0.5,
    }
    result = scoring.score_record(record, model=model)
    assert 0.0 <= result.probability_of_default <= 1.0
    assert config.SCORE_MIN <= result.credit_score <= config.SCORE_MAX
    assert result.decision in {"accept", "review", "refuse"}
    assert result.band in {"Excellent", "Very Good", "Good", "Fair", "Poor"}
