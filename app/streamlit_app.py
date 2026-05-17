"""Streamlit prototype for the Explainable Credit Risk Scoring Engine.

Launch with::

    streamlit run app/streamlit_app.py

The app loads the calibrated champion model from ``models/`` and lets the
user simulate a loan application. It returns:

* the predicted probability of default (PD);
* a 300-850 credit score and qualitative band;
* the automatic decision under the configured thresholds;
* a short SHAP-based explanation in plain language.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Make ``src`` importable when launched from the repo root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from credit_risk_scoring import config, scoring  # noqa: E402
from credit_risk_scoring.explain import explanation_to_text, local_explanation  # noqa: E402


st.set_page_config(
    page_title="Credit Risk Scoring Engine",
    page_icon="💳",
    layout="wide",
)

st.title("Explainable Credit Risk Scoring Engine")
st.markdown(
    "This prototype is built on the Home Credit Default Risk schema. "
    "Adjust the applicant profile in the sidebar and the engine returns a "
    "calibrated Probability of Default (PD), a 300-850 credit score and an "
    "automatic decision with an explanation."
)


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading champion model …")
def _load_model():
    return scoring.load_champion()


try:
    model, model_name = _load_model()
except FileNotFoundError:
    st.error(
        "No trained model found in `models/`. "
        "Run `python -m credit_risk_scoring.train` first (or `make pipeline`)."
    )
    st.stop()


# ---------------------------------------------------------------------------
# Sidebar — applicant profile
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Applicant profile")

    contract_type = st.selectbox(
        "Contract type", ["Cash loans", "Revolving loans"]
    )
    code_gender = st.selectbox("Gender", ["F", "M"])
    education = st.selectbox(
        "Education",
        [
            "Secondary / secondary special",
            "Higher education",
            "Incomplete higher",
            "Lower secondary",
            "Academic degree",
        ],
    )
    family = st.selectbox(
        "Family status",
        ["Married", "Single / not married", "Civil marriage", "Separated", "Widow"],
    )
    income_type = st.selectbox(
        "Income type",
        ["Working", "Pensioner", "Commercial associate", "State servant", "Unemployed"],
    )
    own_car = st.selectbox("Owns a car?", ["N", "Y"])
    own_realty = st.selectbox("Owns real estate?", ["Y", "N"])

    st.divider()
    age = st.slider("Age (years)", 19, 80, 35)
    years_employed = st.slider("Years employed", 0, 45, 5)
    region_rating = st.selectbox("Region rating (1=best)", [1, 2, 3], index=1)

    st.divider()
    income = st.number_input("Annual income (€)", min_value=5_000, max_value=2_000_000, value=80_000, step=1000)
    credit = st.number_input("Loan amount (€)", min_value=1_000, max_value=2_000_000, value=250_000, step=1000)
    annuity = st.number_input("Annual annuity (€)", min_value=500, max_value=300_000, value=15_000, step=500)
    goods_price = st.number_input("Goods price (€)", min_value=1_000, max_value=2_000_000, value=230_000, step=1000)
    cnt_children = st.number_input("Number of children", min_value=0, max_value=12, value=1)
    cnt_fam_members = st.number_input("Household size", min_value=1, max_value=15, value=3)

    st.divider()
    st.caption("External scores (0-1, lower is riskier)")
    ext1 = st.slider("EXT_SOURCE_1", 0.0, 1.0, 0.55, 0.01)
    ext2 = st.slider("EXT_SOURCE_2", 0.0, 1.0, 0.60, 0.01)
    ext3 = st.slider("EXT_SOURCE_3", 0.0, 1.0, 0.50, 0.01)


# ---------------------------------------------------------------------------
# Build the record expected by the scoring pipeline
# ---------------------------------------------------------------------------

record = {
    "NAME_CONTRACT_TYPE": contract_type,
    "CODE_GENDER": code_gender,
    "NAME_EDUCATION_TYPE": education,
    "NAME_FAMILY_STATUS": family,
    "NAME_INCOME_TYPE": income_type,
    "FLAG_OWN_CAR": own_car,
    "FLAG_OWN_REALTY": own_realty,
    "CNT_CHILDREN": int(cnt_children),
    "CNT_FAM_MEMBERS": int(cnt_fam_members),
    "AMT_INCOME_TOTAL": float(income),
    "AMT_CREDIT": float(credit),
    "AMT_ANNUITY": float(annuity),
    "AMT_GOODS_PRICE": float(goods_price),
    "DAYS_BIRTH": int(-age * 365),
    "DAYS_EMPLOYED": int(-years_employed * 365),
    "REGION_RATING_CLIENT": int(region_rating),
    "EXT_SOURCE_1": float(ext1),
    "EXT_SOURCE_2": float(ext2),
    "EXT_SOURCE_3": float(ext3),
}


# ---------------------------------------------------------------------------
# Score & display
# ---------------------------------------------------------------------------

result = scoring.score_record(record, model=model)

col1, col2, col3 = st.columns(3)
col1.metric("Probability of default", f"{result.probability_of_default:.2%}")
col2.metric("Credit score", f"{result.credit_score}")
col3.metric("Decision", result.decision.upper())

st.markdown(
    f"**Score band:** {result.band}  \n"
    f"**Champion model:** `{model_name}`  \n"
    f"**Decision thresholds:** "
    f"accept < {config.DECISION_THRESHOLDS['accept_max_pd']:.0%}, "
    f"refuse ≥ {config.DECISION_THRESHOLDS['review_max_pd']:.0%}"
)


# ---------------------------------------------------------------------------
# Local explanation
# ---------------------------------------------------------------------------

with st.expander("Why this score? — SHAP explanation"):
    try:
        aligned = scoring.prepare_features_for_model(pd.DataFrame([record]), model=model)
        expl = local_explanation(model, aligned)
        st.code(explanation_to_text(expl), language="text")
    except Exception as exc:  # pragma: no cover - explanation is best-effort
        st.warning(f"Could not generate SHAP explanation: {exc}")


# ---------------------------------------------------------------------------
# Computed ratios
# ---------------------------------------------------------------------------

with st.expander("Engineered ratios used by the model"):
    from credit_risk_scoring import feature_engineering as fe

    ratios = fe.add_application_ratios(pd.DataFrame([record])).iloc[0]
    show = [
        "credit_to_income_ratio",
        "annuity_to_income_ratio",
        "goods_price_to_credit_ratio",
        "income_per_child",
        "income_per_family_member",
        "employment_to_age_ratio",
        "credit_term",
        "age_years",
        "years_employed",
    ]
    st.dataframe(
        ratios.loc[show]
        .rename("value")
        .to_frame()
        .style.format("{:,.3f}"),
        use_container_width=True,
    )


st.caption(
    "Prototype only — predictions are based on a model trained on the Home Credit "
    "Default Risk dataset and should not be used for actual lending decisions."
)
