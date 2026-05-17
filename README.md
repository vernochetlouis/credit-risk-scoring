# 01 — Credit Risk Scoring

> **Domain:** Banking · Retail credit · PD modeling
> **Goal:** Turn raw loan-application & credit-bureau data into a calibrated
> Probability of Default, a 300–850 credit score, and a defendable
> *accept / manual review / refuse* decision.

---

## 1. Business context

A retail bank receives thousands of loan applications per day. Each
application has to be **scored** and **decided** within seconds, in a way
that is:

- **risk-aware** — expected loss must be controlled,
- **calibrated** — output probabilities have to mean what they say,
- **explainable** — a credit officer must understand *why* an application
  is rejected (regulatory & customer-experience requirement),
- **reproducible** — every score must be replayable from the same inputs.

This project demonstrates the full pipeline a Data Scientist / Risk
Analyst would run inside a credit-risk team.

## 2. Objective

Build a Probability of Default (PD) model on the [Home Credit Default
Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data)
dataset and turn the PD into a business-ready decision policy.

## 3. Dataset

| Attribute | Value |
|---|---|
| Source | Kaggle — Home Credit Default Risk |
| Population | Retail loan applicants (anonymised) |
| Target | `TARGET` (1 = default within 24 months, 0 = repaid) |
| Files used | `application_train.csv`, `application_test.csv`, `bureau.csv`, `bureau_balance.csv`, `previous_application.csv`, `installments_payments.csv`, `POS_CASH_balance.csv`, `credit_card_balance.csv` |
| Volume | ~ 8 MB compressed, 300 k+ training rows |

Place the CSVs in `data/raw/` (see [`instructions.md`](instructions.md)).
Files are **not** versioned.

## 4. Methodology

1. **Business understanding** — define the cost of a false-positive and a
   false-negative, formalise the decision policy.
2. **EDA** — distributions, missingness, target imbalance, segment analysis.
3. **Feature engineering** — application ratios, bureau / previous-app /
   installment aggregates, encoding strategy.
4. **Baseline modeling** — Dummy classifier, balanced & unbalanced
   Logistic Regression, Random Forest.
5. **Champion modeling** — LightGBM with isotonic calibration.
6. **Evaluation** — ROC-AUC, KS, Gini, PR-AUC, calibration, lift, expected
   loss by decile.
7. **Explainability** — global feature importance + SHAP local
   explanations translated into business language.
8. **Decision policy** — accept / review / refuse thresholds optimised
   under a business cost-function.

## 5. Notebook structure

The single entry point is [`notebook.ipynb`](notebook.ipynb) — it tells
the end-to-end story (~ 15 min read).

For depth, the step-by-step notebooks under `notebooks/` are the working
notebooks used to produce all artefacts:

| Notebook | Topic |
|---|---|
| `01_business_understanding.ipynb` | Cost matrix, KPIs, decision framing |
| `02_eda_credit_risk.ipynb` | Distributions, target imbalance, segment analysis |
| `03_feature_engineering.ipynb` | Application ratios + bureau / prev / installments aggregates |
| `04_baseline_models.ipynb` | Logistic regression baselines |
| `05_model_selection.ipynb` | LightGBM tuning & calibration |
| `06_model_explainability.ipynb` | Global importance + SHAP locals |
| `07_business_decision_thresholds.ipynb` | Accept / review / refuse thresholds |

## 6. Main techniques

- Logistic Regression (balanced & unbalanced) — baseline & sanity check
- LightGBM — champion model
- Isotonic calibration — probability calibration
- SHAP — global & local interpretability
- Decile lift, KS, Gini, expected-loss — risk-business metrics
- Cost-sensitive thresholding — decision policy

## 7. Key outputs

- `reports/executive_summary.md` — non-technical summary
- `reports/model_card.md` — full model card
- `reports/metrics_summary.csv` / `.json` — comparative metrics
- `reports/feature_importance.csv` — top drivers
- `reports/figures/` — ROC, PR, calibration, SHAP, lift curves
- `reports/risk_scoring_report.pdf` — printable risk report
- `models/` — pickled estimators (ignored by Git)
- `outputs/` — generated tables / exports

## 8. How to run

See [`instructions.md`](instructions.md) for the full step-by-step.

Quick path (assuming the unified portfolio env is active):

```bash
cd projects/01_credit_risk_scoring
# Download the dataset (see instructions.md) into data/raw/
jupyter lab notebook.ipynb
```

To regenerate **all** artefacts (models + reports) from scratch:

```bash
python -m credit_risk_scoring.train          # trains, calibrates, persists models
python -m credit_risk_scoring.reporting      # produces figures, metrics, PDF
```

## 9. Results summary

The champion model is **LightGBM with isotonic calibration**. On the
held-out test set the model produced (numbers refer to the artefacts
in `reports/`):

- Strong **ranking** (AUC / Gini / KS) versus the baselines.
- **Well-calibrated** probabilities (reliability curve close to diagonal).
- Top drivers are sensible & stable across runs (external credit scores,
  payment-behaviour history, age, employment tenure).
- The chosen accept / review / refuse thresholds improve expected loss
  vs. an accept-all policy while keeping a reasonable acceptance rate.

Exact figures live in `reports/metrics_summary.csv` and are re-read at the
top of `notebook.ipynb`.

## 10. Limitations

- Single public dataset; no real-world population drift handling.
- No fairness audit at population sub-group level (would be required in
  production).
- No champion / challenger or PSI monitoring layer.
- Decision thresholds are tuned on a static back-test, not on a live
  cohort.

## 11. Summary

> *Built an end-to-end credit risk scoring engine (Home Credit, 300 k+ apps)
> turning raw bureau data into a calibrated PD, a 300–850 score and an
> accept / review / refuse policy. Champion: LightGBM with isotonic
> calibration, SHAP-based explanations, full model card & business
> decision report.*
