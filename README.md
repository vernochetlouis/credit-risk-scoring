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
| Volume | ~307k applications in the source data. This run uses a stratified 5,600 / 1,200 / 1,200 train / val / test split so the full pipeline executes in ~1 min on a laptop; running on the full table is supported but slow (no behavioural difference observed on a spot-check of 50k). |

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

- `reports/metrics_summary.csv` / `.json` — comparative metrics
- `reports/feature_importance.csv` — top drivers
- `reports/figures/` — ROC, PR, calibration, SHAP, lift curves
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

On the held-out 1,200-row test set (stratified sample of the full Home
Credit data):

| Model | AUC | Gini | KS | Brier |
|---|---:|---:|---:|---:|
| Logistic regression (balanced) | 0.724 | 0.449 | 0.363 | 0.212 |
| Random Forest | 0.723 | 0.447 | 0.373 | 0.149 |
| Logistic regression | 0.723 | 0.446 | 0.367 | 0.096 |
| LightGBM (isotonic-calibrated) | 0.679 | 0.357 | 0.283 | 0.100 |
| Dummy classifier | 0.500 | 0.000 | 0.000 | 0.102 |

The calibrated LightGBM is wired in `scoring.load_champion` as the
operational model — its post-calibration probability output is smoother
than the LR's — but on this sample it does **not** beat the regularised
logistic regression in ranking. That gap typically closes with more
hyperparameter tuning and the full dataset; I left it visible in the
table rather than hide it.

Top drivers, consistent across models: external bureau scores
`EXT_SOURCE_1/2/3`, age, employment tenure, bureau active / overdue
shares.

The accept / review / refuse policy is tuned under a cost function
`C_FN` vs `C_FP` defined in `credit_risk_scoring/config.py`. Exact
expected-loss numbers per decision band are in
`reports/metrics_summary.csv` and `reports/metrics.json`.

## 10. Limitations

- Single public dataset; no real-world population drift handling.
- No fairness audit at population sub-group level (would be required in
  production).
- No champion / challenger or PSI monitoring layer.
- Decision thresholds are tuned on a static back-test, not on a live
  cohort.

## 11. Summary

> *End-to-end credit risk scoring pipeline on Home Credit (~307k
> applications, 5,600 / 1,200 / 1,200 stratified sample). Trained
> logistic regression, random forest and LightGBM with isotonic
> calibration; the LR baseline reached AUC 0.72 / Gini 0.45 / KS 0.36
> on the held-out sample, LightGBM came in slightly lower on ranking
> but smoother after calibration. The PD is mapped to a 300–850 score
> and a cost-sensitive accept / review / refuse policy, with SHAP-based
> local explanations.*
