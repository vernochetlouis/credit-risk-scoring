# Data dictionary

This document describes every input file expected in `data/raw/` and every
engineered feature produced by `credit_risk_scoring/feature_engineering.py`.

Source: Home Credit Default Risk competition
(<https://www.kaggle.com/competitions/home-credit-default-risk/data>).

## 1. Raw tables

### 1.1 `application_{train,test}.csv`

Loan-level records — one row per loan application.

| Column | Type | Description |
|---|---|---|
| `SK_ID_CURR` | int | Unique loan id (join key). |
| `TARGET` | int (train only) | 1 = client had payment difficulties; 0 otherwise. |
| `NAME_CONTRACT_TYPE` | str | Cash loans / Revolving loans. |
| `CODE_GENDER` | str | M / F / XNA. |
| `NAME_EDUCATION_TYPE` | str | Education level. |
| `NAME_FAMILY_STATUS` | str | Family status. |
| `NAME_INCOME_TYPE` | str | Source of income. |
| `CNT_CHILDREN` | int | Number of children. |
| `CNT_FAM_MEMBERS` | int | Household size. |
| `AMT_INCOME_TOTAL` | float | Client's income. |
| `AMT_CREDIT` | float | Loan amount. |
| `AMT_ANNUITY` | float | Annual annuity (loan payment). |
| `AMT_GOODS_PRICE` | float | Price of the goods for the loan. |
| `DAYS_BIRTH` | int | Age in days relative to application (negative). |
| `DAYS_EMPLOYED` | int | Employment seniority in days (negative). |
| `EXT_SOURCE_1/2/3` | float | Anonymised credit scores from external sources. |

### 1.2 `bureau.csv`

Credit-bureau records of past loans, regardless of provider.

| Column | Description |
|---|---|
| `SK_ID_CURR` | Loan id (foreign key to applications). |
| `SK_ID_BUREAU` | Unique credit id. |
| `CREDIT_ACTIVE` | Status (`Active`, `Closed`, `Sold`). |
| `DAYS_CREDIT` | Days before application when the credit was opened. |
| `CREDIT_DAY_OVERDUE` | Days overdue at the date of application. |
| `AMT_CREDIT_SUM` | Credit amount. |
| `AMT_CREDIT_SUM_DEBT` | Current outstanding debt. |
| `AMT_CREDIT_SUM_OVERDUE` | Overdue amount. |
| `CREDIT_TYPE` | Consumer / Card / Mortgage etc. |

### 1.3 `bureau_balance.csv`

Monthly balance of each bureau credit.

### 1.4 `previous_application.csv`

Previous loan applications submitted to Home Credit.

| Column | Description |
|---|---|
| `SK_ID_PREV` | Previous application id. |
| `NAME_CONTRACT_STATUS` | `Approved`, `Refused`, `Canceled`, `Unused offer`. |
| `AMT_APPLICATION` | Amount requested. |
| `AMT_CREDIT` | Amount granted (≤ requested). |
| `DAYS_DECISION` | Days before current application the decision was made. |

### 1.5 `installments_payments.csv`

Repayment history of previous Home Credit loans.

| Column | Description |
|---|---|
| `DAYS_INSTALMENT` | Scheduled payment date. |
| `DAYS_ENTRY_PAYMENT` | Actual payment date. |
| `AMT_INSTALMENT` | Amount due. |
| `AMT_PAYMENT` | Amount paid. |

### 1.6 `credit_card_balance.csv`, `POS_CASH_balance.csv`

Monthly snapshots of credit card / POS-cash loans. Not used directly in the
v0 modeling table — they are available for further feature engineering.

### 1.7 `HomeCredit_columns_description.csv`

Official column descriptions; we ship a stripped-down synthetic version
when the real data is unavailable.

## 2. Engineered features

### 2.1 Application-level ratios (`add_application_ratios`)

| Feature | Formula | Rationale |
|---|---|---|
| `credit_to_income_ratio` | `AMT_CREDIT / AMT_INCOME_TOTAL` | Leverage. |
| `annuity_to_income_ratio` | `AMT_ANNUITY / AMT_INCOME_TOTAL` | Debt service ratio. |
| `goods_price_to_credit_ratio` | `AMT_GOODS_PRICE / AMT_CREDIT` | Down payment proxy. |
| `income_per_child` | `AMT_INCOME_TOTAL / (CNT_CHILDREN + 1)` | Disposable income per dependent. |
| `income_per_family_member` | `AMT_INCOME_TOTAL / CNT_FAM_MEMBERS` | Household income. |
| `employment_to_age_ratio` | `DAYS_EMPLOYED / DAYS_BIRTH` | Employment stability. |
| `credit_term` | `AMT_ANNUITY / AMT_CREDIT` | Effective interest+amortisation rate. |
| `age_years` | `-DAYS_BIRTH / 365.25` | Age in years (positive). |
| `years_employed` | `-DAYS_EMPLOYED / 365.25` | Employment seniority. |

`_safe_div` returns `NaN` when the denominator is 0 or missing — no `+inf`.

### 2.2 Bureau aggregates (`aggregate_bureau`)

Group by `SK_ID_CURR`:

| Feature | Aggregation |
|---|---|
| `bureau_n_credits` | count of bureau credits |
| `bureau_n_active` | count where `CREDIT_ACTIVE == "Active"` |
| `bureau_n_closed` | count where `CREDIT_ACTIVE == "Closed"` |
| `bureau_n_overdue` | count where `CREDIT_DAY_OVERDUE > 0` |
| `bureau_total_debt` | sum of `AMT_CREDIT_SUM_DEBT` |
| `bureau_total_credit` | sum of `AMT_CREDIT_SUM` |
| `bureau_mean_credit` | mean of `AMT_CREDIT_SUM` |
| `bureau_max_overdue` | max of `AMT_CREDIT_SUM_OVERDUE` |
| `bureau_mean_days_credit` | mean of `DAYS_CREDIT` |
| `bureau_active_share` | active / total |
| `bureau_overdue_share` | overdue / total |
| `bureau_debt_to_credit` | total debt / total credit |

### 2.3 Previous-application aggregates (`aggregate_previous_application`)

| Feature | Description |
|---|---|
| `prev_n_applications` | count of prior applications |
| `prev_n_approved` / `prev_acceptance_rate` | approval count / share |
| `prev_n_refused` / `prev_refusal_rate` | refusal count / share |
| `prev_n_canceled` | cancellation count |
| `prev_mean_amount_asked` | mean `AMT_APPLICATION` |
| `prev_mean_amount_gap` | mean `AMT_APPLICATION - AMT_CREDIT` |
| `prev_min_days_decision` | most recent decision (max of `DAYS_DECISION`) |

### 2.4 Installment-payment aggregates (`aggregate_installments`)

| Feature | Description |
|---|---|
| `installments_count` | number of past installments |
| `installments_mean_dpd` | mean days past due (≥ 0) |
| `installments_max_dpd` | max days past due |
| `installments_n_late` / `installments_late_share` | late count / share |
| `installments_payment_ratio_mean` | mean `AMT_PAYMENT / AMT_INSTALMENT` |
| `installments_payment_ratio_std` | volatility of payment ratio |

## 3. Leakage controls

Only features available *before* the application decision are used:

* No future-looking columns from `installments_payments` or
  `credit_card_balance`.
* No re-encoded variants of `TARGET`.
* Imputation / scaling fit on the **train** split only and applied to
  validation / test via `sklearn.Pipeline`.
* No one-hot encoder seen-categories drift: `handle_unknown="ignore"`
  silently encodes unseen categories as the all-zero vector.

## 4. Single-record scoring schema

When scoring a single applicant (e.g. via the Streamlit app), the bureau /
installments aggregates are not available. `credit_risk_scoring/scoring.py:score_dataframe`
detects the schema of the training preprocessor and fills the missing
aggregate columns with `NaN` — the imputer fitted at training time then
fills them with the train-set median (numeric) or mode (categorical),
so the model still produces a coherent prediction.
