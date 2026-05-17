# Project 01 — Credit Risk Scoring · Run instructions

## 1. Prerequisites

- Python 3.11
- The unified portfolio environment **`ds_finance_portfolio_env`** activated
  (see `docs/environment_setup.md` at the repo root).
- A Kaggle account (free) to download the Home Credit dataset.

## 2. Download the dataset

This project uses the public
[Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data)
competition data.

Two options:

### Option A — Kaggle CLI

```bash
# from anywhere
kaggle competitions download -c home-credit-default-risk -p projects/01_credit_risk_scoring/data/raw/
cd projects/01_credit_risk_scoring/data/raw/
unzip home-credit-default-risk.zip
rm home-credit-default-risk.zip
```

### Option B — manual

1. Visit the competition page and accept its rules.
2. Download the following CSVs:
   - `application_train.csv`
   - `application_test.csv`
   - `bureau.csv`
   - `bureau_balance.csv`
   - `previous_application.csv`
   - `installments_payments.csv`
   - `POS_CASH_balance.csv`
   - `credit_card_balance.csv`
3. Place them under `projects/01_credit_risk_scoring/data/raw/`.

## 3. Run the notebook

```bash
cd projects/01_credit_risk_scoring
jupyter lab notebook.ipynb
```

`notebook.ipynb` is the master narrative. Run cells top-to-bottom.

## 4. Optional — regenerate all artefacts

```bash
# from projects/01_credit_risk_scoring/
python -m credit_risk_scoring.feature_engineering   # build modeling table
python -m credit_risk_scoring.train                 # train + calibrate + save models
python -m credit_risk_scoring.evaluate              # metrics
python -m credit_risk_scoring.explain               # SHAP
python -m credit_risk_scoring.reporting             # figures + PDF
```

Or use the existing `Makefile`:

```bash
make all
```

## 5. Where things live

| Path | Content |
|---|---|
| `data/raw/` | downloaded CSVs (not versioned) |
| `data/processed/` | `modeling_table.parquet` (not versioned) |
| `credit_risk_scoring/` | importable Python pipeline |
| `notebooks/` | detailed step-by-step notebooks |
| `models/` | pickled estimators (not versioned) |
| `reports/` | metrics, model card, executive summary, figures, PDF |
| `outputs/` | additional exports (not versioned by default) |
| `app/streamlit_app.py` | optional interactive prototype |

## 6. Troubleshooting

- **Kernel not found in Jupyter** — run
  `python -m ipykernel install --user --name ds_finance_portfolio_env`.
- **OOM on feature engineering** — process the bureau & previous-app
  tables in chunks; see `credit_risk_scoring/feature_engineering.py`.
- **Missing files** — make sure all 8 CSVs from step 2 are inside
  `data/raw/`.

## 7. What NOT to do

- Do **not** use `QPE_QC_env`. This portfolio uses a dedicated env.
- Do **not** commit anything from `data/raw/` or `models/`.
- Do **not** hardcode absolute paths — all paths are relative to the
  project root (`projects/01_credit_risk_scoring/`).
