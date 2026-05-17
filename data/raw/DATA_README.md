# `data/raw/` — Home Credit Default Risk dataset

This directory is **empty by design** — no data is shipped with the
repository. The pipeline will look for the files listed below before
running.

## 1. Manual download (recommended)

1. Open the competition page:
   <https://www.kaggle.com/competitions/home-credit-default-risk/data>
2. Sign in to Kaggle and accept the competition rules.
3. Click *Download all*. You will get an archive
   `home-credit-default-risk.zip` (~700 MB compressed, ~2.5 GB extracted).
4. Extract the archive directly inside this folder. After extraction you
   should see the files below sitting next to this README:

```
data/raw/
├── application_train.csv
├── application_test.csv
├── bureau.csv
├── bureau_balance.csv
├── previous_application.csv
├── installments_payments.csv
├── credit_card_balance.csv
├── POS_CASH_balance.csv
└── HomeCredit_columns_description.csv
```

5. Run the pipeline:

```bash
python -m credit_risk_scoring.train          # train every model on the real data
python -m credit_risk_scoring.reporting      # rebuild figures and the PDF report
```

## 2. Automated download via the Kaggle API (optional)

Requires an active Kaggle account with the competition rules accepted.

1. Generate an API token in your Kaggle account settings (you will get a
   `kaggle.json` file).
2. Place it at `~/.kaggle/kaggle.json` (or
   `%USERPROFILE%\.kaggle\kaggle.json` on Windows). Do **not** commit
   this file — it is already covered by the project's `.gitignore`.
3. Restrict its permissions:

```bash
chmod 600 ~/.kaggle/kaggle.json   # Linux / macOS only
```

4. Trigger the download:

```bash
python -m credit_risk_scoring.data_loading --try-kaggle
```

The CLI prints the status (`success: True / False`).

## 3. No data? Smoke-test the pipeline with synthetic data

If you cannot download the real data right now, you can still run the
whole pipeline end-to-end on a small synthetic sample that mimics the
Home Credit schema:

```bash
python -m credit_risk_scoring.data_loading --generate-sample
python -m credit_risk_scoring.train
python -m credit_risk_scoring.reporting
```

The synthetic dataset is **schema-compatible but easier than the real
data** — metrics on it are not comparable to public Kaggle leaderboard
scores.

## 4. Privacy notice

The Home Credit dataset contains anonymised customer data. By
downloading it you accept the Kaggle competition rules. The files
listed above are explicitly excluded from version control via
`.gitignore` — do not commit them.

## 5. File sizes (uncompressed, approximate)

| File | Rows | Size |
|---|---:|---:|
| `application_train.csv` | 307,511 | 167 MB |
| `application_test.csv` | 48,744 | 26 MB |
| `bureau.csv` | 1,716,428 | 175 MB |
| `bureau_balance.csv` | 27,299,925 | 376 MB |
| `previous_application.csv` | 1,670,214 | 405 MB |
| `installments_payments.csv` | 13,605,401 | 723 MB |
| `credit_card_balance.csv` | 3,840,312 | 421 MB |
| `POS_CASH_balance.csv` | 10,001,358 | 360 MB |
| `HomeCredit_columns_description.csv` | 220 | 38 KB |
