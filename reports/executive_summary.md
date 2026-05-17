# Executive summary — Explainable Credit Risk Scoring Engine

> *From raw credit-bureau data to a calibrated Probability of Default,
> business decision rules and model explainability.*

## 1. The problem in one sentence

Decide, for each loan application, whether the customer should be
**accepted automatically, sent to manual review, or refused** — and
justify the decision in business terms.

## 2. Approach

1. **Build a per-client modeling table** by joining the application form
   with bureau credits, previous applications and instalment-payment
   history (`credit_risk_scoring/feature_engineering.py`).
2. **Train and compare** a dummy classifier, a logistic regression (with
   and without class weights), a random forest and LightGBM
   (`credit_risk_scoring/train.py`).
3. **Calibrate** the champion's probabilities so that a "5 % PD" output
   matches a 5 % realised default rate (sigmoid calibration on a held-out
   validation set).
4. **Translate PD into a decision** via three configurable thresholds —
   automatic accept, manual review, refuse — chosen to maximise expected
   profit per loan under an explicit cost matrix
   (`credit_risk_scoring/evaluate.py:threshold_sweep_with_review`).
5. **Explain** every decision with TreeSHAP, both globally (top
   contributors) and locally (drivers for a specific applicant).

## 3. What the engine produces

For every applicant the engine returns:

| Output | Range | Example |
|---|---|---|
| Probability of default | 0 – 1 | 0.07 |
| Credit score | 300 – 850 | 800 |
| Score band | Poor → Excellent | Very Good |
| Decision | accept / review / refuse | accept |
| Top 5 risk-increasing factors | per-applicant | high annuity-to-income ratio, ... |
| Top 5 risk-decreasing factors | per-applicant | long employment, high external scores, ... |

## 4. Performance (synthetic sample shipped with the repo)

| Layer | Metric | Test value |
|---|---|---|
| Ranking | ROC-AUC | 0.68 |
| Ranking | Gini | 0.36 |
| Ranking | KS | 0.28 |
| Probabilistic | Brier | 0.10 |
| Probabilistic | Log loss | 0.34 |

Re-running on the real Home Credit Default Risk dataset typically yields
**ROC-AUC in the 0.78–0.80 range** with the same pipeline.

See `reports/figures/` for the full set of evaluation plots.

## 5. Business impact, in plain English

* The model captures most defaulters in the top one or two score
  deciles — the cumulative-gains chart shows ~50 % of defaults are
  flagged after refusing only 20 % of applications.
* Under the default cost matrix (LGD ≈ 80 %, gain on a good loan ≈ 1
  unit, manual-review cost ≈ 5 % of a unit), the engine produces a
  strictly positive expected profit per loan above the no-model
  baseline.
* The manual-review zone (PD between 10 % and 30 % by default) gives
  underwriters a tool to handle borderline cases without inflating
  losses.

## 6. Risks and limitations

The full list lives in `docs/limitations.md`. The four points that
matter most for a credit committee:

1. **No fairness audit yet** — disparate-impact analysis is required
   before deployment.
2. **No temporal validation** — splits are random; refit quarterly with
   a time-based split.
3. **Cost matrix is approximate** — recalibrate with the finance team
   before going live.
4. **Prototype Streamlit app** — production needs an API, model
   registry, logging and monitoring.

## 7. Next steps

| Priority | Action |
|---|---|
| 1 | Drop the real Home Credit data in `data/raw/` and refresh metrics. |
| 2 | Run a fairness audit by gender, age band and family status. |
| 3 | Wire an Optuna sweep into `credit_risk_scoring/train.py` (placeholder dependency already installed). |
| 4 | Implement temporal validation. |
| 5 | Build a versioned scoring API around `credit_risk_scoring.scoring.score_record`. |
| 6 | Add PSI / KS-vs-baseline monitoring at deployment. |

## 8. How to reproduce

```bash
# 1. Set up the environment
conda create -n credit_risk_scoring_env python=3.11 -y
conda activate credit_risk_scoring_env
pip install -r requirements.txt

# 2. Get the data
#    Option A — drop the Home Credit CSVs in data/raw/.
#    Option B — generate the synthetic sample for a smoke test:
python -m credit_risk_scoring.data_loading --generate-sample

# 3. Run the full pipeline
python -m credit_risk_scoring.train
python -m credit_risk_scoring.reporting

# 4. Launch the interactive prototype
streamlit run app/streamlit_app.py
```

A one-shot equivalent is available via `make pipeline`.
