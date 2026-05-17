# Modeling choices

This document records the design decisions taken during model development
so that they can be reviewed, challenged and reproduced.

## 1. Problem framing

* **Task** — binary classification, `TARGET ∈ {0, 1}`.
* **Output of interest** — calibrated probability of default (PD), not a
  hard class. Decisions are derived from the PD via configurable
  thresholds.
* **Population** — applicants who passed upstream eligibility checks (the
  scope of the Home Credit dataset).

## 2. Train / validation / test split

* **Ratios** — 70 / 15 / 15.
* **Stratification** — on `TARGET` to preserve the positive rate
  (~8 % on real data) across splits.
* **Random state** — pinned to `config.RANDOM_STATE` (default 42) for
  reproducibility.
* **Why three splits, not cross-validation?** We need an out-of-sample
  set on which to fit the calibration layer that is *also* disjoint from
  the test set used for the headline metrics. With one CV loop this is
  fiddly to get right; a clean 3-way split is more transparent.

## 3. Preprocessing

* **Numeric variables** — median imputation. Plus standard scaling for
  linear models; raw values for tree models (LightGBM / RandomForest
  handle NaN natively, scaling adds nothing).
* **Categorical variables** — most-frequent imputation, one-hot encoding,
  `handle_unknown="ignore"` so that unseen categories at scoring time do
  not crash the pipeline.
* **All steps live in a `sklearn.Pipeline`** so the same transformations
  apply at training, validation and scoring time — protects against
  leakage.

## 4. Models trained

| Model | Role | Notes |
|---|---|---|
| `DummyClassifier(strategy="prior")` | Sanity baseline | Should land at ROC-AUC = 0.5. |
| Logistic Regression | Linear baseline, regulator-friendly | `C=0.5`, L2. |
| Logistic Regression (balanced) | Same with `class_weight="balanced"` | Useful for highly imbalanced subsets. |
| Random Forest | Non-linear baseline | 200 trees, balanced class weights. |
| LightGBM | Champion candidate | Default tuning, see `credit_risk_scoring/config.py:LGBM_PARAMS`. |
| LightGBM (calibrated) | Production candidate | Sigmoid calibration on the validation set. |

LightGBM was chosen as the champion because:

* It handles missing values natively.
* It is fast enough to retrain on the full dataset on a laptop.
* It produces TreeSHAP values quickly for explainability.
* It is well-documented and well-supported in banks (PMML / Treelite).

## 5. Calibration

Tree-based models tend to produce probabilities that are pushed towards
0 and 1. We wrap the champion in a
`sklearn.calibration.CalibratedClassifierCV(method="sigmoid")` fitted on
the validation set. This (a) preserves the ranking and (b) re-maps scores
to actual default rates so that thresholds like *"accept if PD < 10 %"*
have a business interpretation.

scikit-learn 1.8 removed the `cv="prefit"` shortcut; we use the new
`sklearn.frozen.FrozenEstimator` wrapper instead (with a fall-back to the
legacy API for older versions).

## 6. Decision policy

Configurable in `credit_risk_scoring/config.py:DECISION_THRESHOLDS`. The default policy
is a three-zone scheme:

* PD < `accept_max_pd` → automatic acceptance.
* `accept_max_pd` ≤ PD < `review_max_pd` → manual review.
* PD ≥ `review_max_pd` → automatic refusal.

The policy is independent of the model — operations can re-tune the
thresholds without retraining.

## 7. Cost matrix

The cost matrix in `credit_risk_scoring/config.py:COST_MATRIX` is the business knob used
to score thresholds and policies (in `credit_risk_scoring/evaluate.py:threshold_sweep`).
Values are unit-less and only their *relative* magnitude matters. The
defaults reflect a typical consumer-loan economics:

| Decision | Reality | Coefficient |
|---|---|---|
| Accept | Good | +1.0 |
| Accept | Default | −8.0 |
| Refuse | Good | −0.2 |
| Refuse | Default | 0.0 |
| Manual review | — | −0.05 |

Plug your own values in `config.COST_MATRIX` and re-run
`python -m credit_risk_scoring.reporting --build-figures` to refresh every plot.

## 8. Score band

PD is mapped to a 300–850 score à la FICO with
`score_max - (score_max - score_min) * PD`. Bands (`Excellent`, `Very
Good`, `Good`, `Fair`, `Poor`) are taken from common industry use. They
are presentation-layer choices — the model only operates on the PD.

## 9. Explainability

* **Global** — feature importance from LightGBM, plus SHAP summary plot on
  a 500-row sample of the validation set.
* **Local** — TreeSHAP values for the calibrated model, rendered as a
  short business-friendly text in `credit_risk_scoring/explain.py:explanation_to_text`.
* **Linear fall-back** — when the champion is not tree-based, we use
  `shap.LinearExplainer` against the preprocessed feature matrix.

## 10. Reproducibility

* Random seeds: NumPy, Python `random`, and (if installed) PyTorch.
* Pinned versions in `requirements.txt`.
* All paths driven by environment variables (`CREDIT_RISK_*`) so that the
  pipeline can run inside CI, in a Docker image or on a remote training
  box without code changes.
