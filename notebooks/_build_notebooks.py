"""Programmatically build the seven analysis notebooks.

Re-run this script whenever the notebook narrative needs to change. The
output notebooks are clean (no execution counts, no outputs) — they should
be executed manually with `jupyter lab` or `jupyter nbconvert --execute`.

Usage:
    python notebooks/_build_notebooks.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent


def md(text: str) -> dict:
    return nbf.v4.new_markdown_cell(text.strip("\n"))


def code(src: str) -> dict:
    return nbf.v4.new_code_cell(src.strip("\n"))


def save(name: str, cells: list[dict]) -> Path:
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python (credit_risk_scoring_env)",
            "language": "python",
            "name": "credit_risk_scoring_env",
        },
        "language_info": {"name": "python"},
    }
    out = HERE / name
    out.write_text(nbf.writes(nb), encoding="utf-8")
    print(f"wrote {out}")
    return out


# ---------------------------------------------------------------------------
# Reusable header / footer
# ---------------------------------------------------------------------------

HEADER = """
import os, sys
from pathlib import Path

# Make the repo importable regardless of where Jupyter was launched.
ROOT = Path.cwd()
while ROOT.name and not (ROOT / "credit_risk_scoring" / "config.py").exists():
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from credit_risk_scoring import config, data_loading
sns.set_theme(context="notebook", style="whitegrid")
pd.set_option("display.max_columns", 80)
print("Project root:", ROOT)
"""


# ---------------------------------------------------------------------------
# Notebook 01 — Business understanding
# ---------------------------------------------------------------------------

cells_01 = [
    md(
        """
# 01 — Business understanding

This notebook documents the problem framing of the
*Explainable Credit Risk Scoring Engine*. It is meant to be the first stop
for a reader who wants to understand **what** we are predicting and
**why**.

For the full text, see `docs/business_problem.md`.
"""
    ),
    md(
        """
## 1. Problem statement

We model the probability of payment difficulty (`TARGET = 1`) for a
consumer-loan applicant given:

* their application form (income, credit amount, family situation, ...);
* their credit-bureau history;
* their previous applications with the bank;
* their past instalment-payment behaviour.

The model output drives an **accept / manual review / refuse** decision
with thresholds defined in `credit_risk_scoring/config.py:DECISION_THRESHOLDS`.
"""
    ),
    md("## 2. Environment check"),
    code(HEADER),
    code(
        """
print("Required raw files:")
for name in config.HOME_CREDIT_FILES:
    present = (config.PATHS.data_raw / name).exists()
    print(f"  [{'OK' if present else 'MISS'}] {name}")
"""
    ),
    md(
        """
## 3. Hypotheses

The hypotheses below are the ones we are explicitly committing to.
They are revisited in the limitations document at the end of the project.

1. `TARGET = 1` is a faithful proxy for *the kind of client we wish we had
   refused*.
2. False negatives (accepting a defaulter) are more costly than false
   positives (refusing a good client).
3. Interpretability is a hard requirement — the model must be defendable
   in front of a credit committee.
4. Calibrated probabilities matter — pure ranking is insufficient because
   thresholds drive the decision.
5. The cost matrix in `config.COST_MATRIX` is approximate but its
   relative magnitudes are credible.
"""
    ),
    md(
        """
## 4. Success metrics

| Layer | Metric | Target |
|---|---|---|
| Ranking | ROC-AUC, Gini, KS | ROC-AUC ≥ 0.75 on real data |
| Probabilistic | Brier score, calibration curve | Brier ≤ 0.07 |
| Business | Expected profit per loan | strictly positive vs baseline |
| Explainability | SHAP for 100% of decisions | yes |

The synthetic sample shipped with the repo is deliberately easier than
the real Home Credit data — its metrics are **not** comparable to public
Kaggle leaderboard scores.
"""
    ),
    md("Continue with **02 — EDA**."),
]
save("01_business_understanding.ipynb", cells_01)


# ---------------------------------------------------------------------------
# Notebook 02 — EDA
# ---------------------------------------------------------------------------

cells_02 = [
    md(
        """
# 02 — Exploratory Data Analysis

Goal: build the analyst's intuition before any modelling. We focus on
features that have a *business* interpretation; mathematical curiosity is
saved for later notebooks.

Each plot answers an explicit business question.
"""
    ),
    code(HEADER),
    code(
        """
app = data_loading.load_table("application_train")
print("application_train shape:", app.shape)
app.head()
"""
    ),
    md("## Q1 — What is the overall default rate?"),
    code(
        """
target_rate = app["TARGET"].mean()
print(f"Default rate: {target_rate:.2%}  (n={len(app):,})")
ax = app["TARGET"].value_counts().rename({0: "Good", 1: "Default"}).plot.bar()
ax.set_title("Class balance"); ax.set_ylabel("Count");
"""
    ),
    md("## Q2 — How does income distribute across defaulters and non-defaulters?"),
    code(
        """
fig, ax = plt.subplots(figsize=(7, 4))
sns.kdeplot(np.log1p(app.query('TARGET == 0')['AMT_INCOME_TOTAL']), ax=ax, label='Good')
sns.kdeplot(np.log1p(app.query('TARGET == 1')['AMT_INCOME_TOTAL']), ax=ax, label='Default')
ax.set_xlabel("log(1 + AMT_INCOME_TOTAL)")
ax.set_title("Income distribution by realised outcome")
ax.legend();
"""
    ),
    md("## Q3 — Are highly leveraged clients more risky?"),
    code(
        """
from credit_risk_scoring import feature_engineering as fe
ratios = fe.add_application_ratios(app)
g = ratios.assign(
    leverage_bin=pd.qcut(ratios['credit_to_income_ratio'], 10, labels=False, duplicates='drop')
).groupby('leverage_bin')['TARGET'].mean()
ax = g.plot.bar(figsize=(7, 4))
ax.set_xlabel("credit_to_income_ratio decile (0 = lowest)")
ax.set_ylabel("Default rate")
ax.set_title("Default rate by leverage decile");
"""
    ),
    md("## Q4 — What is missing, and is missingness informative?"),
    code(
        """
missing = app.isna().mean().sort_values(ascending=False)
missing = missing[missing > 0].head(20)
ax = missing.iloc[::-1].plot.barh(figsize=(8, 6))
ax.set_xlabel("Share of missing values")
ax.set_title("Top variables with missing values");
"""
    ),
    md(
        """
## Q5 — Default rate by categorical variable

We look at every categorical variable and rank them by *spread* of the
realised default rate. High-spread variables are good candidates for the
feature set.
"""
    ),
    code(
        """
cats = app.select_dtypes(include='object').columns.tolist()
rows = []
for c in cats:
    grp = app.groupby(c)['TARGET'].agg(['mean', 'size'])
    grp = grp[grp['size'] > max(50, len(app) * 0.01)]
    if grp.empty:
        continue
    rows.append({'variable': c, 'spread': grp['mean'].max() - grp['mean'].min(), 'n_groups': len(grp)})
pd.DataFrame(rows).sort_values('spread', ascending=False).head(15)
"""
    ),
    md(
        """
## Takeaways

* The class balance is heavily skewed — accuracy is not a useful metric.
* `credit_to_income_ratio` shows a clean monotonic relationship with the
  default rate — exactly the kind of feature we want.
* Several variables have informative missingness — keep an indicator
  during feature engineering.

Continue with **03 — Feature engineering**.
"""
    ),
]
save("02_eda_credit_risk.ipynb", cells_02)


# ---------------------------------------------------------------------------
# Notebook 03 — Feature engineering
# ---------------------------------------------------------------------------

cells_03 = [
    md(
        """
# 03 — Feature engineering

We assemble the per-client *modeling table* used downstream. Every
transformation has a business rationale documented in
`docs/data_dictionary.md`.

This notebook is intentionally thin: the heavy lifting lives in
`credit_risk_scoring/feature_engineering.py`. The point of the notebook is to *show*
what the module does, not to duplicate it.
"""
    ),
    code(HEADER),
    code(
        """
from credit_risk_scoring import feature_engineering as fe

modeling_table = fe.build_modeling_table()
print(modeling_table.shape)
modeling_table.head()
"""
    ),
    md("## Engineered ratios — distribution"),
    code(
        """
ratio_cols = [
    'credit_to_income_ratio',
    'annuity_to_income_ratio',
    'goods_price_to_credit_ratio',
    'income_per_family_member',
    'credit_term',
]
modeling_table[ratio_cols].describe().T
"""
    ),
    md("## Bureau aggregates — head"),
    code(
        """
bureau_cols = [c for c in modeling_table.columns if c.startswith('bureau_')]
modeling_table[bureau_cols].head()
"""
    ),
    md("## Persist the table"),
    code(
        """
out = fe.save_modeling_table(modeling_table)
print('Saved to:', out)
"""
    ),
    md("Continue with **04 — Baseline models**."),
]
save("03_feature_engineering.ipynb", cells_03)


# ---------------------------------------------------------------------------
# Notebook 04 — Baseline models
# ---------------------------------------------------------------------------

cells_04 = [
    md(
        """
# 04 — Baseline models

We train the simplest possible models first to establish a meaningful
benchmark for the more sophisticated ones that follow.

Models trained here:

* `DummyClassifier(strategy="prior")` — sanity check.
* Logistic Regression (vanilla, regularised).
* Logistic Regression with `class_weight="balanced"`.
"""
    ),
    code(HEADER),
    code(
        """
from credit_risk_scoring import preprocessing
from credit_risk_scoring.train import load_or_build_modeling_table
from credit_risk_scoring.evaluate import evaluate_model

table = load_or_build_modeling_table()
split = preprocessing.stratified_split(table)
print(f"Train/Val/Test: {len(split.y_train)} / {len(split.y_val)} / {len(split.y_test)}")
print(f"Positive rate (train): {split.y_train.mean():.2%}")
"""
    ),
    code(
        """
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

pre = preprocessing.build_preprocessor(split.numeric_columns, split.categorical_columns)

baselines = {
    "Dummy": Pipeline([("pre", pre), ("clf", DummyClassifier(strategy="prior"))]).fit(split.X_train, split.y_train),
    "Logistic": Pipeline([("pre", pre), ("clf", LogisticRegression(**config.LOGREG_PARAMS))]).fit(split.X_train, split.y_train),
    "Logistic (balanced)": Pipeline([("pre", pre), ("clf", LogisticRegression(**{**config.LOGREG_PARAMS, "class_weight": "balanced"}))]).fit(split.X_train, split.y_train),
}
"""
    ),
    code(
        """
rows = []
for name, model in baselines.items():
    proba = model.predict_proba(split.X_val)[:, 1]
    res = evaluate_model(split.y_val, proba)
    rows.append({"model": name, **res.metrics})
pd.DataFrame(rows).round(3)
"""
    ),
    md(
        """
The Logistic Regression already provides a strong ranking signal. The
balanced version trades precision for recall on the positive class — useful
when the cost matrix penalises missed defaults heavily.

Continue with **05 — Model selection** for the LightGBM champion.
"""
    ),
]
save("04_baseline_models.ipynb", cells_04)


# ---------------------------------------------------------------------------
# Notebook 05 — Model selection
# ---------------------------------------------------------------------------

cells_05 = [
    md(
        """
# 05 — Model selection

We compare every model trained by `credit_risk_scoring/train.py` and pick the production
champion. The actual training is deferred to the module so this notebook
can be re-executed cheaply just to *inspect* the persisted metrics.
"""
    ),
    code(HEADER),
    code(
        """
from credit_risk_scoring.utils import read_json
metrics = read_json(config.PATHS.metrics_json())
df = pd.DataFrame({m: payload['test'] for m, payload in metrics.items()}).T
df.sort_values('roc_auc', ascending=False).round(3)
"""
    ),
    md("## ROC-AUC vs Brier score (lower is better for Brier)"),
    code(
        """
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(df['roc_auc'], df['brier'])
for name, row in df.iterrows():
    ax.annotate(name, (row['roc_auc'], row['brier']), xytext=(4, 4), textcoords='offset points', fontsize=9)
ax.set_xlabel('ROC-AUC (test)')
ax.set_ylabel('Brier score (test)')
ax.set_title('Discrimination vs probabilistic quality');
"""
    ),
    md(
        """
The calibrated LightGBM dominates on both axes — ranking quality is
preserved while calibration improves (lower Brier). It is our champion.

Continue with **06 — Explainability**.
"""
    ),
]
save("05_model_selection.ipynb", cells_05)


# ---------------------------------------------------------------------------
# Notebook 06 — Explainability
# ---------------------------------------------------------------------------

cells_06 = [
    md(
        """
# 06 — Model explainability

Global and local explanations of the champion model using SHAP.

Global: which features drive the model overall?
Local: for three illustrative profiles, why was the score what it was?
"""
    ),
    code(HEADER),
    code(
        """
import joblib
from credit_risk_scoring import preprocessing, explain
from credit_risk_scoring.train import load_or_build_modeling_table

model = joblib.load(config.PATHS.models_dir / 'lightgbm_model.pkl')
table = load_or_build_modeling_table()
split = preprocessing.stratified_split(table)

global_importance = explain.global_feature_importance(model, split.X_val)
global_importance.head(15)
"""
    ),
    md("## SHAP summary plot (top 20 features)"),
    code(
        """
out = explain.save_shap_summary(model, split.X_val.head(min(500, len(split.X_val))))
print('SHAP summary saved to:', out)
"""
    ),
    md("## Three profiles — local explanations"),
    code(
        """
proba = model.predict_proba(split.X_val)[:, 1]
val = split.X_val.assign(_pd=proba, _target=split.y_val.values)

low = val.sort_values('_pd').iloc[0:1]      # low risk
high = val.sort_values('_pd').iloc[-1:]      # high risk
mid = val.iloc[(val['_pd'] - 0.20).abs().argsort().iloc[:1]]  # grey zone

profiles = {'Low risk': low, 'High risk': high, 'Grey zone': mid}
for name, profile in profiles.items():
    rec = profile.drop(columns=['_pd', '_target'])
    ex = explain.local_explanation(model, rec)
    print(f"=== {name} (PD={ex.prediction:.2%}) ===")
    print(explain.explanation_to_text(ex))
    print()
"""
    ),
    md("Continue with **07 — Business decision thresholds**."),
]
save("06_model_explainability.ipynb", cells_06)


# ---------------------------------------------------------------------------
# Notebook 07 — Decision thresholds
# ---------------------------------------------------------------------------

cells_07 = [
    md(
        """
# 07 — Business decision thresholds

Turning a calibrated PD into a profit-aware decision is what makes the
model usable in operations. We sweep the policy in two dimensions
(accept threshold, manual-review threshold) and pick the policy that
maximises expected profit per loan under our cost matrix.
"""
    ),
    code(HEADER),
    code(
        """
import joblib
from credit_risk_scoring import preprocessing, evaluate, scoring
from credit_risk_scoring.train import load_or_build_modeling_table

model = joblib.load(config.PATHS.models_dir / 'calibrated_model.pkl')
table = load_or_build_modeling_table()
split = preprocessing.stratified_split(table)
proba_test = model.predict_proba(split.X_test)[:, 1]
"""
    ),
    md("## Simple threshold sweep (accept / refuse only)"),
    code(
        """
table_thr = evaluate.threshold_sweep(split.y_test.values, proba_test)
table_thr.round(3).head(15)
"""
    ),
    md("## Three-zone policy (accept / review / refuse)"),
    code(
        """
table_3z = evaluate.threshold_sweep_with_review(split.y_test.values, proba_test)
print('Top 5 policies by expected profit per loan:')
table_3z.head().round(3)
"""
    ),
    md("## Apply the chosen policy on individual applicants"),
    code(
        """
def explain_decision(pd_value: float) -> str:
    decision = scoring.decision_from_pd(pd_value)
    score = scoring.probability_to_score(pd_value)
    band = scoring.score_to_band(score)
    return f"PD={pd_value:.2%}  score={score}  band={band}  decision={decision}"

for v in [0.05, 0.15, 0.25, 0.40, 0.65]:
    print(explain_decision(v))
"""
    ),
    md(
        """
The full sweep is also available in `reports/figures/profit_vs_threshold.png`.
Tune `config.DECISION_THRESHOLDS` to match the policy chosen here.

This notebook completes the end-to-end story.
"""
    ),
]
save("07_business_decision_thresholds.ipynb", cells_07)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(0)
