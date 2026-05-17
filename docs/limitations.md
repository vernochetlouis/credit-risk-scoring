# Limitations and known risks

This project is a *prototype*. The list below is explicit so that no one
mistakes the deliverable for a deployable production system.

## 1. Data limitations

* **Anonymised features** — `EXT_SOURCE_*` are anonymised credit scores
  whose definition is undocumented. Strong predictors, but black boxes.
* **No timestamps on application** — features like `DAYS_*` are relative
  to the application date, which makes it hard to test temporal stability
  outside the supplied window.
* **`TARGET` definition is provider-specific** — Home Credit defines
  default differently from Basel III. Re-training on real bank data
  requires re-defining the target with the credit-risk department.
* **Single-country dataset** — Home Credit is mostly central Europe.
  Coefficients and SHAP magnitudes will not transfer to other geographies.
* **Synthetic sample** — when no real data is available, the repo ships a
  small synthetic sample that mimics the *schema* but is much easier to
  predict than the real distribution. Metrics on the synthetic sample are
  not directly comparable to public Kaggle leaderboard scores.

## 2. Modeling limitations

* **No temporal validation** — splits are random, not time-based. In
  production, train on year T and validate on year T+1.
* **No fairness audit** — we do not check disparate impact across gender,
  age band or family status. Required before deployment under European
  fair-lending rules.
* **No business validation of the cost matrix** — the values in
  `config.COST_MATRIX` are educated guesses. In production, the
  credit-risk team should provide LGD, EAD and funding-cost estimates.
* **Hyper-parameters not exhaustively tuned** — Optuna is installed but
  not yet wired into the training script. A tuning loop with stratified
  K-fold would push ROC-AUC by 1–2 points.
* **No drift / PSI monitoring** — out of scope for this prototype.
* **Single train / val / test split** — variance in metrics is not
  quantified (no repeated runs / bootstrap CI).

## 3. Engineering limitations

* **In-memory pipeline** — the modeling table fits in RAM. For the full
  Home Credit dataset (~2 GB CSV), `credit_risk_scoring.utils.reduce_mem_usage` brings it
  down to ~600 MB; that is enough on most laptops, but heavier pipelines
  would need Dask or Spark.
* **No CI** — tests run locally via `pytest`. Wiring them to GitHub
  Actions / GitLab CI is left for a follow-up. The user has explicitly
  asked that this project not be published online, so no CI was added.
* **No API layer** — the Streamlit app demonstrates scoring, but a real
  production system would expose a versioned REST or gRPC endpoint, with
  authentication and logging.
* **No model registry** — models are pickled to `models/`. In production
  use MLflow / Weights & Biases / a custom registry.

## 4. What would change my conclusions

If any of the following are not true, the conclusions in `model_card.md`
and `executive_summary.md` need to be revisited:

1. The cost matrix reflects the institution's real economics.
2. The validation set is a fair sample of upcoming applicants.
3. The score-card thresholds are reviewed quarterly.
4. PSI / KS-vs-baseline are monitored at deployment.

## 5. Reproducibility caveats

* Versions of `numpy`, `pandas`, `scikit-learn`, `lightgbm` and `shap`
  evolve quickly. The exact metrics may shift slightly across versions
  even with pinned seeds. `requirements.txt` documents minimum
  versions; rebuild the env after a major upgrade to catch regressions.
* On Windows, LightGBM occasionally has issues with parallel training
  on small datasets; reduce `n_jobs` if needed.
