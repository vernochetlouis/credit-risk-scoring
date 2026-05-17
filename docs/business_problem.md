# Business problem — Explainable Credit Risk Scoring Engine

## 1. Context

Credit-issuing institutions (retail banks, consumer-credit specialists,
buy-now-pay-later providers, credit-insurance companies) must decide, for
each loan application, whether to:

* approve the loan automatically,
* approve it under additional conditions,
* refer it to a manual underwriter, or
* refuse it.

The decision drives both **revenue** (interest, fees) and **risk** (loan
losses on defaulted customers). Two errors are costly:

* **False negative** — granting a loan that defaults. The institution loses
  most of the principal plus the cost of recovery.
* **False positive** — refusing a customer who would have repaid. The
  institution loses the discounted lifetime value of the relationship.

Credit committees, supervisors (ACPR, ECB) and regulators require that the
model used for decisions be **interpretable**, **calibrated**, **monitored**
and **fair**. A pure black-box ROC-AUC competition winner is not deployable.

## 2. Target population

Adults applying for an unsecured consumer loan with the institution.
Eligibility is defined upstream of the model (e.g. age, residency); the
model only scores applications that pass those eligibility checks.

## 3. Variable of interest

The Home Credit Default Risk dataset provides a binary indicator
`TARGET ∈ {0, 1}`:

* `TARGET = 1` — the client had payment difficulties: at least one of the
  first instalments was paid more than X days late.
* `TARGET = 0` — every other case.

This proxies the regulatory notion of *default*, although it does not match
Basel III's 90-days-past-due definition exactly. Our model estimates
`P(TARGET = 1 | features)`, hereafter referred to as the **Probability of
Default (PD)**.

## 4. Business objective

> Build a scoring engine that, given an applicant's profile, returns a
> calibrated PD, a 300–850 credit score, an explanation in business
> language and an automatic decision (accept / manual review / refuse).

The PD must be:

1. **Discriminating** — high PD where the realised default rate is high.
2. **Calibrated** — if the model says 5 % PD, the realised rate must be ~5 %.
3. **Stable** — the score distribution should not drift unexpectedly when
   the customer mix changes.
4. **Explainable** — for each individual decision, an underwriter must be
   able to understand the top reasons for and against the score.

## 5. Success metrics

| Layer | Metric | Target |
|---|---|---|
| Ranking | ROC-AUC | ≥ 0.75 on test |
| Ranking | Gini | ≥ 0.50 on test |
| Ranking | KS | ≥ 0.30 on test |
| Probabilistic | Brier score | ≤ 0.07 on test |
| Probabilistic | Calibration deviation (top decile vs bottom) | within ±10 % of identity |
| Business | Expected profit per loan vs no-model baseline | strictly positive |
| Explainability | % of decisions for which 5 top SHAP drivers are computed | 100 % |

Targets are tuning objectives, not hard cut-offs. On the synthetic dataset
shipped with the repository, ROC-AUC will be lower because the signal is
weaker by design — this is expected.

## 6. Out of scope

* Mortgage / collateralised lending (`AMT_GOODS_PRICE` ratio not enough).
* Real-time fraud detection (the IEEE-CIS dataset would be more relevant).
* LGD (loss given default) and EAD (exposure at default) estimation —
  here we estimate PD only.
* Fairness / disparate-impact analysis (`limitations.md` calls this out).

## 7. Stakeholders & deliverables

| Stakeholder | Deliverable |
|---|---|
| Credit risk committee | Calibration plots, metrics summary |
| Underwriters | Streamlit prototype, local SHAP explanations |
| Data engineering | Reproducible pipeline (`python -m credit_risk_scoring.train`) |
| Compliance / audit | `limitations.md`, `modeling_choices.md`, leakage checks |

## 8. Assumptions

These are explicit so reviewers can challenge them; see `limitations.md` for
the impact of relaxing each one.

1. The Home Credit `TARGET` is a faithful proxy for "client we wish we had
   refused".
2. The bank arbitrates revenue against risk, so the cost matrix in
   `credit_risk_scoring/config.py:COST_MATRIX` reflects approximate magnitudes.
3. False negatives are more costly than false positives.
4. Interpretability is a hard requirement, not a nice-to-have.
5. Calibrated probabilities are needed (not just a ranking).
