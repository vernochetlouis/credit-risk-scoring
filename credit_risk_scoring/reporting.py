"""Generate evaluation figures and the executive PDF report.

Figures produced (saved to ``reports/figures``):

    * ROC curves (validation and test) for every model.
    * Precision-Recall curves.
    * Calibration curves for the champion model (before / after calibration).
    * Score distribution by realised TARGET.
    * Confusion matrix at the default decision threshold.
    * Lift / gains chart.
    * Default rate by score decile.
    * Feature importance bar chart.

PDF report: a compact A4 file aggregating the key metrics and figures, written
to ``reports/risk_scoring_report.pdf``.
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from credit_risk_scoring import config, evaluate, explain, preprocessing
from credit_risk_scoring.train import load_or_build_modeling_table
from credit_risk_scoring.utils import get_logger, read_json, write_json

LOGGER = get_logger(__name__)


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def _figpath(name: str) -> Path:
    figures = config.PATHS.figures_dir
    figures.mkdir(parents=True, exist_ok=True)
    return figures / name


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_roc_curves(probas: dict[str, np.ndarray], y_true: np.ndarray, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "--", color="grey", alpha=0.6, label="Chance")
    for name, scores in probas.items():
        fpr, tpr, _ = roc_curve(y_true, scores)
        ax.plot(fpr, tpr, label=name)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC curves")
    ax.legend(loc="lower right")
    return _save(fig, out)


def plot_pr_curves(probas: dict[str, np.ndarray], y_true: np.ndarray, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, scores in probas.items():
        prec, rec, _ = precision_recall_curve(y_true, scores)
        ax.plot(rec, prec, label=name)
    ax.set_xlabel("Recall (defaults captured)")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curves")
    ax.legend(loc="upper right")
    return _save(fig, out)


def plot_calibration(probas: dict[str, np.ndarray], y_true: np.ndarray, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "--", color="grey", alpha=0.6, label="Perfectly calibrated")
    for name, scores in probas.items():
        prob_true, prob_pred = calibration_curve(y_true, scores, n_bins=10, strategy="quantile")
        ax.plot(prob_pred, prob_true, marker="o", label=name)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed default rate")
    ax.set_title("Calibration curves")
    ax.legend(loc="upper left")
    return _save(fig, out)


def plot_score_distribution(y_true: np.ndarray, y_score: np.ndarray, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(y_score[y_true == 0], bins=40, alpha=0.6, label="Non-default", density=True)
    ax.hist(y_score[y_true == 1], bins=40, alpha=0.6, label="Default", density=True)
    ax.set_xlabel("Predicted PD")
    ax.set_ylabel("Density")
    ax.set_title("Score distribution by realised outcome")
    ax.legend()
    return _save(fig, out)


def plot_decile_default_rate(decile_table: pd.DataFrame, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(decile_table["decile"], decile_table["default_rate"])
    ax.set_xlabel("Score decile (1 = riskiest)")
    ax.set_ylabel("Observed default rate")
    ax.set_title("Default rate by score decile")
    return _save(fig, out)


def plot_lift_curve(decile_table: pd.DataFrame, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 5))
    cum_pop = (decile_table["decile"].astype(int)) / decile_table["decile"].max()
    ax.plot(cum_pop, decile_table["cumulative_capture"], marker="o", label="Model")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Random")
    ax.set_xlabel("Cumulative population (deciles)")
    ax.set_ylabel("Cumulative defaults captured")
    ax.set_title("Cumulative gains chart")
    ax.legend()
    return _save(fig, out)


def plot_feature_importance(importance_df: pd.DataFrame, out: Path, top: int = 20) -> Path:
    df = importance_df.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, max(4, 0.3 * top)))
    ax.barh(df["feature"], df["importance"])
    ax.set_xlabel("Importance")
    ax.set_title("Top features")
    return _save(fig, out)


def plot_threshold_profit(threshold_table: pd.DataFrame, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(threshold_table["threshold"], threshold_table["expected_profit_per_loan"], marker="o")
    ax.set_xlabel("Decision threshold (PD)")
    ax.set_ylabel("Expected profit per loan")
    ax.set_title("Profit vs decision threshold")
    ax.axhline(0, color="grey", linewidth=0.5)
    return _save(fig, out)


def plot_acceptance_rate(threshold_table: pd.DataFrame, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(threshold_table["threshold"], threshold_table["acceptance_rate"], marker="o", label="Acceptance rate")
    ax.plot(threshold_table["threshold"], threshold_table["recall_default"], marker="s", label="Recall (defaults)")
    ax.set_xlabel("Decision threshold (PD)")
    ax.set_ylabel("Rate")
    ax.set_title("Acceptance rate vs recall on defaults")
    ax.legend()
    return _save(fig, out)


# ---------------------------------------------------------------------------
# Top-level orchestration
# ---------------------------------------------------------------------------

def build_all_figures() -> dict[str, Path]:
    """Regenerate every report figure from the persisted models and data."""
    LOGGER.info("Regenerating evaluation figures")
    config.PATHS.ensure()

    models_dir = config.PATHS.models_dir
    model_paths = {
        "Logistic Regression": models_dir / "baseline_logistic.pkl",
        "Logistic (balanced)": models_dir / "baseline_logistic_balanced.pkl",
        "Random Forest": models_dir / "random_forest.pkl",
        "LightGBM": models_dir / "lightgbm_model.pkl",
        "LightGBM (calibrated)": models_dir / "calibrated_model.pkl",
    }
    models = {name: joblib.load(p) for name, p in model_paths.items() if p.exists()}
    if not models:
        raise FileNotFoundError("No trained models found — run `python -m credit_risk_scoring.train` first.")

    table = load_or_build_modeling_table()
    split = preprocessing.stratified_split(table)

    probas_test: dict[str, np.ndarray] = {}
    for name, model in models.items():
        try:
            probas_test[name] = model.predict_proba(split.X_test)[:, 1]
        except Exception as exc:
            LOGGER.warning("predict_proba failed for %s: %s", name, exc)
    if not probas_test:
        raise RuntimeError("No model could produce probabilities on the test set.")

    champion_name = "LightGBM (calibrated)" if "LightGBM (calibrated)" in probas_test else next(iter(probas_test))
    champion_proba = probas_test[champion_name]

    figures: dict[str, Path] = {}
    figures["roc"] = plot_roc_curves(probas_test, split.y_test.values, _figpath("roc_curves.png"))
    figures["pr"] = plot_pr_curves(probas_test, split.y_test.values, _figpath("pr_curves.png"))
    figures["calibration"] = plot_calibration(probas_test, split.y_test.values, _figpath("calibration.png"))
    figures["score_dist"] = plot_score_distribution(
        split.y_test.values, champion_proba, _figpath("score_distribution.png")
    )

    res = evaluate.evaluate_model(split.y_test.values, champion_proba)
    figures["decile_default"] = plot_decile_default_rate(res.decile_table, _figpath("default_rate_by_decile.png"))
    figures["lift"] = plot_lift_curve(res.decile_table, _figpath("lift_curve.png"))
    figures["profit"] = plot_threshold_profit(res.threshold_table, _figpath("profit_vs_threshold.png"))
    figures["acceptance"] = plot_acceptance_rate(res.threshold_table, _figpath("acceptance_vs_threshold.png"))

    # Feature importance from the (uncalibrated) tree model when available.
    importance_source = models.get("LightGBM") or models.get("Random Forest") or models[champion_name]
    importance_df = explain.global_feature_importance(importance_source, split.X_val, top_n=25)
    importance_df.to_csv(config.PATHS.reports_dir / "feature_importance.csv", index=False)
    figures["importance"] = plot_feature_importance(importance_df, _figpath("feature_importance.png"))

    # SHAP summary on a sample of the validation set.
    try:
        figures["shap"] = explain.save_shap_summary(
            importance_source, split.X_val.head(min(500, len(split.X_val)))
        )
    except Exception as exc:
        LOGGER.warning("SHAP summary skipped: %s", exc)

    return figures


# ---------------------------------------------------------------------------
# PDF executive report
# ---------------------------------------------------------------------------

def build_pdf_report(out_path: Path | None = None) -> Path:
    from fpdf import FPDF  # local import (heavy)

    out_path = out_path or (config.PATHS.reports_dir / "risk_scoring_report.pdf")
    metrics_path = config.PATHS.metrics_json()
    metrics = read_json(metrics_path) if metrics_path.exists() else {}

    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_title("Explainable Credit Risk Scoring Engine — Executive report")

    # ----- Cover page -----
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 12, "Explainable Credit Risk Scoring Engine", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 12)
    pdf.cell(0, 8, "Executive report", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, f"Generated on {date.today().isoformat()}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(
        0,
        6,
        "This report summarises the performance, calibration and decision economics of the "
        "credit risk scoring engine trained on Home Credit Default Risk data. Use it together with "
        "the model card and the executive summary in the reports/ folder.",
    )

    # ----- Key metrics -----
    if metrics:
        champion = "lightgbm_calibrated" if "lightgbm_calibrated" in metrics else next(iter(metrics))
        test_metrics = metrics.get(champion, {}).get("test", {})
        pdf.ln(4)
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 8, f"Champion model: {champion}", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 11)
        for k in ("roc_auc", "gini", "ks", "pr_auc", "brier", "log_loss"):
            if k in test_metrics:
                pdf.cell(0, 6, f"  - {k}: {test_metrics[k]:.4f}", new_x="LMARGIN", new_y="NEXT")

    # ----- Figures -----
    figure_titles = [
        ("roc_curves.png", "ROC curves"),
        ("pr_curves.png", "Precision-Recall curves"),
        ("calibration.png", "Calibration"),
        ("score_distribution.png", "Score distribution"),
        ("default_rate_by_decile.png", "Default rate by decile"),
        ("lift_curve.png", "Cumulative gains"),
        ("profit_vs_threshold.png", "Profit vs threshold"),
        ("acceptance_vs_threshold.png", "Acceptance vs recall"),
        ("feature_importance.png", "Top features"),
        ("shap_summary.png", "SHAP summary"),
    ]
    figures_dir = config.PATHS.figures_dir
    for fname, title in figure_titles:
        path = figures_dir / fname
        if not path.exists():
            continue
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
        pdf.image(str(path), w=180)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(out_path))
    LOGGER.info("PDF report written to %s", out_path)
    return out_path


def persist_metrics_summary() -> Path:
    """Write a compact CSV of key metrics — easier to embed than JSON."""
    metrics_path = config.PATHS.metrics_json()
    if not metrics_path.exists():
        raise FileNotFoundError("metrics.json missing — run training first")
    raw = read_json(metrics_path)
    rows = []
    for model, payload in raw.items():
        test = payload.get("test", {})
        rows.append(
            {
                "model": model,
                "roc_auc": test.get("roc_auc"),
                "gini": test.get("gini"),
                "ks": test.get("ks"),
                "pr_auc": test.get("pr_auc"),
                "brier": test.get("brier"),
                "log_loss": test.get("log_loss"),
                "recall_default": test.get("recall_default"),
                "precision_default": test.get("precision_default"),
            }
        )
    df = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
    out = config.PATHS.reports_dir / "metrics_summary.csv"
    df.to_csv(out, index=False)
    write_json(config.PATHS.reports_dir / "metrics_summary.json", df.to_dict(orient="records"))
    return out


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(prog="reporting", description="Generate evaluation figures and reports.")
    parser.add_argument("--build-figures", action="store_true", help="Regenerate every report figure.")
    parser.add_argument("--build-pdf", action="store_true", help="Render the executive PDF report.")
    parser.add_argument("--summary", action="store_true", help="Persist the metrics_summary CSV.")
    args = parser.parse_args()
    did_something = False
    if args.build_figures:
        build_all_figures()
        did_something = True
    if args.summary:
        persist_metrics_summary()
        did_something = True
    if args.build_pdf:
        build_pdf_report()
        did_something = True
    if not did_something:
        build_all_figures()
        persist_metrics_summary()
        build_pdf_report()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "build_all_figures",
    "build_pdf_report",
    "persist_metrics_summary",
]
