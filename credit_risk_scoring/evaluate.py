"""Evaluation: ranking, classification, probabilistic and business metrics.

The :func:`evaluate_model` helper computes a comprehensive metric dictionary
that downstream notebooks, the model card and the executive summary all
consume.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from credit_risk_scoring import config


@dataclass
class EvaluationResult:
    metrics: dict
    confusion: dict
    threshold_table: pd.DataFrame
    decile_table: pd.DataFrame


# ---------------------------------------------------------------------------
# Core metrics
# ---------------------------------------------------------------------------

def compute_ranking_metrics(y_true, y_score) -> dict:
    """ROC-AUC, Gini, KS, PR-AUC."""
    auc = roc_auc_score(y_true, y_score)
    pr_auc = average_precision_score(y_true, y_score)
    ks = _ks_statistic(y_true, y_score)
    return {
        "roc_auc": float(auc),
        "gini": float(2 * auc - 1),
        "ks": float(ks),
        "pr_auc": float(pr_auc),
    }


def compute_classification_metrics(y_true, y_pred) -> dict:
    return {
        "recall_default": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision_default": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def compute_probabilistic_metrics(y_true, y_score) -> dict:
    return {
        "brier": float(brier_score_loss(y_true, y_score)),
        "log_loss": float(log_loss(y_true, np.clip(y_score, 1e-6, 1 - 1e-6))),
    }


def confusion_at(y_true, y_score, threshold: float) -> dict:
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "acceptance_rate": float((tn + fn) / max(len(y_true), 1)),
    }


# ---------------------------------------------------------------------------
# Business helpers
# ---------------------------------------------------------------------------

def threshold_sweep(
    y_true,
    y_score,
    cost_matrix: Mapping[str, float] | None = None,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Sweep classification thresholds and compute business metrics.

    The expected-profit column uses the project's cost matrix (config.COST_MATRIX).
    """
    cost = dict(cost_matrix or config.COST_MATRIX)
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.6, 23)

    rows = []
    y_true_arr = np.asarray(y_true)
    n = len(y_true_arr)
    for thr in thresholds:
        y_pred = (np.asarray(y_score) >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
        # Decision -> realised P&L assuming "refuse" if predicted positive.
        profit = (
            tn * cost["accept_good"]
            + fn * cost["accept_default"]
            + fp * cost["refuse_good"]
            + tp * cost["refuse_default"]
        ) / max(n, 1)
        rows.append(
            {
                "threshold": float(thr),
                "tp": int(tp),
                "fp": int(fp),
                "tn": int(tn),
                "fn": int(fn),
                "recall_default": float(tp / max(tp + fn, 1)),
                "precision_default": float(tp / max(tp + fp, 1)),
                "acceptance_rate": float((tn + fn) / max(n, 1)),
                "expected_profit_per_loan": float(profit),
            }
        )
    return pd.DataFrame(rows)


def threshold_sweep_with_review(
    y_true,
    y_score,
    cost_matrix: Mapping[str, float] | None = None,
    accept_thresholds: np.ndarray | None = None,
    review_thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Three-zone policy sweep: accept / manual review / refuse."""
    cost = dict(cost_matrix or config.COST_MATRIX)
    accept_thresholds = (
        accept_thresholds if accept_thresholds is not None else np.linspace(0.05, 0.20, 4)
    )
    review_thresholds = (
        review_thresholds if review_thresholds is not None else np.linspace(0.20, 0.50, 4)
    )

    y_true_arr = np.asarray(y_true)
    y_score_arr = np.asarray(y_score)
    n = len(y_true_arr)
    rows = []
    for accept_thr in accept_thresholds:
        for review_thr in review_thresholds:
            if review_thr <= accept_thr:
                continue
            decision = np.where(
                y_score_arr < accept_thr,
                "accept",
                np.where(y_score_arr < review_thr, "review", "refuse"),
            )
            profit = 0.0
            for label, mask in [
                ("accept", decision == "accept"),
                ("review", decision == "review"),
                ("refuse", decision == "refuse"),
            ]:
                segment_true = y_true_arr[mask]
                if label == "accept":
                    profit += (segment_true == 0).sum() * cost["accept_good"]
                    profit += (segment_true == 1).sum() * cost["accept_default"]
                elif label == "refuse":
                    profit += (segment_true == 0).sum() * cost["refuse_good"]
                    profit += (segment_true == 1).sum() * cost["refuse_default"]
                else:  # review
                    profit += mask.sum() * cost["review_any"]
            rows.append(
                {
                    "accept_threshold": float(accept_thr),
                    "review_threshold": float(review_thr),
                    "n_accept": int((decision == "accept").sum()),
                    "n_review": int((decision == "review").sum()),
                    "n_refuse": int((decision == "refuse").sum()),
                    "expected_profit_per_loan": float(profit / max(n, 1)),
                }
            )
    return pd.DataFrame(rows).sort_values("expected_profit_per_loan", ascending=False)


def decile_table(y_true, y_score) -> pd.DataFrame:
    """Lift / cumulative gains table by score decile."""
    df = pd.DataFrame({"y_true": np.asarray(y_true), "score": np.asarray(y_score)})
    df = df.sort_values("score", ascending=False).reset_index(drop=True)
    df["decile"] = pd.qcut(df.index, 10, labels=range(1, 11)).astype(int)
    summary = df.groupby("decile").agg(
        count=("y_true", "size"),
        defaults=("y_true", "sum"),
        mean_score=("score", "mean"),
    )
    total_defaults = summary["defaults"].sum()
    summary["default_rate"] = summary["defaults"] / summary["count"]
    summary["cumulative_defaults"] = summary["defaults"].cumsum()
    summary["cumulative_capture"] = summary["cumulative_defaults"] / max(total_defaults, 1)
    summary["lift"] = summary["default_rate"] / (total_defaults / summary["count"].sum())
    return summary.reset_index()


# ---------------------------------------------------------------------------
# Top-level evaluation
# ---------------------------------------------------------------------------

def evaluate_model(
    y_true,
    y_score,
    *,
    default_threshold: float = 0.5,
) -> EvaluationResult:
    """Compute the standard evaluation bundle for a given model output."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    y_pred = (y_score >= default_threshold).astype(int)

    metrics = {
        **compute_ranking_metrics(y_true, y_score),
        **compute_classification_metrics(y_true, y_pred),
        **compute_probabilistic_metrics(y_true, y_score),
    }
    return EvaluationResult(
        metrics=metrics,
        confusion=confusion_at(y_true, y_score, default_threshold),
        threshold_table=threshold_sweep(y_true, y_score),
        decile_table=decile_table(y_true, y_score),
    )


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------

def _ks_statistic(y_true, y_score) -> float:
    """Kolmogorov-Smirnov statistic between positive and negative scores."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        return 0.0
    pos = np.sort(y_score[y_true == 1])
    neg = np.sort(y_score[y_true == 0])
    all_scores = np.sort(np.concatenate([pos, neg]))
    cdf_pos = np.searchsorted(pos, all_scores, side="right") / len(pos)
    cdf_neg = np.searchsorted(neg, all_scores, side="right") / len(neg)
    return float(np.max(np.abs(cdf_pos - cdf_neg)))


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def main() -> int:  # pragma: no cover - thin wrapper
    """Re-load the latest evaluation set produced by :mod:`train` and report metrics."""
    from credit_risk_scoring.utils import get_logger, read_json

    logger = get_logger(__name__)
    metrics_path: Path = config.PATHS.metrics_json()
    if not metrics_path.exists():
        logger.error("No metrics.json found — run `python -m credit_risk_scoring.train` first")
        return 1
    payload = read_json(metrics_path)
    for model, metrics in payload.items():
        logger.info("== %s ==", model)
        for k, v in metrics.items():
            logger.info("  %-20s %s", k, v)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "EvaluationResult",
    "compute_ranking_metrics",
    "compute_classification_metrics",
    "compute_probabilistic_metrics",
    "confusion_at",
    "threshold_sweep",
    "threshold_sweep_with_review",
    "decile_table",
    "evaluate_model",
]
