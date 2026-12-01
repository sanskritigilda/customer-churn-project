"""Model evaluation utilities shared by training, the notebook and the app."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from config import EVALUATION_PATH


def classification_metrics(y_true, y_pred, y_prob) -> dict:
    """Compute the full metric set for one threshold."""
    true, pred, prob = np.asarray(y_true), np.asarray(y_pred), np.asarray(y_prob)
    return {
        "accuracy": float(accuracy_score(true, pred)),
        "precision": float(precision_score(true, pred, zero_division=0)),
        "recall": float(recall_score(true, pred, zero_division=0)),
        "f1": float(f1_score(true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(true, prob)),
        "average_precision": float(average_precision_score(true, prob)),
        "confusion_matrix": confusion_matrix(true, pred).tolist(),
    }


def comparison_table(comparison: dict) -> pd.DataFrame:
    """Model comparison sorted by ROC-AUC, with F1 and recall kept visible."""
    rows = []
    for name, values in comparison.items():
        rows.append(
            {
                "Model": name,
                "CV ROC-AUC": values.get("cv_roc_auc", np.nan),
                "Val ROC-AUC": values["roc_auc"],
                "Val F1": values["f1"],
                "Val Recall": values["recall"],
                "Val Precision": values["precision"],
                "Val Accuracy": values["accuracy"],
            }
        )
    table = pd.DataFrame(rows).sort_values("Val ROC-AUC", ascending=False).reset_index(drop=True)
    return table.round(4)


def threshold_sweep(y_true, y_prob, step: float = 0.01) -> pd.DataFrame:
    """Precision / recall / F1 for candidate thresholds."""
    thresholds = np.round(np.arange(0.05, 0.96, step), 3)
    rows = []
    for threshold in thresholds:
        pred = (np.asarray(y_prob) >= threshold).astype(int)
        rows.append(
            {
                "threshold": float(threshold),
                "precision": float(precision_score(y_true, pred, zero_division=0)),
                "recall": float(recall_score(y_true, pred, zero_division=0)),
                "f1": float(f1_score(y_true, pred, zero_division=0)),
            }
        )
    return pd.DataFrame(rows)


def choose_threshold(y_true, y_prob, min_recall: float = 0.60) -> tuple[float, pd.DataFrame]:
    """Pick the F1-optimal threshold on validation data, with a recall floor.

    A recall floor avoids a model that misses most churners simply because
    churn is the minority class. If no threshold satisfies the floor, the
    highest-F1 threshold is used. The chosen value is data-driven, not magic.
    """
    sweep = threshold_sweep(y_true, y_prob)
    eligible = sweep[sweep["recall"] >= min_recall]
    pool = eligible if not eligible.empty else sweep
    best = pool.loc[pool["f1"].idxmax()]
    return float(best["threshold"]), sweep


def plot_confusion_matrix(matrix, title: str = "Confusion matrix (test set)") -> go.Figure:
    cm = np.asarray(matrix)
    labels = ["Actual retained", "Actual churned"]
    fig = go.Figure(
        go.Heatmap(
            z=cm,
            x=["Predicted retained", "Predicted churned"],
            y=labels,
            colorscale="Blues",
            text=cm,
            texttemplate="%{text:,}",
            showscale=False,
            hovertemplate="%{y} / %{x}: %{z:,}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        template="plotly_white",
        height=420,
        xaxis_title="",
        yaxis_title="",
        margin=dict(t=60),
    )
    return fig


def plot_roc_pr_curves(results: dict) -> list[go.Figure]:
    """Build ROC and precision-recall figures from stored curve arrays."""
    fpr, tpr, precision, recall = (
        np.asarray(results["fpr"]),
        np.asarray(results["tpr"]),
        np.asarray(results["precision_curve"]),
        np.asarray(results["recall_curve"]),
    )
    roc = go.Figure()
    roc.add_trace(go.Scatter(x=fpr, y=tpr, name="Model", line=dict(color="#1F4E79", width=2.5)))
    roc.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], name="Random", line=dict(dash="dash", color="#9AA5B1"))
    )
    roc.update_layout(
        title=f"ROC curve — {results['selected_model']} (AUC = {results['roc_auc']:.3f})",
        xaxis_title="False positive rate",
        yaxis_title="True positive rate",
        template="plotly_white",
        height=440,
    )

    pr = go.Figure()
    pr.add_trace(
        go.Scatter(x=recall, y=precision, name="Model", line=dict(color="#00A6A6", width=2.5))
    )
    pr.add_hline(
        y=results["class_balance"],
        line=dict(dash="dash", color="#9AA5B1"),
        annotation_text="No-skill baseline",
    )
    pr.update_layout(
        title=f"Precision-recall curve (AP = {results['average_precision']:.3f})",
        xaxis_title="Recall",
        yaxis_title="Precision",
        template="plotly_white",
        height=440,
    )
    return [roc, pr]


def plot_threshold_tradeoff(sweep: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for column, color in [("precision", "#1F4E79"), ("recall", "#D64550"), ("f1", "#2E9E7B")]:
        fig.add_trace(
            go.Scatter(
                x=sweep["threshold"],
                y=sweep[column],
                name=column.title(),
                line=dict(color=color, width=2),
            )
        )
    fig.update_layout(
        title="Validation threshold trade-off",
        xaxis_title="Churn probability threshold",
        yaxis_title="Score",
        template="plotly_white",
        height=420,
        hovermode="x unified",
    )
    return fig


def error_analysis(test_predictions: pd.DataFrame) -> pd.DataFrame:
    """Break down errors by contract to support qualitative error analysis."""
    errors = test_predictions.copy()
    errors["error_type"] = np.select(
        [
            (errors["actual_churn"] == 1) & (errors["predicted_churn"] == 0),
            (errors["actual_churn"] == 0) & (errors["predicted_churn"] == 1),
        ],
        ["False negative", "False positive"],
        default="Correct",
    )
    table = (
        errors.groupby(["Contract", "error_type"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    return table


def save_evaluation_results(results: dict, path: Path = EVALUATION_PATH) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)


def load_evaluation_results(path: Path = EVALUATION_PATH) -> dict:
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Evaluation results not found at {path}. Run `python -m src.train_model` first."
        )
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)
