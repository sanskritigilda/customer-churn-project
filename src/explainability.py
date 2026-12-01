"""Model explainability: global importance, SHAP summary and local reasons.

Global importance uses permutation importance on the held-out test set with
original (human-readable) columns. When SHAP is installed, encoded-feature
SHAP values are also produced and aggregated back to original attributes for
individual explanations. If SHAP is unavailable or incompatible, a model-agnostic
perturbation explanation is used instead and clearly labelled.
"""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.inspection import permutation_importance

from config import (
    CATEGORICAL_FEATURES,
    IMPORTANCE_PATH,
    MODEL_FEATURES,
    RANDOM_STATE,
    RISK_HIGH_MIN,
    RISK_LOW_MAX,
)
from src.data_preprocessing import load_clean_data
from src.train_model import load_model
from src.evaluate_model import load_evaluation_results

try:  # SHAP is optional at runtime; all plots fall back gracefully.
    import shap

    SHAP_AVAILABLE = True
except Exception:  # pragma: no cover - depends on environment
    shap = None
    SHAP_AVAILABLE = False


def risk_category(probability: float) -> str:
    if probability >= RISK_HIGH_MIN:
        return "High Risk"
    if probability < RISK_LOW_MAX:
        return "Low Risk"
    return "Medium Risk"


def _test_data() -> tuple[pd.DataFrame, pd.Series]:
    """Reconstruct the held-out test features from saved predictions."""
    test_ids = pd.read_csv(
        __import__("pathlib").Path(__file__).resolve().parents[1]
        / "data"
        / "processed"
        / "test_predictions.csv"
    )["customerID"]
    clean = load_clean_data().set_index("customerID")
    test = clean.loc[clean.index.isin(test_ids)].copy()
    return test[MODEL_FEATURES], test["Churn"].astype(int)


def compute_feature_importance(model=None, n_repeats: int = 5) -> pd.DataFrame:
    """Permutation importance (drop in test ROC-AUC) per original feature."""
    if model is None:
        model = load_model()
    X_test, y_test = _test_data()
    result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=n_repeats,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    table = pd.DataFrame(
        {
            "feature": MODEL_FEATURES,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    IMPORTANCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(IMPORTANCE_PATH, index=False)
    return table


def load_feature_importance() -> pd.DataFrame:
    if not IMPORTANCE_PATH.exists():
        return compute_feature_importance()
    return pd.read_csv(IMPORTANCE_PATH)


def plot_global_importance(table: pd.DataFrame | None = None) -> go.Figure:
    """Horizontal bar chart of permutation importance."""
    if table is None:
        table = load_feature_importance()
    data = table.sort_values("importance_mean").tail(15)
    fig = go.Figure(
        go.Bar(
            x=data["importance_mean"],
            y=data["feature"],
            orientation="h",
            error_x=dict(type="data", array=data["importance_std"], visible=True),
            marker_color="#1F4E79",
            hovertemplate="<b>%{y}</b><br>AUC drop: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Global importance — permutation drop in test ROC-AUC",
        xaxis_title="Mean ROC-AUC drop when feature is shuffled",
        yaxis_title="",
        template="plotly_white",
        height=520,
    )
    return fig


def _encoded_to_original(preprocessor) -> list[str]:
    """Map ColumnTransformer output names back to original column names."""
    mapping = []
    for name in preprocessor.get_feature_names_out():
        if name.startswith("cat__"):
            rest = name[len("cat__") :]
            match = next(
                (col for col in CATEGORICAL_FEATURES if rest == str(col) or rest.startswith(f"{col}_")),
                rest,
            )
            mapping.append(match)
        else:
            mapping.append(name.split("__", -1)[-1])
    return mapping


def _positive_class_shap(values, n_samples: int, n_features: int) -> np.ndarray:
    """Normalise SHAP output shapes to (n_samples, n_features) for churn=1."""
    if isinstance(values, list):
        return np.asarray(values[1]).reshape(n_samples, n_features)
    array = np.asarray(values)
    if array.ndim == 3:
        return array[:, :, 1]
    if array.ndim == 2 and array.shape[0] == 2 and array.shape[1] == n_features and n_samples == 1:
        return array[1:2, :]
    return array.reshape(n_samples, n_features)


@lru_cache(maxsize=2)
def get_shap_explainer(model):
    """Build a SHAP explainer for the fitted classifier (cached per model)."""
    if not SHAP_AVAILABLE:
        return None
    preprocessor = model.named_steps["preprocess"]
    classifier = model.named_steps["classifier"]
    background = None
    if hasattr(classifier, "coef_"):
        sample = load_clean_data()[MODEL_FEATURES].sample(100, random_state=RANDOM_STATE)
        background = preprocessor.transform(sample)
    try:
        if background is not None:
            return shap.LinearExplainer(classifier, background)
        return shap.TreeExplainer(classifier)
    except Exception:
        return None


def shap_summary(model=None, max_rows: int = 300) -> tuple[go.Figure | None, str]:
    """Encoded-feature SHAP dot plot; None when SHAP cannot be used."""
    if model is None:
        model = load_model()
    explainer = get_shap_explainer(model)
    if explainer is None:
        return None, "SHAP unavailable; global importance is shown instead."
    X_test, _ = _test_data()
    sample = X_test.sample(min(max_rows, len(X_test)), random_state=RANDOM_STATE)
    encoded = model.named_steps["preprocess"].transform(sample)
    values = _positive_class_shap(
        explainer.shap_values(encoded), len(sample), encoded.shape[1]
    )
    names = list(model.named_steps["preprocess"].get_feature_names_out())
    mean_abs = np.abs(values).mean(axis=0)
    top = np.argsort(mean_abs)[-12:][::-1]

    fig = go.Figure()
    rng = np.random.default_rng(RANDOM_STATE)
    for position, idx in enumerate(top):
        fig.add_trace(
            go.Scatter(
                x=values[:, idx],
                y=rng.normal(position, 0.13, size=len(sample)),
                mode="markers",
                marker=dict(size=6, opacity=0.55, color="#1F4E79"),
                name=names[idx].replace("cat__", "").replace("num__", ""),
                hovertemplate="SHAP: %{x:.3f}<extra></extra>",
            )
        )
    fig.add_vline(x=0, line=dict(color="#9AA5B1", dash="dash"))
    fig.update_layout(
        title="SHAP summary — top encoded features (positive = higher churn risk)",
        xaxis_title="SHAP value (log-odds contribution)",
        yaxis_title="Feature",
        template="plotly_white",
        height=560,
        showlegend=False,
    )
    return fig, "SHAP values are model-derived attributions on encoded features."


def _probability_from_logit(logit: float) -> float:
    return float(1 / (1 + np.exp(-logit)))


def _local_contributions(model, row: pd.DataFrame) -> tuple[dict, str]:
    """Return {original_feature: probability_delta} and the method name."""
    base_probability = float(model.predict_proba(row)[0, 1])
    explainer = get_shap_explainer(model)
    if explainer is not None:
        encoded = model.named_steps["preprocess"].transform(row)
        values = _positive_class_shap(explainer.shap_values(encoded), 1, encoded.shape[1])
        mapping = _encoded_to_original(model.named_steps["preprocess"])
        grouped = (
            pd.DataFrame({"feature": mapping, "value": values[0]})
            .groupby("feature", as_index=False)["value"]
            .sum()
        )
        base_logit = np.log(base_probability / (1 - base_probability))
        contributions = {
            str(r.feature): _probability_from_logit(base_logit + r.value) - base_probability
            for r in grouped.itertuples()
        }
        return contributions, "SHAP (aggregated to original attributes)"

    # Fallback: replace one attribute with a typical value and observe the change.
    reference = load_clean_data()[MODEL_FEATURES]
    contributions = {}
    for column in MODEL_FEATURES:
        modified = row.copy()
        reference_value = (
            reference[column].mode().iloc[0] if column in CATEGORICAL_FEATURES else reference[column].median()
        )
        modified[column] = reference_value
        contributions[column] = base_probability - float(model.predict_proba(modified)[0, 1])
    return contributions, "Model perturbation (SHAP unavailable)"


def _display_value(column: str, value) -> str:
    if column == "SeniorCitizen":
        return "Yes" if int(value) == 1 else "No"
    if column in ["MonthlyCharges", "TotalCharges"]:
        return f"${float(value):.2f}"
    return str(value)


def explain_customer(customer_row: pd.Series, model=None) -> dict:
    """Explain one prediction in plain language using actual model attributions."""
    if model is None:
        model = load_model()
    row = pd.DataFrame([customer_row[MODEL_FEATURES]], columns=MODEL_FEATURES)
    probability = float(model.predict_proba(row)[0, 1])
    contributions, method = _local_contributions(model, row)
    drivers = pd.DataFrame(
        [
            {
                "feature": feature,
                "value": _display_value(feature, customer_row[feature]),
                "probability_change_pp": round(delta * 100, 2),
                "direction": "Increases churn risk" if delta > 0 else "Associated with retention",
            }
            for feature, delta in contributions.items()
        ]
    ).sort_values("probability_change_pp", ascending=False)

    increases = drivers[drivers["probability_change_pp"] > 0].head(4)
    decreases = drivers[drivers["probability_change_pp"] < 0].head(3)
    risk = risk_category(probability)

    def phrase(frame: pd.DataFrame) -> str:
        return ", ".join(
            f"{r.feature} = {r.value} ({r.probability_change_pp:+.1f} pp)"
            for r in frame.itertuples()
        )

    parts = [
        f"Predicted churn probability: {probability:.1%} ({risk}).",
        "Approximate attributed uplift from the main risk factors: "
        f"+{increases['probability_change_pp'].sum():.1f} percentage points."
        if not increases.empty
        else "No single attribute strongly increases this customer's risk.",
    ]
    if not increases.empty:
        parts.append(f"Factors increasing risk: {phrase(increases)}.")
    if not decreases.empty:
        parts.append(f"Factors associated with retention: {phrase(decreases)}.")
    parts.append(
        "These are model attributions for this customer, not proven causes; "
        "validate with controlled retention experiments."
    )

    return {
        "probability": probability,
        "risk_category": risk,
        "method": method,
        "drivers": drivers.reset_index(drop=True),
        "plain_language": " ".join(parts),
    }


def top_churn_drivers(table: pd.DataFrame | None = None, n: int = 8) -> pd.DataFrame:
    if table is None:
        table = load_feature_importance()
    return table.head(n).copy()
