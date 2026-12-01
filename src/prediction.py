"""Batch scoring and single-customer prediction.

Existing customers are scored with 5-fold OUT-OF-FOLD probabilities: every
customer is scored by a model that was not trained on that customer. This avoids
presenting optimistic in-sample risk scores on the dashboard. New hypothetical
customers are scored with the final saved model.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from config import ID_COLUMN, METADATA_PATH, MODEL_FEATURES, RANDOM_STATE, SCORED_CSV
from src.data_preprocessing import build_preprocessor, load_clean_data
from src.explainability import explain_customer, risk_category
from src.retention_strategy import add_recommendations, high_charge_cutoff, recommend_for_customer
from src.train_model import get_model_specs, load_model


def _pipeline_from_metadata() -> Pipeline:
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    estimator = get_model_specs()[metadata["selected_model"]][0]
    pipeline = Pipeline(
        steps=[("preprocess", build_preprocessor()), ("classifier", estimator)]
    )
    pipeline.set_params(
        **{f"classifier__{k}": v for k, v in metadata["best_params"].items()}
    )
    return pipeline


def score_all_customers(force: bool = False) -> pd.DataFrame:
    """Return scored customers, computing out-of-fold scores if needed."""
    path = Path(SCORED_CSV)
    if path.exists() and not force:
        return pd.read_csv(path)

    df = load_clean_data()
    X = df[MODEL_FEATURES]
    y = df["Churn"].astype(int)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    probabilities = cross_val_predict(
        _pipeline_from_metadata(), X, y, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]

    scored = df.copy()
    scored["churn_probability"] = np.round(probabilities, 6)
    scored["risk_category"] = scored["churn_probability"].apply(risk_category)
    scored["expected_revenue_exposure"] = (
        scored["MonthlyCharges"] * scored["churn_probability"]
    ).round(2)
    scored["score_type"] = "5-fold out-of-fold (not in-sample)"
    scored = add_recommendations(scored).sort_values("churn_probability", ascending=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(path, index=False)
    return scored


def load_scored_data() -> pd.DataFrame:
    return score_all_customers()


def predict_new_customer(attributes: dict) -> dict:
    """Predict and explain churn for a hypothetical customer."""
    missing = [c for c in MODEL_FEATURES if c not in attributes]
    if missing:
        raise ValueError(f"Missing customer attributes: {missing}")

    values = attributes.copy()
    values["SeniorCitizen"] = int(values["SeniorCitizen"])
    for column in ["tenure", "MonthlyCharges", "TotalCharges"]:
        values[column] = float(values[column])

    row = pd.DataFrame([values], columns=MODEL_FEATURES)[MODEL_FEATURES]
    model = load_model()
    probability = float(model.predict_proba(row)[0, 1])
    risk = risk_category(probability)
    explanation = explain_customer(row.iloc[0], model=model)
    recommendation_input = {**values, "churn_probability": probability}
    cutoff = high_charge_cutoff(load_scored_data())
    recommendation = recommend_for_customer(
        pd.Series(recommendation_input), cutoff=cutoff
    )

    return {
        "churn_probability": probability,
        "risk_category": risk,
        "expected_revenue_exposure": probability * float(values["MonthlyCharges"]),
        "explanation": explanation,
        "recommendation": recommendation,
    }


def main() -> None:
    scored = score_all_customers(force=True)
    print(f"Scored {len(scored):,} customers with out-of-fold probabilities.")
    print(scored["risk_category"].value_counts().to_string())
    print(f"Saved to {SCORED_CSV}")


if __name__ == "__main__":
    main()
