"""Train, tune, compare and persist churn models.

Strategy
--------
* 60% train / 20% validation / 20% test, all stratified by Churn.
* Grid search with 5-fold stratified CV on the TRAIN partition only.
* Class weights for models that support them (documented in metadata).
* Threshold chosen on the VALIDATION partition (F1 with a recall floor).
* Final metrics computed ONCE on the untouched TEST partition.
* The selected fitted pipeline (preprocessing + classifier) is saved with joblib.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from config import (
    EVALUATION_PATH,
    ID_COLUMN,
    METADATA_PATH,
    MODEL_FEATURES,
    MODEL_PATH,
    RANDOM_STATE,
    SCORED_CSV,
    TEST_SIZE,
    VALIDATION_SIZE,
)
from src.data_preprocessing import build_preprocessor, load_clean_data
from src.evaluate_model import (
    choose_threshold,
    classification_metrics,
    comparison_table,
    save_evaluation_results,
)

TEST_PREDICTIONS = Path(__file__).resolve().parents[1] / "data" / "processed" / "test_predictions.csv"


def get_model_specs() -> dict:
    """Model candidates and small, explainable parameter grids."""
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
            {"classifier__C": [0.1, 1.0, 10.0]},
        ),
        "Decision Tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
            {
                "classifier__max_depth": [3, 5, 8, None],
                "classifier__min_samples_leaf": [1, 5, 20],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=150,
                class_weight="balanced_subsample",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            {
                "classifier__max_depth": [None, 10],
                "classifier__min_samples_leaf": [1, 5],
            },
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            {
                "classifier__n_estimators": [100, 200],
                "classifier__learning_rate": [0.05, 0.1],
                "classifier__max_depth": [2, 3],
            },
        ),
    }


def split_data(df: pd.DataFrame):
    """Return stratified train / validation / test splits (features and target)."""
    X = df[MODEL_FEATURES].copy()
    y = df["Churn"].astype(int).copy()
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    val_relative = VALIDATION_SIZE / (1 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=val_relative,
        stratify=y_train_val,
        random_state=RANDOM_STATE,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def run_training_pipeline(df: pd.DataFrame | None = None) -> dict:
    """Run the complete training workflow and persist all artifacts."""
    if df is None:
        df = load_clean_data()

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    comparison: dict = {}

    print("Training models (5-fold stratified CV on the training partition)...")
    for name, (estimator, grid) in get_model_specs().items():
        pipeline = Pipeline(
            steps=[("preprocess", build_preprocessor()), ("classifier", estimator)]
        )
        search = GridSearchCV(
            pipeline,
            param_grid=grid,
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            refit=True,
            verbose=0,
        )
        search.fit(X_train, y_train)
        val_prob = search.best_estimator_.predict_proba(X_val)[:, 1]
        val_pred = (val_prob >= 0.5).astype(int)
        metrics = classification_metrics(y_val, val_pred, val_prob)
        metrics["cv_roc_auc"] = float(search.best_score_)
        metrics["best_params"] = {
            k.replace("classifier__", ""): v for k, v in search.best_params_.items()
        }
        comparison[name] = metrics
        print(
            f"  {name:<20} CV AUC={search.best_score_:.4f} | "
            f"Val AUC={metrics['roc_auc']:.4f} | Val F1={metrics['f1']:.4f}"
        )

    # Rank on threshold-independent ROC-AUC; review F1/recall explicitly so the
    # choice is not based on accuracy under class imbalance.
    ranked = sorted(
        comparison.items(), key=lambda item: (item[1]["roc_auc"], item[1]["f1"]), reverse=True
    )
    best_name, best_metrics = ranked[0]
    second_auc = ranked[1][1]["roc_auc"] if len(ranked) > 1 else best_metrics["roc_auc"]
    rationale = (
        f"{best_name} had the best validation ROC-AUC ({best_metrics['roc_auc']:.4f}, "
        f"next best {second_auc:.4f}) and acceptable F1 ({best_metrics['f1']:.4f}) / "
        f"recall ({best_metrics['recall']:.4f}). Accuracy was not used for selection "
        "because only 26.5% of customers churn."
    )

    # Re-fit the winning configuration from scratch for a clean final artifact.
    winning_estimator = get_model_specs()[best_name][0]
    winning_params = {
        f"classifier__{k}": v for k, v in best_metrics["best_params"].items()
    }
    final_model = Pipeline(
        steps=[("preprocess", build_preprocessor()), ("classifier", winning_estimator)]
    )
    final_model.set_params(**winning_params)
    final_model.fit(X_train, y_train)

    val_prob = final_model.predict_proba(X_val)[:, 1]
    threshold, sweep = choose_threshold(y_val, val_prob, min_recall=0.60)

    test_prob = final_model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= threshold).astype(int)
    test_metrics = classification_metrics(y_test, test_pred, test_prob)
    fpr, tpr, _ = roc_curve(y_test, test_prob)
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, test_prob)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, MODEL_PATH)

    metadata = {
        "selected_model": best_name,
        "best_params": best_metrics["best_params"],
        "threshold": threshold,
        "threshold_rule": (
            "F1-maximising threshold on the validation partition with recall >= 0.60; "
            "falls back to plain F1 maximum if that floor is unreachable."
        ),
        "selection_rationale": rationale,
        "comparison": comparison,
        "split": {
            "train": int(len(X_train)),
            "validation": int(len(X_val)),
            "test": int(len(X_test)),
            "test_fraction": TEST_SIZE,
            "random_state": RANDOM_STATE,
        },
        "class_balance": float(df["Churn"].mean()),
        "target_label": "Churn = 1 means the customer churned",
        "feature_columns": MODEL_FEATURES,
        "encoded_features": list(final_model.named_steps["preprocess"].get_feature_names_out()),
        "class_imbalance_handling": (
            "class_weight='balanced' / 'balanced_subsample' where supported; "
            "Gradient Boosting has no class-weight option, so ROC-AUC and a "
            "tuned threshold were used instead of resampling."
        ),
        "scoring_note": "No SMOTE/oversynthesis was used: no imbalanced-learn dependency and class weights are sufficient here.",
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    evaluation = {
        **test_metrics,
        "selected_model": best_name,
        "threshold": threshold,
        "selection_rationale": rationale,
        "comparison": comparison,
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
        "precision_curve": precision_curve.tolist(),
        "recall_curve": recall_curve.tolist(),
        "class_balance": float(y_test.mean()),
        "threshold_sweep": sweep.to_dict(orient="records"),
    }
    save_evaluation_results(evaluation, EVALUATION_PATH)

    predictions = pd.DataFrame(
        {
            "customerID": df.loc[X_test.index, ID_COLUMN].values,
            "actual_churn": y_test.values,
            "predicted_churn": test_pred,
            "churn_probability": test_prob,
            "Contract": df.loc[X_test.index, "Contract"].values,
            "tenure": df.loc[X_test.index, "tenure"].values,
        }
    )
    predictions.to_csv(TEST_PREDICTIONS, index=False)

    print(f"\nSelected: {best_name} | threshold={threshold:.3f}")
    print("Held-out test metrics:")
    for key in ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]:
        print(f"  {key:<18} {test_metrics[key]:.4f}")
    print(f"Saved model to {MODEL_PATH}")
    return {
        "metadata": metadata,
        "comparison": comparison,
        "evaluation": evaluation,
        "test_predictions": predictions,
        "table": comparison_table(comparison),
    }


def load_model():
    """Load the persisted pipeline for inference."""
    if not Path(MODEL_PATH).exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run `python -m src.train_model` first."
        )
    return joblib.load(MODEL_PATH)


def main() -> None:
    results = run_training_pipeline()
    print("\nModel comparison (validation partition):")
    print(results["table"].to_string(index=False))


if __name__ == "__main__":
    main()
