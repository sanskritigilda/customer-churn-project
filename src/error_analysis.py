"""Error analysis for the selected model.

Produces a factual report (models/error_analysis.json) describing where the
model is wrong: false negatives/positives by contract, decile calibration and
the most instructive individual mistakes. This informs threshold and campaign
decisions; it does not change the reported test metrics.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import MODEL_DIR

OUTPUT = MODEL_DIR / "error_analysis.json"
TEST_PREDICTIONS = MODEL_DIR.parent / "data" / "processed" / "test_predictions.csv"


def build_error_report(predictions_path: Path = TEST_PREDICTIONS) -> dict:
    """Compute and save the error analysis report."""
    data = pd.read_csv(predictions_path)
    data["error_type"] = np.select(
        [
            (data["actual_churn"] == 1) & (data["predicted_churn"] == 0),
            (data["actual_churn"] == 0) & (data["predicted_churn"] == 1),
        ],
        ["False negative", "False positive"],
        default="Correct",
    )

    by_contract = (
        data.groupby(["Contract", "error_type"]).size().unstack(fill_value=0).reset_index()
    )
    for column in ["False negative", "False positive", "Correct"]:
        if column not in by_contract:
            by_contract[column] = 0

    data["probability_decile"] = pd.qcut(
        data["churn_probability"], 10, labels=False, duplicates="drop"
    )
    calibration = (
        data.groupby("probability_decile")
        .agg(
            customers=("actual_churn", "size"),
            mean_predicted_probability=("churn_probability", "mean"),
            actual_churn_rate=("actual_churn", "mean"),
        )
        .reset_index()
    )

    missed = data[data["error_type"] == "False negative"].nlargest(10, "churn_probability")
    false_alarms = data[data["error_type"] == "False positive"].nsmallest(
        10, "churn_probability"
    )

    report = {
        "test_customers": int(len(data)),
        "error_counts": {
            str(k): int(v) for k, v in data["error_type"].value_counts().items()
        },
        "false_negative_mean_probability": float(
            data.loc[data["error_type"] == "False negative", "churn_probability"].mean()
        ),
        "false_positive_mean_probability": float(
            data.loc[data["error_type"] == "False positive", "churn_probability"].mean()
        ),
        "by_contract": by_contract.to_dict(orient="records"),
        "calibration_by_decile": calibration.round(4).to_dict(orient="records"),
        "highest_probability_missed_churners": missed[
            ["customerID", "Contract", "tenure", "churn_probability"]
        ].to_dict(orient="records"),
        "lowest_probability_false_alarms": false_alarms[
            ["customerID", "Contract", "tenure", "churn_probability"]
        ].to_dict(orient="records"),
        "interpretation": (
            "False negatives are churners the model did not flag at the chosen threshold; "
            "false positives are retained customers who would receive an unnecessary offer. "
            "The decile table compares predicted probability with the observed churn rate."
        ),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def load_error_report(path: Path = OUTPUT) -> dict:
    if not Path(path).exists():
        return build_error_report()
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> None:
    report = build_error_report()
    print("Error counts:", report["error_counts"])
    print("\nBy contract:")
    print(pd.DataFrame(report["by_contract"]).to_string(index=False))
    print("\nCalibration by probability decile:")
    print(pd.DataFrame(report["calibration_by_decile"]).to_string(index=False))
    print(f"\nSaved to {OUTPUT}")


if __name__ == "__main__":
    main()
