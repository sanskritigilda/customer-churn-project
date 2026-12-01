"""Data loading, validation, cleaning and sklearn preprocessing pipelines.

Cleaning decisions (all recorded in data/processed/cleaning_report.json):

1. Trim whitespace from text columns and turn empty strings into NaN.
2. Coerce TotalCharges to numeric. In the IBM dataset, 11 blank values all
   belong to customers with tenure == 0, i.e. they have not been billed yet.
   Those are set to 0.0. Any remaining blanks would be imputed by the
   pipeline's median imputer, which is fitted on training data only.
3. Coerce tenure, SeniorCitizen and MonthlyCharges to numeric; reject rows with
   negative values or impossible target labels.
4. Drop duplicate customer IDs (keep the first occurrence) and duplicate rows.
5. Map Churn to 1/0. SeniorCitizen stays 0/1 because it is a binary category.
6. customerID is never used as a model feature (it carries no predictive
   signal and would allow memorisation of individual customers).
7. All imputation, encoding and scaling live INSIDE the sklearn Pipeline so
   they are learned on training folds only — no train/test leakage.
"""

from __future__ import annotations

import json
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (
    CLEANING_REPORT,
    CLEAN_CSV,
    ID_COLUMN,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    PROCESSED_DIR,
    RAW_CSV,
    TARGET,
)

NUMERIC_COLUMNS = ["tenure", "SeniorCitizen", "MonthlyCharges", "TotalCharges"]
VALID_TARGETS = {"Yes": 1, "No": 0, 1: 1, 0: 0}


def load_raw_data(path=RAW_CSV) -> pd.DataFrame:
    """Read the raw CSV and fail early with a helpful message."""
    path = __import__("pathlib").Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. See data/raw/README.md for download instructions."
        )
    df = pd.read_csv(path)
    required = set(MODEL_FEATURES) | {ID_COLUMN, TARGET}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    return df


def profile_data(df: pd.DataFrame) -> dict:
    """Compute a factual profile of the raw dataset (used in EDA and README)."""
    total_charges = pd.to_numeric(df.get("TotalCharges"), errors="coerce")
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "duplicate_customer_ids": int(df[ID_COLUMN].duplicated().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "blank_total_charges": int(total_charges.isna().sum()),
        "blank_total_charges_with_zero_tenure": int(
            (total_charges.isna() & (df["tenure"] == 0)).sum()
        ),
        "churn_counts": {
            str(k): int(v) for k, v in df[TARGET].value_counts().items()
        },
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
    }


def clean_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """Return a cleaned dataframe and a report describing every change."""
    report: dict = {"input_rows": int(len(df)), "decisions": []}
    clean = df.copy()
    report["decisions"].append("Trimmed whitespace and converted empty strings to NaN in text columns.")

    for col in clean.select_dtypes(include=["object"]).columns:
        clean[col] = clean[col].astype("string").str.strip().replace("", np.nan)

    # 1. Numeric coercion
    initial_blank_tc = int(clean["TotalCharges"].isna().sum())
    clean["TotalCharges"] = pd.to_numeric(clean["TotalCharges"], errors="coerce")
    coerced_failures = int(clean["TotalCharges"].isna().sum() - clean.loc[clean["tenure"] == 0, "TotalCharges"].isna().sum())
    new_customers = clean["TotalCharges"].isna() & (clean["tenure"] == 0)
    clean.loc[new_customers, "TotalCharges"] = 0.0
    for col in ["tenure", "SeniorCitizen", "MonthlyCharges"]:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")

    report["total_charges_blank_before"] = initial_blank_tc
    report["total_charges_zero_tenure_filled"] = int(new_customers.sum())
    report["total_charges_unexplained_missing"] = int(clean["TotalCharges"].isna().sum())
    report["decisions"].append(
        "Blank TotalCharges for tenure=0 customers set to 0 (not yet billed); "
        "any other blanks are left for training-fold median imputation."
    )
    if coerced_failures > 0:
        report["decisions"].append(
            f"Notice: {coerced_failures} non-numeric TotalCharges value(s) remained unexplained."
        )

    # 2. Drop duplicates
    dup_ids = int(clean[ID_COLUMN].duplicated().sum())
    clean = clean.drop_duplicates(subset=[ID_COLUMN], keep="first")
    dup_rows = int(clean.duplicated().sum())
    clean = clean.drop_duplicates()
    report["duplicate_customer_ids_removed"] = dup_ids
    report["duplicate_rows_removed"] = dup_rows
    report["decisions"].append("Removed duplicate customer IDs and exact duplicate rows.")

    # 3. Validate target and numeric ranges
    original_labels = clean[TARGET].copy()
    clean[TARGET] = clean[TARGET].map(VALID_TARGETS)
    bad_target = int(clean[TARGET].isna().sum())
    clean = clean[clean[TARGET].notna()]
    invalid_numeric = clean[NUMERIC_COLUMNS].isna().any(axis=1) | (
        clean[NUMERIC_COLUMNS] < 0
    ).any(axis=1)
    invalid_rows = int(invalid_numeric.sum())
    clean = clean[~invalid_numeric]
    report["invalid_target_rows_removed"] = bad_target
    report["invalid_numeric_rows_removed"] = invalid_rows
    report["target_labels_seen"] = sorted({str(x) for x in original_labels.unique()})
    report["decisions"].append(
        "Mapped Churn Yes/No to 1/0; removed rows with invalid target or negative/non-numeric amounts."
    )

    # 4. Final type fixes
    clean["Churn"] = clean[TARGET].astype(int)
    clean["SeniorCitizen"] = clean["SeniorCitizen"].astype(int)
    clean["tenure"] = clean["tenure"].astype(int)
    for col in ["MonthlyCharges", "TotalCharges"]:
        clean[col] = clean[col].round(2)
    for col in clean.select_dtypes(include=["string"]).columns:
        clean[col] = clean[col].astype(object)
    clean = clean.reset_index(drop=True)

    report["output_rows"] = int(len(clean))
    report["rows_removed"] = report["input_rows"] - report["output_rows"]
    report["churn_rate"] = float(clean[TARGET].mean())
    report["missing_model_features"] = int(clean[MODEL_FEATURES].isna().sum().sum())
    report["decisions"].append(
        "customerID excluded from model features; imputation/encoding/scaling are fitted "
        "inside cross-validation folds to prevent data leakage."
    )
    return clean, report


def build_preprocessor(
    numeric_features=NUMERIC_FEATURES, categorical_features=None
) -> ColumnTransformer:
    """Create the leakage-safe preprocessing transformer."""
    if categorical_features is None:
        from config import CATEGORICAL_FEATURES

        categorical_features = CATEGORICAL_FEATURES

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, list(numeric_features)),
            ("cat", categorical_pipeline, list(categorical_features)),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def save_clean_data(clean: pd.DataFrame, report: dict) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    clean.to_csv(CLEAN_CSV, index=False)
    with open(CLEANING_REPORT, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)


def load_clean_data(path=CLEAN_CSV) -> pd.DataFrame:
    """Load processed data, regenerating it from raw if necessary."""
    from pathlib import Path

    path = Path(path)
    if not path.exists():
        clean, report = clean_data(load_raw_data())
        save_clean_data(clean, report)
    return pd.read_csv(path)


def main() -> None:
    raw = load_raw_data()
    print("Raw profile:", json.dumps(profile_data(raw), indent=2)[:1200])
    clean, report = clean_data(raw)
    save_clean_data(clean, report)
    print(f"\nCleaned rows: {report['output_rows']} (removed {report['rows_removed']})")
    print(f"Churn rate: {report['churn_rate']:.2%}")
    print(f"Saved to {CLEAN_CSV}")


if __name__ == "__main__":
    main()
