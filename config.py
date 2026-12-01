"""Central configuration for the Customer Churn Prediction project.

All paths are relative to this file so the application works from VS Code,
the command line, and Streamlit Community Cloud without machine-specific paths.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
DB_DIR = ROOT / "database"
MODEL_DIR = ROOT / "models"
SQL_DIR = ROOT / "sql"
NOTEBOOK_DIR = ROOT / "notebooks"

RAW_CSV = RAW_DIR / "Telco-Customer-Churn.csv"
CLEAN_CSV = PROCESSED_DIR / "cleaned_churn.csv"
SCORED_CSV = PROCESSED_DIR / "scored_customers.csv"
CLEANING_REPORT = PROCESSED_DIR / "cleaning_report.json"
DB_PATH = DB_DIR / "churn.db"
SQL_FILE = SQL_DIR / "analysis_queries.sql"

MODEL_PATH = MODEL_DIR / "churn_pipeline.pkl"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
IMPORTANCE_PATH = MODEL_DIR / "feature_importance.csv"
EVALUATION_PATH = MODEL_DIR / "evaluation_results.json"

TARGET = "Churn"
ID_COLUMN = "customerID"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Risk bands are configurable starting points, not clinically/business-calibrated
# cut-offs. They should be recalibrated against retention offer cost and capacity.
RISK_LOW_MAX = 0.30   # probability < 0.30 -> Low risk
RISK_HIGH_MIN = 0.60  # probability >= 0.60 -> High risk
RISK_ORDER = ["High Risk", "Medium Risk", "Low Risk"]
RISK_COLORS = {
    "High Risk": "#D64550",
    "Medium Risk": "#E8A33D",
    "Low Risk": "#2E9E7B",
}

# Rule-of-thumb thresholds used by the retention strategy engine.
SHORT_TENURE_MONTHS = 12
HIGH_CHARGE_QUANTILE = 0.75  # computed from the scored population at runtime

RANDOM_STATE = 42
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.20  # fraction of the full data, taken from the training side

PRIMARY_COLOR = "#1F4E79"
ACCENT_COLOR = "#00A6A6"
BACKGROUND_COLOR = "#F5F7FA"
