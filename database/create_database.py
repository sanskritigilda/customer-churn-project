"""Build the SQLite database from processed data.

Usage: python -m database.create_database

The `predictions` table is populated from data/processed/scored_customers.csv
when that file exists (it is created by `python -m src.prediction`). Before
scoring, the table is intentionally empty — no placeholder predictions are
invented. Re-run this script after scoring to refresh SQL-backed analytics.
"""

from __future__ import annotations

import sqlite3

import pandas as pd

from config import CLEAN_CSV, DB_PATH, SCORED_CSV

CUSTOMER_DDL = """
CREATE TABLE customers (
    customerID TEXT PRIMARY KEY,
    gender TEXT,
    SeniorCitizen INTEGER,
    Partner TEXT,
    Dependents TEXT,
    tenure INTEGER,
    PhoneService TEXT,
    MultipleLines TEXT,
    InternetService TEXT,
    OnlineSecurity TEXT,
    OnlineBackup TEXT,
    DeviceProtection TEXT,
    TechSupport TEXT,
    StreamingTV TEXT,
    StreamingMovies TEXT,
    Contract TEXT,
    PaperlessBilling TEXT,
    PaymentMethod TEXT,
    MonthlyCharges REAL,
    TotalCharges REAL,
    Churn INTEGER
);
"""

PREDICTION_DDL = """
CREATE TABLE predictions (
    customerID TEXT PRIMARY KEY,
    churn_probability REAL NOT NULL,
    risk_category TEXT NOT NULL,
    expected_revenue_exposure REAL NOT NULL,
    FOREIGN KEY (customerID) REFERENCES customers(customerID)
);
"""


def build_database(db_path=DB_PATH, clean_csv=CLEAN_CSV, scored_csv=SCORED_CSV) -> dict:
    """(Re)create the database and return row counts."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    customers = pd.read_csv(clean_csv)
    scored = pd.read_csv(scored_csv) if pd.io.common.file_exists(scored_csv) else None

    with sqlite3.connect(db_path) as conn:
        conn.execute("DROP TABLE IF EXISTS predictions")
        conn.execute("DROP TABLE IF EXISTS customers")
        conn.execute(CUSTOMER_DDL)
        conn.execute(PREDICTION_DDL)
        customers.to_sql("customers", conn, if_exists="append", index=False)

        if scored is not None:
            cols = ["customerID", "churn_probability", "risk_category", "expected_revenue_exposure"]
            missing = [c for c in cols if c not in scored.columns]
            if missing:
                raise ValueError(f"Scored file is missing columns: {missing}")
            scored[cols].to_sql("predictions", conn, if_exists="append", index=False)

        conn.execute("CREATE INDEX idx_customers_churn ON customers(Churn)")
        conn.execute("CREATE INDEX idx_customers_contract ON customers(Contract)")
        conn.execute("CREATE INDEX idx_customers_tenure ON customers(tenure)")
        conn.commit()
        counts = {
            "customers": conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0],
            "predictions": conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0],
        }
    return counts


def main() -> None:
    counts = build_database()
    print(f"Database created at {DB_PATH}")
    print(f"customers: {counts['customers']:,} | predictions: {counts['predictions']:,}")


if __name__ == "__main__":
    main()
