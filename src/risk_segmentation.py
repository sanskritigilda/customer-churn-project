"""Risk-band summaries with configurable thresholds from config.py."""

from __future__ import annotations

import pandas as pd

from config import RISK_HIGH_MIN, RISK_LOW_MAX, RISK_ORDER


def segment_summary(scored: pd.DataFrame) -> pd.DataFrame:
    """Count, share, charges and probability distribution for each risk band."""
    if scored.empty:
        return pd.DataFrame()
    rows = []
    total = len(scored)
    for risk in RISK_ORDER:
        group = scored[scored["risk_category"] == risk]
        if group.empty:
            rows.append(
                {
                    "risk_category": risk,
                    "customers": 0,
                    "share_pct": 0.0,
                    "avg_monthly_charges": 0.0,
                    "total_monthly_revenue": 0.0,
                    "avg_churn_probability": 0.0,
                    "median_churn_probability": 0.0,
                    "p90_churn_probability": 0.0,
                }
            )
            continue
        probability = group["churn_probability"]
        rows.append(
            {
                "risk_category": risk,
                "customers": int(len(group)),
                "share_pct": round(100 * len(group) / total, 2),
                "avg_monthly_charges": round(float(group["MonthlyCharges"].mean()), 2),
                "total_monthly_revenue": round(float(group["MonthlyCharges"].sum()), 2),
                "avg_churn_probability": round(float(probability.mean()), 4),
                "median_churn_probability": round(float(probability.median()), 4),
                "p90_churn_probability": round(float(probability.quantile(0.9)), 4),
            }
        )
    return pd.DataFrame(rows).set_index("risk_category").loc[RISK_ORDER].reset_index()


def threshold_note() -> str:
    return (
        f"Low risk: probability < {RISK_LOW_MAX:.2f}; "
        f"Medium risk: {RISK_LOW_MAX:.2f} to < {RISK_HIGH_MIN:.2f}; "
        f"High risk: >= {RISK_HIGH_MIN:.2f}. "
        "These are configurable starting bands in config.py, not calibrated costs."
    )
