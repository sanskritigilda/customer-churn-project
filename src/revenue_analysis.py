"""Revenue-at-risk analysis with explicit, documented formulas.

1. High-risk revenue exposure = SUM(MonthlyCharges WHERE risk = High).
   This is monthly recurring revenue attached to high-risk customers — not
   revenue already lost.
2. Expected revenue exposure = SUM(MonthlyCharges x churn_probability).
   This is a probability-weighted estimate, not an invoice or a forecast of
   confirmed cancellations.
"""

from __future__ import annotations

import pandas as pd

from config import RISK_HIGH_MIN
from src.prediction import load_scored_data
from src.risk_segmentation import segment_summary

FORMULAS = {
    "high_risk_exposure": "SUM(MonthlyCharges) for customers with churn_probability >= 0.60",
    "expected_exposure": "SUM(MonthlyCharges * churn_probability) across all customers",
    "high_risk_share": "high_risk_exposure / total_MRR",
    "expected_share": "expected_exposure / total_MRR",
}


def revenue_summary(scored: pd.DataFrame | None = None) -> dict:
    """Compute revenue exposure metrics from scored customer data."""
    if scored is None:
        scored = load_scored_data()
    if scored.empty:
        return {}
    total_mrr = float(scored["MonthlyCharges"].sum())
    high_risk = scored[scored["risk_category"] == "High Risk"]
    high_risk_exposure = float(high_risk["MonthlyCharges"].sum())
    expected_exposure = float(scored["expected_revenue_exposure"].sum())
    return {
        "total_mrr": round(total_mrr, 2),
        "high_risk_customers": int(len(high_risk)),
        "high_risk_exposure": round(high_risk_exposure, 2),
        "high_risk_share_pct": round(100 * high_risk_exposure / total_mrr, 2),
        "expected_exposure": round(expected_exposure, 2),
        "expected_share_pct": round(100 * expected_exposure / total_mrr, 2),
        "avg_high_risk_monthly_charges": round(
            float(high_risk["MonthlyCharges"].mean()) if not high_risk.empty else 0.0, 2
        ),
        "high_risk_threshold": RISK_HIGH_MIN,
    }


def revenue_by_risk_segment(scored: pd.DataFrame | None = None) -> pd.DataFrame:
    """Monthly revenue and expected exposure by risk band."""
    if scored is None:
        scored = load_scored_data()
    summary = segment_summary(scored)
    expected = (
        scored.groupby("risk_category")["expected_revenue_exposure"]
        .sum()
        .round(2)
        .rename("expected_revenue_exposure")
    )
    return summary.merge(
        expected, left_on="risk_category", right_index=True, how="left"
    ).fillna({"expected_revenue_exposure": 0.0})


def top_high_risk_revenue(scored: pd.DataFrame | None = None, n: int = 25) -> pd.DataFrame:
    """Highest-value high-risk customers for prioritised outreach."""
    if scored is None:
        scored = load_scored_data()
    columns = [
        "customerID",
        "tenure",
        "Contract",
        "MonthlyCharges",
        "churn_probability",
        "expected_revenue_exposure",
        "recommended_action",
    ]
    high_risk = scored[scored["risk_category"] == "High Risk"]
    return high_risk.sort_values("MonthlyCharges", ascending=False)[columns].head(n)


def main() -> None:
    summary = revenue_summary()
    print("Revenue exposure (estimates, not actual losses):")
    for key, value in summary.items():
        print(f"  {key:<30} {value}")
    print("\nBy segment:")
    print(revenue_by_risk_segment().to_string(index=False))
    print("\nFormulas:")
    for key, value in FORMULAS.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
