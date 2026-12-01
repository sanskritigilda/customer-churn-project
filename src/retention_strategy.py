"""Rule-based, explainable retention recommendations.

Rules use only the customer's attributes and model risk band. They are
hypotheses for campaigns, NOT proven treatments: effectiveness must be tested
with controlled experiments before any claim is made.
"""

from __future__ import annotations

import pandas as pd

from config import (
    HIGH_CHARGE_QUANTILE,
    RISK_HIGH_MIN,
    SHORT_TENURE_MONTHS,
)
from src.explainability import risk_category

DISCLAIMER = (
    "These recommendations are rule-based hypotheses derived from model risk and "
    "customer attributes. Their effectiveness has not been tested; measure impact "
    "with a controlled retention experiment before scaling."
)


def high_charge_cutoff(scored: pd.DataFrame | None = None) -> float:
    """Data-driven high-charge threshold (75th percentile by default)."""
    if scored is not None and "MonthlyCharges" in scored:
        return float(scored["MonthlyCharges"].quantile(HIGH_CHARGE_QUANTILE))
    return 90.0  # documented fallback for single-customer calls without a population


def recommend_for_customer(customer: pd.Series, cutoff: float | None = None) -> dict:
    """Return prioritised actions for one customer."""
    probability = float(customer.get("churn_probability", 0.0))
    risk = risk_category(probability)
    charge_cutoff = high_charge_cutoff() if cutoff is None else cutoff
    actions: list[dict] = []

    def add(action: str, why: str, priority: int) -> None:
        actions.append({"action": action, "why": why, "priority": priority})

    if risk in ("High Risk", "Medium Risk"):
        if str(customer.get("Contract")) == "Month-to-month":
            add(
                "Offer a 12-month contract trial with a price lock",
                "Month-to-month customers can leave without notice, and this contract carries a high churn rate in the data.",
                1,
            )
        if float(customer.get("MonthlyCharges", 0)) >= charge_cutoff:
            add(
                "Schedule a plan and pricing review with a right-sized package",
                f"Monthly charges are ${float(customer['MonthlyCharges']):.2f}, at or above the "
                f"${charge_cutoff:.2f} high-charge cutoff, so offer cost and bill value both matter.",
                2,
            )
        if str(customer.get("TechSupport")) == "No" and str(customer.get("InternetService")) != "No":
            add(
                "Offer a free tech-support onboarding session or trial",
                "The customer has internet service but no tech-support subscription, a segment with elevated churn.",
                3,
            )
        if int(customer.get("tenure", 99)) <= SHORT_TENURE_MONTHS:
            add(
                "Enrol in a first-year onboarding and engagement campaign",
                f"Tenure is {int(customer['tenure'])} months (<= {SHORT_TENURE_MONTHS}), where churn is concentrated.",
                4,
            )
        if str(customer.get("InternetService")) == "Fiber optic" and (
            str(customer.get("OnlineSecurity")) == "No" or str(customer.get("TechSupport")) == "No"
        ):
            add(
                "Proactive service-quality check and support outreach",
                "Fiber-optic service without security or support is a high-churn configuration in the data.",
                2,
            )
        if str(customer.get("PaymentMethod")) == "Electronic check":
            add(
                "Invite the customer to switch to automatic payment",
                "Electronic-check payment is associated with higher churn; adoption incentives should be tested, not assumed effective.",
                5,
            )
    else:
        add(
            "Standard monitoring; no immediate offer recommended",
            "Predicted risk is below the high-risk threshold, so a costly offer is not justified by this model alone.",
            9,
        )

    actions.sort(key=lambda item: item["priority"])
    primary = actions[0]["action"] if actions else "No action"
    if risk == "High Risk":
        summary = (
            f"High-risk customer ({probability:.1%} predicted churn). Recommended first action: "
            f"{primary}. " + " Also consider: " + "; ".join(a["action"] for a in actions[1:3]) + "."
            if len(actions) > 1
            else f"High-risk customer ({probability:.1%}). Recommended action: {primary}."
        )
    else:
        summary = f"{risk} customer ({probability:.1%} predicted churn). Recommended action: {primary}."

    return {
        "risk_category": risk,
        "primary_action": primary,
        "actions": actions,
        "plain_language": f"{summary} {DISCLAIMER}",
        "disclaimer": DISCLAIMER,
    }


def add_recommendations(scored: pd.DataFrame) -> pd.DataFrame:
    """Attach recommendation columns to a scored customer table."""
    cutoff = high_charge_cutoff(scored)
    output = scored.copy()
    recommendations = output.apply(
        lambda row: recommend_for_customer(row, cutoff=cutoff), axis=1
    )
    output["recommended_action"] = [r["primary_action"] for r in recommendations]
    output["action_reason"] = [
        r["actions"][0]["why"] if r["actions"] else "" for r in recommendations
    ]
    return output


def campaign_summary(high_risk_customers: pd.DataFrame) -> pd.DataFrame:
    """Aggregate recommended actions across a high-risk population.

    Customers can appear in more than one action group, so counts overlap.
    """
    if high_risk_customers.empty:
        return pd.DataFrame(
            columns=["action", "customers", "avg_probability", "monthly_revenue_exposure", "priority"]
        )
    expanded = []
    for row in high_risk_customers.itertuples(index=False):
        rec = recommend_for_customer(pd.Series(row._asdict()), cutoff=high_charge_cutoff(high_risk_customers))
        for item in rec["actions"]:
            expanded.append(
                {
                    "action": item["action"],
                    "customers": 1,
                    "avg_probability": float(row.churn_probability),
                    "monthly_revenue_exposure": float(row.MonthlyCharges),
                    "priority": item["priority"],
                }
            )
    table = pd.DataFrame(expanded).groupby("action").agg(
        customers=("customers", "sum"),
        avg_probability=("avg_probability", "mean"),
        monthly_revenue_exposure=("monthly_revenue_exposure", "sum"),
        priority=("priority", "min"),
    )
    return table.sort_values(["priority", "customers"], ascending=[True, False]).reset_index()
