"""Reusable EDA charts with a short business interpretation for each chart.

Every function returns (figure, insight_text). The insight text is computed from
the dataframe passed in — it is never copied from a tutorial or hardcoded.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from config import ACCENT_COLOR, PRIMARY_COLOR, TARGET

COLOR_CHURN = "#D64550"
COLOR_RETAIN = "#2E9E7B"
PALETTE = [PRIMARY_COLOR, ACCENT_COLOR, "#E8A33D", "#7B61FF", "#5C6B73"]

TENURE_BINS = [-1, 6, 12, 24, 48, 72]
TENURE_LABELS = ["0-6 months", "7-12 months", "13-24 months", "25-48 months", "49-72 months"]


def with_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Add display-only columns without changing model inputs."""
    out = df.copy()
    out["Churn status"] = out[TARGET].map({1: "Churned", 0: "Retained"})
    out["SeniorCitizen"] = out["SeniorCitizen"].map({1: "Yes", 0: "No"})
    return out


def overview_metrics(df: pd.DataFrame) -> dict:
    """Customer overview statistics used by the notebook and the README."""
    return {
        "total_customers": int(len(df)),
        "churned_customers": int(df[TARGET].sum()),
        "retained_customers": int((1 - df[TARGET]).sum()),
        "churn_rate": float(df[TARGET].mean()),
        "retention_rate": float(1 - df[TARGET].mean()),
        "average_tenure_months": float(df["tenure"].mean()),
        "average_monthly_charges": float(df["MonthlyCharges"].mean()),
        "total_monthly_revenue": float(df["MonthlyCharges"].sum()),
    }


def rate_by(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Churn rate, customer count and churned count by a categorical column."""
    table = (
        df.groupby(column, dropna=False, observed=True)[TARGET]
        .agg(churn_rate="mean", customers="count", churned="sum")
        .reset_index()
        .sort_values("churn_rate", ascending=False)
    )
    table["churn_rate_pct"] = table["churn_rate"] * 100
    return table


def _rate_bar(table: pd.DataFrame, column: str, title: str) -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=table[column].astype(str),
            y=table["churn_rate_pct"],
            marker_color=COLOR_CHURN,
            customdata=table[["customers", "churned"]].values,
            hovertemplate=(
                "<b>%{x}</b><br>Churn rate: %{y:.1f}%"
                "<br>Customers: %{customdata[0]:,}<br>Churned: %{customdata[1]:,}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title=column,
        yaxis_title="Churn rate (%)",
        yaxis_range=[0, max(10, float(table["churn_rate_pct"].max()) * 1.2)],
        template="plotly_white",
        height=420,
        margin=dict(t=60, b=40),
    )
    return fig


def _gap_insight(table: pd.DataFrame, column: str) -> str:
    top, bottom = table.iloc[0], table.iloc[-1]
    return (
        f"**Interpretation:** {top[column]} customers churn most at "
        f"{top['churn_rate_pct']:.1f}% ({int(top['customers']):,} customers), versus "
        f"{bottom['churn_rate_pct']:.1f}% for {bottom[column]} — a "
        f"{top['churn_rate_pct'] - bottom['churn_rate_pct']:.1f} percentage-point gap. "
        "This segment difference is descriptive; it does not prove causation."
    )


def chart_churn_distribution(df: pd.DataFrame):
    counts = df[TARGET].value_counts().sort_index()
    fig = go.Figure(
        go.Pie(
            labels=["Retained", "Churned"],
            values=[int(counts.get(0, 0)), int(counts.get(1, 0))],
            hole=0.62,
            marker_colors=[COLOR_RETAIN, COLOR_CHURN],
            hovertemplate="%{label}: %{value:,} (%{percent})<extra></extra>",
        )
    )
    fig.update_layout(title="Churn vs retention", template="plotly_white", height=420)
    rate = counts.get(1, 0) / max(len(df), 1)
    return fig, (
        f"**Interpretation:** {counts.get(1, 0):,} of {len(df):,} customers churned "
        f"({rate:.1%}). The classes are imbalanced, so accuracy alone would be a "
        "misleading model metric."
    )


def chart_by_contract(df: pd.DataFrame):
    table = rate_by(df, "Contract")
    return _rate_bar(table, "Contract", "Churn rate by contract type"), _gap_insight(table, "Contract")


def chart_by_payment_method(df: pd.DataFrame):
    table = rate_by(df, "PaymentMethod")
    return _rate_bar(table, "PaymentMethod", "Churn rate by payment method"), _gap_insight(table, "PaymentMethod")


def chart_by_internet_service(df: pd.DataFrame):
    table = rate_by(df, "InternetService")
    return _rate_bar(table, "InternetService", "Churn rate by internet service"), _gap_insight(table, "InternetService")


def chart_by_binary(df: pd.DataFrame, column: str, title: str):
    labelled = with_labels(df)
    table = rate_by(labelled, column)
    return _rate_bar(table, column, title), _gap_insight(table, column)


def chart_by_tenure_group(df: pd.DataFrame):
    data = with_labels(df).copy()
    data["Tenure group"] = pd.cut(
        data["tenure"], bins=TENURE_BINS, labels=TENURE_LABELS
    )
    table = rate_by(data, "Tenure group").dropna(subset=["Tenure group"])
    fig = _rate_bar(table.astype({"Tenure group": str}), "Tenure group", "Churn rate by tenure group")
    top = table.iloc[0]
    return fig, (
        f"**Interpretation:** churn is concentrated early in the customer lifecycle: "
        f"{top['Tenure group']} customers churn at {top['churn_rate_pct']:.1f}%. "
        "Early-life onboarding is therefore a sensible place to test retention interventions."
    )


def chart_tenure_distribution(df: pd.DataFrame):
    data = with_labels(df)
    fig = px.histogram(
        data,
        x="tenure",
        color="Churn status",
        barmode="overlay",
        nbins=36,
        opacity=0.72,
        color_discrete_map={"Churned": COLOR_CHURN, "Retained": COLOR_RETAIN},
        title="Customer tenure distribution",
        labels={"tenure": "Tenure (months)"},
    )
    fig.update_layout(template="plotly_white", height=420, bargap=0.05)
    churned = data.loc[data[TARGET] == 1, "tenure"].mean()
    retained = data.loc[data[TARGET] == 0, "tenure"].mean()
    return fig, (
        f"**Interpretation:** churned customers average {churned:.1f} months of tenure "
        f"versus {retained:.1f} months for retained customers. The churned distribution "
        "is skewed toward the first year."
    )


def chart_monthly_charges(df: pd.DataFrame):
    data = with_labels(df)
    fig = px.box(
        data,
        x="Churn status",
        y="MonthlyCharges",
        color="Churn status",
        points=False,
        color_discrete_map={"Churned": COLOR_CHURN, "Retained": COLOR_RETAIN},
        title="Monthly charges by churn status",
        labels={"MonthlyCharges": "Monthly charges ($)"},
    )
    fig.update_layout(template="plotly_white", height=420, showlegend=False)
    churned = data.loc[data[TARGET] == 1, "MonthlyCharges"].mean()
    retained = data.loc[data[TARGET] == 0, "MonthlyCharges"].mean()
    return fig, (
        f"**Interpretation:** average monthly charges are ${churned:.2f} for churned "
        f"customers versus ${retained:.2f} for retained customers — a "
        f"${churned - retained:.2f} difference. Higher-bill customers deserve "
        "careful, cost-aware retention targeting."
    )


def chart_correlation_heatmap(df: pd.DataFrame):
    cols = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", TARGET]
    corr = df[cols].corr()
    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
        title="Correlation of numeric features with churn",
    )
    fig.update_layout(template="plotly_white", height=480)
    strongest = corr[TARGET].drop(TARGET).abs().idxmax()
    value = corr.loc[strongest, TARGET]
    direction = "positively" if value > 0 else "negatively"
    return fig, (
        f"**Interpretation:** {strongest} has the strongest linear association with churn "
        f"(r = {value:.2f}, {direction} correlated). Correlation is not causation and "
        "tree models can capture non-linear patterns this heatmap cannot show."
    )


def all_charts(df: pd.DataFrame) -> list[tuple[str, object, str]]:
    """Return every standard EDA chart for the notebook."""
    return [
        ("Churn vs non-churn distribution", *chart_churn_distribution(df)),
        ("Churn by contract type", *chart_by_contract(df)),
        ("Churn by tenure group", *chart_by_tenure_group(df)),
        ("Churn by payment method", *chart_by_payment_method(df)),
        ("Churn by internet service", *chart_by_internet_service(df)),
        ("Churn by monthly charges", *chart_monthly_charges(df)),
        ("Churn by senior citizen status", *chart_by_binary(df, "SeniorCitizen", "Churn by senior citizen status")),
        ("Churn by tech support", *chart_by_binary(df, "TechSupport", "Churn by tech support")),
        ("Churn by online security", *chart_by_binary(df, "OnlineSecurity", "Churn by online security")),
        ("Churn by gender", *chart_by_binary(df, "gender", "Churn by gender")),
        ("Churn by dependents", *chart_by_binary(df, "Dependents", "Churn by dependents")),
        ("Customer tenure distribution", *chart_tenure_distribution(df)),
        ("Numeric correlation heatmap", *chart_correlation_heatmap(df)),
    ]


def findings_summary(df: pd.DataFrame) -> dict:
    """Compute the headline EDA findings used in the README (no invented numbers)."""
    contract = rate_by(df, "Contract")
    payment = rate_by(df, "PaymentMethod")
    internet = rate_by(df, "InternetService")
    tech = rate_by(df, "TechSupport")
    return {
        "overview": overview_metrics(df),
        "worst_contract": {
            "value": str(contract.iloc[0]["Contract"]),
            "rate": float(contract.iloc[0]["churn_rate"]),
        },
        "best_contract": {
            "value": str(contract.iloc[-1]["Contract"]),
            "rate": float(contract.iloc[-1]["churn_rate"]),
        },
        "worst_payment_method": {
            "value": str(payment.iloc[0]["PaymentMethod"]),
            "rate": float(payment.iloc[0]["churn_rate"]),
        },
        "fiber_churn_rate": float(
            internet.loc[internet["InternetService"] == "Fiber optic", "churn_rate"].iloc[0]
        ),
        "tech_support_no_rate": float(
            tech.loc[tech["TechSupport"] == "No", "churn_rate"].iloc[0]
        ),
        "tech_support_yes_rate": float(
            tech.loc[tech["TechSupport"] == "Yes", "churn_rate"].iloc[0]
        ),
    }
