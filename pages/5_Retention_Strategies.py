"""Page 5 — Segment-level retention strategy engine and campaign prioritisation."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.retention_strategy import DISCLAIMER, campaign_summary, recommend_for_customer
from src.sql_analytics import run_query
from src.ui import get_scored, insight, kpi_card, note, plot, section_header

st.markdown(
    '<div class="app-header"><h1>Retention Strategies</h1>'
    '<p>Rule-based actions tied to each customer\'s attributes and predicted risk — prioritised by revenue exposure.</p></div>',
    unsafe_allow_html=True,
)

scored = get_scored()
high_risk = scored[scored["risk_category"] == "High Risk"].copy()

a, b, c = st.columns(3)
with a:
    kpi_card("High-risk customers", f"{len(high_risk):,}", "Probability >= 0.60")
with b:
    kpi_card("High-risk MRR", f"${high_risk['MonthlyCharges'].sum():,.0f}", "Monthly revenue attached to high-risk customers", "#D64550")
with c:
    kpi_card("Expected exposure", f"${high_risk['expected_revenue_exposure'].sum():,.0f}", "High-risk charges x probability", "#E8A33D")

section_header("Where high-risk customers cluster", "Counts and revenue exposure by contract (SQL) and service configuration.")
left, right = st.columns(2)
with left:
    sql_segments = run_query("risk_contract_crosstab")
    sql_segments = sql_segments[sql_segments["risk_category"] == "High Risk"]
    st.dataframe(sql_segments, hide_index=True, width="stretch")
with right:
    if not high_risk.empty:
        grouped = (
            high_risk.groupby("InternetService")
            .agg(customers=("customerID", "count"), mrr=("MonthlyCharges", "sum"))
            .reset_index()
            .sort_values("mrr", ascending=False)
        )
        fig = go.Figure(
            go.Bar(
                x=grouped["InternetService"], y=grouped["mrr"], marker_color="#1F4E79",
                customdata=grouped["customers"].values,
                hovertemplate="%{x}<br>MRR: $%{y:,.0f}<br>Customers: %{customdata:,}<extra></extra>",
            )
        )
        fig.update_layout(title="High-risk MRR by internet service", yaxis_title="Monthly revenue ($)", template="plotly_white", height=400)
        plot(fig)

section_header("Recommended actions", "A customer can appear in more than one action group; counts overlap by design.")
campaigns = campaign_summary(high_risk)
if campaigns.empty:
    st.info("No high-risk customers to prioritise.")
else:
    display = campaigns.copy()
    display["avg_probability"] = display["avg_probability"].map(lambda v: f"{v:.1%}")
    display["monthly_revenue_exposure"] = display["monthly_revenue_exposure"].map(lambda v: f"${v:,.0f}")
    st.dataframe(
        display.rename(columns={
            "action": "Recommended action", "customers": "Customers affected",
            "avg_probability": "Avg probability", "monthly_revenue_exposure": "MRR exposure", "priority": "Priority",
        }).sort_values("Priority"),
        hide_index=True,
        width="stretch",
    )
    fig = go.Figure(
        go.Bar(
            x=campaigns.sort_values("customers")["customers"],
            y=campaigns.sort_values("customers")["action"],
            orientation="h", marker_color="#00A6A6",
            hovertemplate="%{y}<br>Customers: %{x:,}<extra></extra>",
        )
    )
    fig.update_layout(title="Customers affected by each recommended action", xaxis_title="Customers", template="plotly_white", height=440)
    plot(fig)

    top = campaigns.sort_values(["priority", "monthly_revenue_exposure"], ascending=[True, False]).head(3)
    lines = []
    for row in top.itertuples(index=False):
        reason = ""
        for _, customer in high_risk.iterrows():
            rec = recommend_for_customer(customer)
            match = next((item["why"] for item in rec["actions"] if item["action"] == row.action), "")
            if match:
                reason = match
                break
        lines.append(
            f"**{row.action}** — {int(row.customers):,} customers, ${row.monthly_revenue_exposure:,.0f} MRR exposure. {reason}"
        )
    insight("Prioritised starting points for a retention campaign:<br>" + "<br>".join(lines))

note(DISCLAIMER + " Exposure figures are estimates based on predicted risk, not confirmed cancellations.")
