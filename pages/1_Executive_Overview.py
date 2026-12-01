"""Page 1 — Executive Overview (KPIs driven by SQL plus model estimates)."""

import plotly.graph_objects as go
import streamlit as st

from src.eda import chart_by_contract, chart_churn_distribution
from src.revenue_analysis import revenue_by_risk_segment, revenue_summary
from src.risk_segmentation import segment_summary, threshold_note
from src.sql_analytics import run_query
from src.ui import get_scored, insight, kpi_card, note, plot, section_header

st.markdown(
    '<div class="app-header"><h1>Executive Overview</h1>'
    '<p>Churn, risk and revenue exposure at a glance — computed from the cleaned dataset and model scores.</p></div>',
    unsafe_allow_html=True,
)

kpi = run_query("overview_kpis").iloc[0]
revenue = revenue_summary()
scored = get_scored()
segments = segment_summary(scored)

c1, c2, c3, c4 = st.columns(4)
with c1:
    kpi_card("Total customers", f"{int(kpi.total_customers):,}", "Distinct cleaned customer records")
with c2:
    kpi_card("Churned customers", f"{int(kpi.churned_customers):,}", "Historical Churn = 1 in the dataset")
with c3:
    kpi_card("Churn rate", f"{kpi.churn_rate_pct:.1f}%", "Churned / total customers")
with c4:
    kpi_card("Retention rate", f"{kpi.retention_rate_pct:.1f}%", "Retained / total customers")

c5, c6, c7, c8 = st.columns(4)
with c5:
    kpi_card("High-risk customers", f"{len(scored[scored.risk_category == 'High Risk']):,}", threshold_note(), "#D64550")
with c6:
    kpi_card("High-risk MRR exposure", f"${revenue['high_risk_exposure']:,.0f}", "Estimated monthly revenue attached to high-risk customers", "#D64550")
with c7:
    kpi_card("Expected MRR exposure", f"${revenue['expected_exposure']:,.0f}", "Sum of monthly charges x churn probability", "#E8A33D")
with c8:
    kpi_card("Total MRR", f"${revenue['total_mrr']:,.0f}", "Sum of monthly charges across all customers")

section_header("Churn and risk composition", "The two views are complementary: historical outcome on the left, model-estimated risk on the right.")
left, right = st.columns(2)
with left:
    fig, _ = chart_churn_distribution(scored)
    fig.update_layout(title="Historical churn vs retention")
    plot(fig)
with right:
    fig = go.Figure(
        go.Bar(
            x=segments["risk_category"],
            y=segments["total_monthly_revenue"],
            marker_color=["#D64550", "#E8A33D", "#2E9E7B"],
            customdata=segments[["customers", "share_pct"]].values,
            hovertemplate="<b>%{x}</b><br>MRR: $%{y:,.0f}<br>Customers: %{customdata[0]:,}<br>Share: %{customdata[1]:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(title="Monthly revenue by predicted risk segment", yaxis_title="Monthly revenue ($)", template="plotly_white", height=420)
    plot(fig)

left, right = st.columns(2)
with left:
    fig, _ = chart_by_contract(scored)
    plot(fig)
with right:
    fig = go.Figure(
        go.Bar(
            x=segments["risk_category"],
            y=segments["customers"],
            marker_color=["#D64550", "#E8A33D", "#2E9E7B"],
            text=segments["share_pct"].round(1).astype(str) + "%",
            textposition="outside",
        )
    )
    fig.update_layout(title="Customer risk distribution", yaxis_title="Customers", template="plotly_white", height=420)
    plot(fig)

contract = run_query("churn_by_contract")
worst = contract.iloc[0]
best = contract.iloc[-1]
high = segments.set_index("risk_category").loc["High Risk"]
insight(
    f"{worst['Contract']} customers churn at {worst['churn_rate_pct']:.1f}% versus "
    f"{best['churn_rate_pct']:.1f}% for {best['Contract']}. "
    f"{int(high['customers']):,} customers ({high['share_pct']:.1f}%) are in the high-risk band, "
    f"holding ${high['total_monthly_revenue']:,.0f} of monthly revenue. "
    f"Probability-weighted expected exposure is ${revenue['expected_exposure']:,.0f} "
    f"({revenue['expected_share_pct']:.1f}% of total MRR)."
)
note(
    "Revenue exposure is an estimate, not lost revenue. Risk scores are 5-fold out-of-fold "
    "predictions, so no customer is scored by a model trained on that customer. "
    + threshold_note()
)
