"""Page 2 — Customer Analytics with interactive segmentation filters."""

import streamlit as st

from config import CATEGORICAL_FEATURES, RISK_ORDER
from src.eda import (
    chart_by_binary,
    chart_by_contract,
    chart_by_payment_method,
    chart_by_tenure_group,
    chart_monthly_charges,
    chart_tenure_distribution,
    findings_summary,
)
from src.sql_analytics import run_query
from src.ui import empty_state, get_clean, get_scored, kpi_card, note, plot, section_header

st.markdown(
    '<div class="app-header"><h1>Customer Analytics</h1>'
    '<p>Explore demographics, services, contracts and charges. All rates respond to the filters below.</p></div>',
    unsafe_allow_html=True,
)

scored = get_scored()
clean = get_clean()

with st.expander("Filters", expanded=True):
    c1, c2, c3 = st.columns(3)
    with c1:
        contracts = st.multiselect("Contract", sorted(scored["Contract"].unique()), default=sorted(scored["Contract"].unique()))
        internet = st.multiselect("Internet service", sorted(scored["InternetService"].unique()), default=sorted(scored["InternetService"].unique()))
        payment = st.multiselect("Payment method", sorted(scored["PaymentMethod"].unique()), default=sorted(scored["PaymentMethod"].unique()))
    with c2:
        tenure_range = st.slider("Tenure (months)", 0, 72, (0, 72))
        charge_range = st.slider("Monthly charges ($)", 0.0, 120.0, (0.0, 120.0))
        risk_filter = st.multiselect("Risk category", RISK_ORDER, default=RISK_ORDER)
    with c3:
        genders = st.multiselect("Gender", sorted(scored["gender"].unique()), default=sorted(scored["gender"].unique()))
        tech = st.multiselect("Tech support", sorted(scored["TechSupport"].unique()), default=sorted(scored["TechSupport"].unique()))
        senior = st.multiselect("Senior citizen", ["No", "Yes"], default=["No", "Yes"])

filtered = scored[
    scored["Contract"].isin(contracts)
    & scored["InternetService"].isin(internet)
    & scored["PaymentMethod"].isin(payment)
    & scored["gender"].isin(genders)
    & scored["TechSupport"].isin(tech)
    & scored["risk_category"].isin(risk_filter)
    & scored["tenure"].between(*tenure_range)
    & scored["MonthlyCharges"].between(*charge_range)
]
filtered["SeniorCitizen"] = filtered["SeniorCitizen"].map({1: "Yes", 0: "No"})
filtered = filtered[filtered["SeniorCitizen"].isin(senior)]

if filtered.empty:
    empty_state()
    st.stop()

a, b, c, d = st.columns(4)
with a:
    kpi_card("Customers in view", f"{len(filtered):,}", "After applying all filters")
with b:
    kpi_card("Actual churn rate", f"{filtered['Churn'].mean():.1%}", "Historical outcome in the filtered group")
with c:
    kpi_card("Avg monthly charges", f"${filtered['MonthlyCharges'].mean():.2f}", "Mean of filtered customers")
with d:
    kpi_card("High-risk customers", f"{int((filtered['risk_category'] == 'High Risk').sum()):,}", "Model-estimated high-risk band", "#D64550")

tabs = st.tabs(["Segments & services", "Tenure & charges", "SQL segment view"])
with tabs[0]:
    section_header("Where churn is concentrated", "Charts update with the filters; interpretations are recalculated from the visible rows.")
    left, right = st.columns(2)
    with left:
        plot(chart_by_contract(filtered)[0])
    with right:
        plot(chart_by_payment_method(filtered)[0])
    left, right = st.columns(2)
    with left:
        plot(chart_by_binary(filtered, "TechSupport", "Churn by tech support")[0])
    with right:
        plot(chart_by_binary(filtered, "OnlineSecurity", "Churn by online security")[0])
    left, right = st.columns(2)
    with left:
        plot(chart_by_binary(filtered, "gender", "Churn by gender")[0])
    with right:
        plot(chart_by_binary(filtered, "Dependents", "Churn by dependents")[0])

with tabs[1]:
    left, right = st.columns(2)
    with left:
        plot(chart_by_tenure_group(filtered)[0])
    with right:
        plot(chart_tenure_distribution(filtered)[0])
    left, right = st.columns(2)
    with left:
        plot(chart_monthly_charges(filtered)[0])
    with right:
        plot(chart_by_binary(filtered, "SeniorCitizen", "Churn by senior citizen status")[0])

with tabs[2]:
    st.caption("Queries executed against database/churn.db via src/sql_analytics.py")
    st.dataframe(run_query("segment_retention_ranking"), hide_index=True, width="stretch")
    st.dataframe(run_query("monthly_charge_bands"), hide_index=True, width="stretch")

note(
    "Churn by segment is descriptive and can reflect confounding (for example, contract length and tenure "
    "are related). Use the model explanations on the Churn Prediction page for customer-specific drivers."
)
