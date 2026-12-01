"""Page 4 — Filterable, sortable high-risk customer worklist."""

import streamlit as st

from config import RISK_ORDER, RISK_COLORS
from src.ui import download_csv, empty_state, get_scored, kpi_card, note, section_header

st.markdown(
    '<div class="app-header"><h1>High-Risk Customers</h1>'
    '<p>A prioritised worklist built from out-of-fold churn probabilities and customer attributes.</p></div>',
    unsafe_allow_html=True,
)

scored = get_scored()

with st.expander("Worklist filters", expanded=True):
    c1, c2, c3 = st.columns(3)
    with c1:
        risks = st.multiselect("Risk category", RISK_ORDER, default=["High Risk"])
        contracts = st.multiselect("Contract", sorted(scored["Contract"].unique()), default=sorted(scored["Contract"].unique()))
        search = st.text_input("Search customer ID", "")
    with c2:
        tenure = st.slider("Tenure (months)", 0, 72, (0, 72))
        charges = st.slider("Monthly charges ($)", 0.0, 120.0, (0.0, 120.0))
        internet = st.multiselect("Internet service", sorted(scored["InternetService"].unique()), default=sorted(scored["InternetService"].unique()))
    with c3:
        probability = st.slider("Minimum churn probability", 0.0, 1.0, 0.0, 0.05)
        tech = st.multiselect("Tech support", sorted(scored["TechSupport"].unique()), default=sorted(scored["TechSupport"].unique()))
        payment = st.multiselect("Payment method", sorted(scored["PaymentMethod"].unique()), default=sorted(scored["PaymentMethod"].unique()))

filtered = scored[
    scored["risk_category"].isin(risks)
    & scored["Contract"].isin(contracts)
    & scored["InternetService"].isin(internet)
    & scored["TechSupport"].isin(tech)
    & scored["PaymentMethod"].isin(payment)
    & scored["tenure"].between(*tenure)
    & scored["MonthlyCharges"].between(*charges)
    & (scored["churn_probability"] >= probability)
]
if search.strip():
    filtered = filtered[filtered["customerID"].str.contains(search.strip(), case=False, na=False)]

if filtered.empty:
    empty_state("No customers match these filters. Try widening the probability or charge range.")
    st.stop()

section_header("Filtered worklist", "Click a column header to sort. Download exports the exact filtered view.")
a, b, c, d = st.columns(4)
with a:
    kpi_card("Customers", f"{len(filtered):,}", "Rows in the filtered view")
with b:
    kpi_card("Monthly revenue", f"${filtered['MonthlyCharges'].sum():,.0f}", "Sum of monthly charges in view")
with c:
    kpi_card("Avg churn probability", f"{filtered['churn_probability'].mean():.1%}", "Mean out-of-fold probability")
with d:
    kpi_card("Expected exposure", f"${filtered['expected_revenue_exposure'].sum():,.0f}", "Sum of charges x probability", "#E8A33D")

view = filtered[
    [
        "customerID", "tenure", "Contract", "InternetService", "OnlineSecurity",
        "TechSupport", "PaymentMethod", "MonthlyCharges", "churn_probability",
        "risk_category", "recommended_action",
    ]
].copy()
view.columns = [
    "Customer ID", "Tenure", "Contract", "Internet", "Online security",
    "Tech support", "Payment method", "Monthly charges", "Churn probability",
    "Risk", "Recommended retention action",
]
st.dataframe(
    view.sort_values("Churn probability", ascending=False),
    hide_index=True,
    width="stretch",
    height=560,
    column_config={
        "Churn probability": st.column_config.NumberColumn(format="%.1%"),
        "Monthly charges": st.column_config.NumberColumn(format="$%.2f"),
        "Tenure": st.column_config.NumberColumn(format="%d months"),
    },
)
download_csv(view.sort_values("Churn probability", ascending=False), "high_risk_customers.csv")
note(
    f"Risk bands: Low < 0.30, Medium 0.30-0.59, High >= 0.60 (configurable in config.py). "
    f"Colours: {', '.join(f'{k} {v}' for k, v in RISK_COLORS.items())}. "
    "Probabilities are out-of-fold; recommendations are untested hypotheses."
)
