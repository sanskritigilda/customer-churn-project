"""Page 3 — Predict and explain churn for an existing or hypothetical customer."""

import plotly.graph_objects as go
import streamlit as st

from config import RISK_COLORS
from src.explainability import explain_customer
from src.prediction import predict_new_customer
from src.retention_strategy import recommend_for_customer
from src.ui import get_scored, note, plot, risk_badge, section_header

st.markdown(
    '<div class="app-header"><h1>Churn Prediction</h1>'
    '<p>Model-backed probability, grounded reasons and a rule-based retention suggestion.</p></div>',
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Explaining this customer...")
def explain_existing(customer_id: str) -> dict:
    row = get_scored().set_index("customerID").loc[customer_id]
    return explain_customer(row)


def show_result(probability: float, risk: str, explanation: dict, recommendation: dict) -> None:
    color = RISK_COLORS.get(risk, "#5C6B73")
    gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(probability * 100, 1),
            number={"suffix": "%", "font": {"size": 34, "color": color}},
            title={"text": "Predicted churn probability"},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 30], "color": "#D9F1E9"},
                    {"range": [30, 60], "color": "#FDF0D5"},
                    {"range": [60, 100], "color": "#F8DEE0"},
                ],
            },
        )
    )
    gauge.update_layout(height=310, margin=dict(t=40, b=10), template="plotly_white")
    left, right = st.columns([1, 2])
    with left:
        plot(gauge)
        st.markdown(risk_badge(risk), unsafe_allow_html=True)
    with right:
        st.markdown("**Why the model made this prediction**")
        st.info(explanation["plain_language"])
        st.caption(f"Explanation method: {explanation['method']}")

    section_header("Customer-level drivers", "Positive values increase predicted churn risk; negative values are associated with retention.")
    drivers = explanation["drivers"].copy()
    drivers["probability_change_pp"] = drivers["probability_change_pp"].map(lambda v: f"{v:+.2f}")
    st.dataframe(
        drivers.rename(columns={"probability_change_pp": "Approx. change (percentage points)"}),
        hide_index=True,
        width="stretch",
    )

    section_header("Retention recommendation")
    st.success(recommendation["plain_language"])


tabs = st.tabs(["Existing customer", "New hypothetical customer"])
with tabs[0]:
    scored = get_scored()
    customer_ids = sorted(scored["customerID"].astype(str).tolist())
    selected = st.selectbox("Search and select a customer ID", customer_ids, index=0)
    row = scored.set_index("customerID").loc[selected]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Tenure", f"{int(row['tenure'])} months")
    col2.metric("Contract", str(row["Contract"]))
    col3.metric("Monthly charges", f"${float(row['MonthlyCharges']):.2f}")
    col4.metric("Actual outcome", "Churned" if int(row["Churn"]) == 1 else "Retained")

    explanation = explain_existing(selected)
    recommendation = recommend_for_customer(row)
    show_result(float(row["churn_probability"]), str(row["risk_category"]), explanation, recommendation)

with tabs[1]:
    st.caption("Enter attributes to score a hypothetical customer with the saved production model.")

    with st.form("new_customer_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior citizen", [0, 1], format_func=lambda v: "Yes" if v else "No")
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
            tenure = st.slider("Tenure (months)", 0, 72, 6)
        with c2:
            phone = st.selectbox("Phone service", ["Yes", "No"])
            internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless billing", ["Yes", "No"])
            payment = st.selectbox("Payment method", sorted(get_scored()["PaymentMethod"].unique().tolist()))
        with c3:
            multiple = "No phone service" if phone == "No" else st.selectbox("Multiple lines", ["Yes", "No"])
            if internet == "No":
                security = backup = protection = support = tv = movies = "No internet service"
            else:
                security = st.selectbox("Online security", ["Yes", "No"])
                backup = st.selectbox("Online backup", ["Yes", "No"])
                protection = st.selectbox("Device protection", ["Yes", "No"])
                support = st.selectbox("Tech support", ["Yes", "No"])
                tv = st.selectbox("Streaming TV", ["Yes", "No"])
                movies = st.selectbox("Streaming movies", ["Yes", "No"])
            monthly = st.number_input("Monthly charges ($)", 0.0, 200.0, 70.0, 0.5)
            total = st.number_input("Total charges ($)", 0.0, 20000.0, round(70.0 * max(tenure, 1), 2), 1.0)
        submitted = st.form_submit_button("Predict churn", width="stretch")

    if submitted:
        payload = {
            "gender": gender, "SeniorCitizen": senior, "Partner": partner,
            "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
            "MultipleLines": multiple, "InternetService": internet,
            "OnlineSecurity": security, "OnlineBackup": backup,
            "DeviceProtection": protection, "TechSupport": support,
            "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
            "PaperlessBilling": paperless, "PaymentMethod": payment,
            "MonthlyCharges": monthly, "TotalCharges": total,
        }
        try:
            result = predict_new_customer(payload)
            show_result(
                result["churn_probability"],
                result["risk_category"],
                result["explanation"],
                result["recommendation"],
            )
        except Exception as error:
            st.error(f"Prediction failed: {error}")
    else:
        note("The form uses the saved model pipeline and the same explanation engine as existing customers.")

note(
    "Explanations are model attributions, not causal proof. Retention recommendations are "
    "hypotheses that should be tested with controlled campaigns before measuring impact."
)
