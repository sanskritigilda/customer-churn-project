"""Streamlit entry point for Customer Churn Prediction & Retention Strategy.

Run: streamlit run app.py
Navigation uses st.navigation so every page shares this setup and design system.
"""

import streamlit as st

from src.ui import load_css

st.set_page_config(
    page_title="Churn Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)
load_css()

st.sidebar.markdown(
    """
    <div style="padding:0.6rem 0.2rem 1rem 0.2rem">
        <div style="font-size:1.15rem;font-weight:700;color:#FFFFFF">Churn Intelligence</div>
        <div style="font-size:0.78rem;color:#BDD2E4">Telco retention analytics</div>
    </div>
    """,
    unsafe_allow_html=True,
)

pages = [
    st.Page("pages/1_Executive_Overview.py", title="Executive Overview", icon=":material/dashboard:"),
    st.Page("pages/2_Customer_Analytics.py", title="Customer Analytics", icon=":material/people:"),
    st.Page("pages/3_Churn_Prediction.py", title="Churn Prediction", icon=":material/psychology:"),
    st.Page("pages/4_High_Risk_Customers.py", title="High-Risk Customers", icon=":material/warning:"),
    st.Page("pages/5_Retention_Strategies.py", title="Retention Strategies", icon=":material/handshake:"),
    st.Page("pages/6_Model_Performance.py", title="Model Performance", icon=":material/analytics:"),
]

navigation = st.navigation(pages)
navigation.run()
