
import streamlit as st


st.set_page_config(
    page_title="Fraud ROI Simulator",
    page_icon="💰",
    layout="wide"
)

st.title("Fraud Detection ROI Simulator")

st.write(
    "Estimate the potential financial impact of a fraud "
    "detection system using hypothetical business assumptions."
)

st.divider()

# --------------------------------------------------
# INPUT PARAMETERS
# --------------------------------------------------

st.subheader("Business Assumptions")

col1, col2 = st.columns(2)

with col1:
    monthly_transactions = st.number_input(
        "Monthly Transaction Volume",
        min_value=1000,
        value=100000,
        step=10000
    )

    average_amount = st.number_input(
        "Average Transaction Amount",
        min_value=1.0,
        value=2000.0,
        step=100.0
    )

    fraud_rate = st.slider(
        "Estimated Fraud Rate (%)",
        min_value=0.01,
        max_value=10.0,
        value=0.5,
        step=0.01
    )

with col2:
    detection_rate = st.slider(
        "Fraud Detection Rate (%)",
        min_value=0,
        max_value=100,
        value=80
    )

    false_positive_rate = st.slider(
        "False Positive Rate (%)",
        min_value=0,
        max_value=20,
        value=2
    )

    recovery_rate = st.slider(
        "Estimated Recovery Rate (%)",
        min_value=0,
        max_value=100,
        value=60
    )

investigation_cost = st.number_input(
    "Investigation Cost per Flagged Transaction",
    min_value=0.0,
    value=50.0,
    step=10.0
)

# --------------------------------------------------
# CALCULATIONS
# --------------------------------------------------

fraud_transactions = monthly_transactions * fraud_rate / 100

genuine_transactions = monthly_transactions - fraud_transactions

detected_fraud = fraud_transactions * detection_rate / 100

missed_fraud = fraud_transactions - detected_fraud

false_positives = genuine_transactions * false_positive_rate / 100

total_alerts = detected_fraud + false_positives

total_fraud_exposure = fraud_transactions * average_amount

detected_fraud_value = detected_fraud * average_amount

recovered_value = detected_fraud_value * recovery_rate / 100

total_investigation_cost = total_alerts * investigation_cost

net_estimated_benefit = recovered_value - total_investigation_cost

annual_estimated_benefit = net_estimated_benefit * 12

# --------------------------------------------------
# RESULTS
# --------------------------------------------------

st.divider()
st.subheader("Estimated Monthly Results")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Fraud Exposure",
    f"{total_fraud_exposure:,.0f}"
)

col2.metric(
    "Detected Fraud Value",
    f"{detected_fraud_value:,.0f}"
)

col3.metric(
    "Estimated Recovered Value",
    f"{recovered_value:,.0f}"
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Alerts",
    f"{total_alerts:,.0f}"
)

col2.metric(
    "Investigation Cost",
    f"{total_investigation_cost:,.0f}"
)

col3.metric(
    "Net Estimated Benefit",
    f"{net_estimated_benefit:,.0f}"
)

st.divider()

st.subheader("Fraud Detection Summary")

col1, col2, col3 = st.columns(3)

col1.metric("Estimated Fraud Transactions", f"{fraud_transactions:,.0f}")
col2.metric("Detected Fraud Transactions", f"{detected_fraud:,.0f}")
col3.metric("Missed Fraud Transactions", f"{missed_fraud:,.0f}")

st.subheader("Annual Business Impact")

st.metric(
    "Estimated Annual Net Benefit",
    f"{annual_estimated_benefit:,.0f}"
)

st.caption(
    "All amounts use the same unspecified currency unit as the "
    "average transaction amount. Results are hypothetical estimates, "
    "not actual business savings. The calculation assumes detected "
    "fraud has the stated recovery rate and excludes other operating "
    "costs, model development costs and indirect benefits. "
)
