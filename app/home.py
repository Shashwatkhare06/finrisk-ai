
import streamlit as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

fraud_dataset = ROOT / "data" / "raw" / "creditcard.csv"
credit_dataset = ROOT / "data" / "raw" / "application_train.csv"

st.set_page_config(
    page_title="FinRisk AI",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ FinRisk AI")
st.subheader("Financial Risk Intelligence Platform")

st.info(
    "An AI-powered portfolio project for fraud detection "
    "and credit risk prediction using public datasets."
)

col1, col2 = st.columns(2)

with col1:
    st.header("💳 Fraud Detection")
    st.write(
        "Identify suspicious financial transactions "
        "and estimate potential fraud exposure."
    )

    st.metric(
        "Dataset Status",
        "Ready" if fraud_dataset.exists() else "Pending"
    )

with col2:
    st.header("🏦 Credit Risk")
    st.write(
        "Predict loan default probability and "
        "segment borrowers based on risk."
    )

    st.metric(
        "Dataset Status",
        "Ready" if credit_dataset.exists() else "Pending"
    )

st.divider()

st.subheader("Project Development")

st.markdown("""
- [x] Python environment setup
- [x] Dependencies installation
- [x] Application foundation
- [ ] Dataset ingestion
- [ ] SQL data processing
- [ ] Fraud detection model
- [ ] Credit risk model
- [ ] Explainable AI using SHAP
- [ ] Business ROI simulator
- [ ] Power BI dashboard
""")

st.caption(
    "Educational demonstration only. "
    "Not intended for real financial decisions."
)
