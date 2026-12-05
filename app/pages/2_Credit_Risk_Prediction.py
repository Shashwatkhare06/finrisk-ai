
from pathlib import Path
import sys

import joblib
import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split


# Project paths
ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODEL_PATH = ROOT / "models" / "credit_xgboost.joblib"
DATA_PATH = ROOT / "data" / "raw" / "application_train.csv"


st.set_page_config(
    page_title="Credit Risk Prediction",
    page_icon="🏦",
    layout="wide"
)


@st.cache_resource
def load_credit_model(model_path):
    return joblib.load(model_path)


@st.cache_data
def load_test_applicants():
    df = pd.read_csv(DATA_PATH)

    X = df.drop(columns=["TARGET", "SK_ID_CURR"])
    y = df["TARGET"]

    _, X_test, _, _ = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    applicant_ids = df.loc[X_test.index, "SK_ID_CURR"]

    return X_test.head(1000), applicant_ids.loc[X_test.index].head(1000)


st.title("Credit Risk Prediction")

st.write(
    "Evaluate sample loan applicants using the trained "
    "XGBoost credit default model."
)

if not MODEL_PATH.exists() or not DATA_PATH.exists():
    st.error("Credit model or dataset file not found.")
    st.stop()

try:
    model = load_credit_model(str(MODEL_PATH))
    applicants, applicant_ids = load_test_applicants()

    selected_id = st.selectbox(
        "Select Applicant ID",
        applicant_ids.tolist()
    )

    selected_index = applicant_ids[
        applicant_ids == selected_id
    ].index[0]

    applicant = applicants.loc[[selected_index]].copy()

    # Pass original applicant data through the complete preprocessing pipeline
    score = float(model.predict_proba(applicant)[0, 1])

    threshold = 0.50

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Applicant ID", str(selected_id))

    with col2:
        st.metric("Model Score", f"{score:.4f}")

    if score >= threshold:
        st.error("Model Classification: Higher default-risk score")
    else:
        st.success("Model Classification: Lower default-risk score")

    st.caption(
        "Classification uses an illustrative 0.50 threshold. "
        "The model score is not a calibrated probability or "
        "a final loan approval decision."
    )

    with st.expander("View applicant input data"):
        st.dataframe(applicant.T.rename(columns={selected_index: "Value"}))

except Exception as error:
    st.error(f"Unable to load credit risk prediction: {error}")
