
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from sklearn.model_selection import train_test_split


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Fraud Operations | FinRisk AI",
    page_icon="📊",
    layout="wide"
)


# --------------------------------------------------
# PROJECT PATH CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.decision_engine.review_store import (
    initialize_review_table,
    get_all_reviews
)

DATA_PATH = ROOT / "data" / "processed" / "creditcard_cleaned.csv"
MODEL_PATH = ROOT / "models" / "fraud_xgboost.joblib"
THRESHOLD = 0.55003821849823

initialize_review_table()


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


# --------------------------------------------------
# LOAD TEST DATA
# --------------------------------------------------

@st.cache_data
def load_test_transactions():

    df = pd.read_csv(DATA_PATH)

    X = df.drop(columns=["Class"])
    y = df["Class"]

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.15,
        stratify=y,
        random_state=42
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.1764705882,
        stratify=y_train_val,
        random_state=42
    )

    return X_test, y_test


# --------------------------------------------------
# GENERATE MODEL PREDICTIONS
# --------------------------------------------------

@st.cache_data
def generate_predictions():

    model = load_model()
    X_test, y_test = load_test_transactions()

    scores = model.predict_proba(X_test)[:, 1]

    results = pd.DataFrame({
        "transaction_id": X_test.index,
        "model_score": scores,
        "actual_label": y_test.values,
        "amount": X_test["Amount"].values,
        "elapsed_time": X_test["Time"].values
    })

    results["flagged"] = (
        results["model_score"] >= THRESHOLD
    )

    results["elapsed_hour"] = (
        results["elapsed_time"] // 3600
    ).astype(int)

    return results


# --------------------------------------------------
# LOAD ANALYST REVIEWS
# --------------------------------------------------

def load_analyst_reviews():

    reviews = get_all_reviews()

    columns = [
        "transaction_id",
        "decision",
        "analyst_notes",
        "updated_at"
    ]

    if not reviews:
        return pd.DataFrame(columns=columns)

    return pd.DataFrame(reviews, columns=columns)


# --------------------------------------------------
# PREPARE DASHBOARD DATA
# --------------------------------------------------

try:

    results = generate_predictions()
    reviews = load_analyst_reviews()

    dashboard_df = results.merge(
        reviews,
        on="transaction_id",
        how="left"
    )

except Exception as error:

    st.error(f"Unable to load dashboard data: {error}")
    st.stop()


flagged_df = dashboard_df[
    dashboard_df["flagged"]
].copy()

flagged_df["investigation_status"] = (
    flagged_df["decision"].fillna("Unreviewed")
)

flagged_df.loc[
    flagged_df["investigation_status"] == "Pending review",
    "investigation_status"
] = "Unreviewed"


# --------------------------------------------------
# CALCULATE PERFORMANCE METRICS
# --------------------------------------------------

total_transactions = len(dashboard_df)

total_flagged = len(flagged_df)

true_positives = (
    flagged_df["actual_label"] == 1
).sum()

false_positives = (
    flagged_df["actual_label"] == 0
).sum()

actual_frauds = (
    dashboard_df["actual_label"] == 1
).sum()

false_negatives = (
    (~dashboard_df["flagged"])
    & (dashboard_df["actual_label"] == 1)
).sum()

precision = (
    true_positives / total_flagged
    if total_flagged else 0
)

recall = (
    true_positives / actual_frauds
    if actual_frauds else 0
)

reviewed_cases = (
    flagged_df["decision"].notna()
    & (flagged_df["decision"] != "Pending review")
).sum()

unreviewed_cases = (
    flagged_df["investigation_status"] == "Unreviewed"
).sum()

confirmed_fraud = (
    flagged_df["decision"] == "Confirmed fraud"
).sum()

false_positive_reviews = (
    flagged_df["decision"] == "False positive"
).sum()

escalated_cases = (
    flagged_df["decision"] == "Escalated"
).sum()

needs_information = (
    flagged_df["decision"] == "Needs more information"
).sum()


# --------------------------------------------------
# DASHBOARD HEADER
# --------------------------------------------------

st.title("📊 Fraud Operations Dashboard")

st.caption(
    "Centralized monitoring of fraud alerts, model performance "
    "and analyst investigation activity."
)

st.info(
    "Educational portfolio dashboard using a historical test dataset. "
    "Model flags are investigation signals, not confirmed fraud."
)


# --------------------------------------------------
# KPI SECTION
# --------------------------------------------------

st.subheader("Fraud Detection Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Transactions Evaluated",
    f"{total_transactions:,}"
)

col2.metric(
    "Flagged for Review",
    f"{total_flagged:,}"
)

col3.metric(
    "Historical Precision",
    f"{precision:.2%}"
)

col4.metric(
    "Historical Recall",
    f"{recall:.2%}"
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Correctly Flagged",
    f"{true_positives:,}"
)

col2.metric(
    "False Positives",
    f"{false_positives:,}"
)

col3.metric(
    "Missed Fraud-labelled",
    f"{false_negatives:,}"
)

col4.metric(
    "Decision Threshold",
    f"{THRESHOLD:.4f}"
)

st.divider()


# --------------------------------------------------
# INVESTIGATION WORKLOAD
# --------------------------------------------------

st.subheader("Investigation Workload")

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Unreviewed", f"{unreviewed_cases:,}")
col2.metric("Confirmed Fraud", f"{confirmed_fraud:,}")
col3.metric("False Positive Reviews", f"{false_positive_reviews:,}")
col4.metric("Escalated", f"{escalated_cases:,}")
col5.metric("Needs More Information", f"{needs_information:,}")

st.caption(
    "These figures represent analyst decisions stored in SQLite. "
    "Unreviewed includes alerts without a saved decision."
)

st.divider()


# --------------------------------------------------
# INVESTIGATION CHARTS
# --------------------------------------------------

st.subheader("Investigation Analytics")

chart_col1, chart_col2 = st.columns(2)

with chart_col1:

    decision_counts = (
        flagged_df["investigation_status"]
        .value_counts()
        .reset_index()
    )

    decision_counts.columns = [
        "Investigation Status",
        "Cases"
    ]

    fig_decisions = px.pie(
        decision_counts,
        names="Investigation Status",
        values="Cases",
        title="Flagged Transactions by Investigation Status",
        hole=0.45
    )

    st.plotly_chart(
        fig_decisions,
        use_container_width=True
    )


with chart_col2:

    hourly_data = (
        flagged_df.groupby("elapsed_hour")
        .size()
        .reset_index(name="Flagged Transactions")
    )

    fig_hourly = px.bar(
        hourly_data,
        x="elapsed_hour",
        y="Flagged Transactions",
        title="Flagged Transactions by Elapsed Hour",
        labels={
            "elapsed_hour": "Elapsed Hour in Dataset",
            "Flagged Transactions": "Flagged Transactions"
        }
    )

    st.plotly_chart(
        fig_hourly,
        use_container_width=True
    )

st.divider()


# --------------------------------------------------
# MODEL SCORE DISTRIBUTION
# --------------------------------------------------

st.subheader("Fraud Risk Score Distribution")

fig_scores = px.histogram(
    dashboard_df,
    x="model_score",
    nbins=50,
    title="Distribution of XGBoost Model Scores",
    labels={
        "model_score": "Model Score",
        "count": "Number of Transactions"
    }
)

fig_scores.add_vline(
    x=THRESHOLD,
    line_dash="dash",
    annotation_text="Decision Threshold"
)

st.plotly_chart(
    fig_scores,
    use_container_width=True
)

st.caption(
    "Model scores are not calibrated probabilities. "
    "The threshold separates transactions flagged for investigation "
    "from those not flagged."
)

st.divider()


# --------------------------------------------------
# HIGH-RISK TRANSACTION QUEUE
# --------------------------------------------------

st.subheader("High-Risk Transaction Queue")

queue_filter = st.selectbox(
    "Filter investigation queue",
    [
        "All Flagged Transactions",
        "Unreviewed",
        "Confirmed fraud",
        "False positive",
        "Escalated",
        "Needs more information"
    ]
)

queue_df = flagged_df.copy()

if queue_filter != "All Flagged Transactions":

    queue_df = queue_df[
        queue_df["investigation_status"] == queue_filter
    ]

queue_df = queue_df.sort_values(
    "model_score",
    ascending=False
)

display_columns = [
    "transaction_id",
    "model_score",
    "amount",
    "investigation_status",
    "updated_at"
]

st.dataframe(
    queue_df[display_columns].head(100),
    use_container_width=True,
    hide_index=True,
    column_config={
        "transaction_id": "Transaction ID",
        "model_score": st.column_config.NumberColumn(
            "Model Score",
            format="%.6f"
        ),
        "amount": st.column_config.NumberColumn(
            "Transaction Amount",
            format="%.2f"
        ),
        "investigation_status": "Investigation Status",
        "updated_at": "Last Updated"
    }
)

st.caption(
    "Transaction amounts retain the dataset's original unit, "
    "which is not specified by the source dataset."
)

st.divider()


# --------------------------------------------------
# RECENT ANALYST ACTIVITY
# --------------------------------------------------

st.subheader("Recent Analyst Activity")

if not reviews.empty:

    recent_reviews = reviews.sort_values(
        "updated_at",
        ascending=False
    )

    st.dataframe(
        recent_reviews.head(20),
        use_container_width=True,
        hide_index=True,
        column_config={
            "transaction_id": "Transaction ID",
            "decision": "Decision",
            "analyst_notes": "Investigation Notes",
            "updated_at": "Last Updated"
        }
    )

else:

    st.info(
        "No analyst investigation activity has been recorded yet."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "FinRisk AI | Fraud Operations Intelligence | "
    "Historical Test Dataset | Human Investigation Required"
)
