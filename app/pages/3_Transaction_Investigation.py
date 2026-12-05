from pathlib import Path
import sys

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

from sklearn.model_selection import train_test_split



# --------------------------------------------------
# PROJECT PATH CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

# Add project root to Python's module search path
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.decision_engine.rules import evaluate_transaction
# --------------------------------------------------
# DATABASE IMPORTS
# --------------------------------------------------

from src.decision_engine.review_store import (
    initialize_review_table,
    save_review,
    get_review,
    get_all_reviews
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_PATH = ROOT / "data" / "processed" / "creditcard_cleaned.csv"
MODEL_PATH = ROOT / "models" / "fraud_xgboost.joblib"

THRESHOLD = 0.55003821849823


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Transaction Investigation | FinRisk AI",
    page_icon="🔍",
    layout="wide"
)
initialize_review_table()

st.title("🔍 Transaction Investigation")
st.caption(
    "Investigate model-scored transactions and understand "
    "the factors influencing each fraud-risk score."
)


# --------------------------------------------------
# LOAD MODEL AND DATA
# --------------------------------------------------

@st.cache_resource
def load_fraud_model(model_path):
    return joblib.load(model_path)


@st.cache_resource
def load_explainer():
    model = load_fraud_model(str(MODEL_PATH))
    return shap.TreeExplainer(model)


@st.cache_data
def load_test_transactions():

    df = pd.read_csv(DATA_PATH)

    X = df.drop(columns=["Class"])
    y = df["Class"]

    # Reproduce the original 70/15/15 stratified split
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


@st.cache_data
def score_test_transactions():

    model = load_fraud_model(str(MODEL_PATH))
    X_test, y_test = load_test_transactions()

    scores = model.predict_proba(X_test)[:, 1]

    results = pd.DataFrame({
        "transaction_id": X_test.index,
        "model_score": scores,
        "actual_label": y_test.values
    })

    results["review_status"] = results["model_score"].apply(
        lambda score: (
            "Flagged for review"
            if score >= THRESHOLD
            else "Not flagged"
        )
    )

    return results.sort_values(
        "model_score",
        ascending=False
    ).reset_index(drop=True)


# --------------------------------------------------
# LOAD APPLICATION DATA
# --------------------------------------------------

try:
    model = model = load_fraud_model(str(MODEL_PATH))
    X_test, y_test = load_test_transactions()
    results = score_test_transactions()

except Exception as error:
    st.error(f"Unable to load model or dataset: {error}")
    st.stop()


# --------------------------------------------------
# KPI SECTION
# --------------------------------------------------

total_transactions = len(results)

flagged_transactions = (
    results["model_score"] >= THRESHOLD
).sum()

fraud_detected = (
    (results["model_score"] >= THRESHOLD)
    & (results["actual_label"] == 1)
).sum()

false_positives = (
    (results["model_score"] >= THRESHOLD)
    & (results["actual_label"] == 0)
).sum()

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Test Transactions",
    f"{total_transactions:,}"
)

col2.metric(
    "Flagged for Review",
    f"{flagged_transactions:,}"
)

col3.metric(
    "Correctly Flagged",
    f"{fraud_detected:,}"
)

col4.metric(
    "False Positives",
    f"{false_positives:,}"
)

st.divider()


# --------------------------------------------------
# TRANSACTION QUEUE
# --------------------------------------------------

st.subheader("Transaction Queue")

filter_col1, filter_col2 = st.columns(2)

with filter_col1:
    status_filter = st.selectbox(
        "Filter by review status",
        [
            "All Transactions",
            "Flagged for review",
            "Not flagged"
        ]
    )

with filter_col2:
    sort_order = st.selectbox(
        "Sort transactions",
        [
            "Highest risk first",
            "Lowest risk first"
        ]
    )

filtered_results = results.copy()

if status_filter != "All Transactions":
    filtered_results = filtered_results[
        filtered_results["review_status"] == status_filter
    ]

if sort_order == "Lowest risk first":
    filtered_results = filtered_results.sort_values(
        "model_score",
        ascending=True
    )

st.dataframe(
    filtered_results.head(100),
    use_container_width=True,
    hide_index=True,
    column_config={
        "transaction_id": "Transaction ID",
        "model_score": st.column_config.NumberColumn(
            "Model Score",
            format="%.6f"
        ),
        "actual_label": st.column_config.NumberColumn(
            "Dataset Label",
            help="1 = fraud-labelled, 0 = genuine-labelled"
        ),
        "review_status": "Review Status"
    }
)

st.caption(
    "Showing up to 100 matching transactions. "
    "The dataset label is included for historical model evaluation."
)

st.divider()


# --------------------------------------------------
# SELECT TRANSACTION
# --------------------------------------------------

st.subheader("Investigate an Individual Transaction")

default_transaction_id = int(
    results.iloc[0]["transaction_id"]
)

transaction_id = st.number_input(
    "Enter Transaction ID",
    min_value=int(results["transaction_id"].min()),
    max_value=int(results["transaction_id"].max()),
    value=default_transaction_id,
    step=1
)

transaction_id = int(transaction_id)

if transaction_id not in X_test.index:
    st.error("Transaction ID is not part of the test dataset.")
    st.stop()

transaction = X_test.loc[[transaction_id]]

transaction_score = float(
    model.predict_proba(transaction)[0, 1]
)

actual_label = int(
    y_test.loc[transaction_id]
)

is_flagged = transaction_score >= THRESHOLD

# --------------------------------------------------
# DECISION ENGINE
# --------------------------------------------------

decision_result = evaluate_transaction(
    model_score=transaction_score
)

risk_tier = decision_result["risk_tier"]
recommended_action = decision_result["action"]
decision_reason = decision_result["reason"]


# --------------------------------------------------
# MODEL AND DECISION ENGINE ASSESSMENT
# --------------------------------------------------

st.subheader("Transaction Risk Assessment")

risk_col1, risk_col2, risk_col3 = st.columns(3)

risk_col1.metric(
    "XGBoost Model Score",
    f"{transaction_score:.6f}"
)

risk_col2.metric(
    "Review Threshold",
    f"{THRESHOLD:.6f}"
)

risk_col3.metric(
    "Historical Dataset Label",
    "Fraud-labelled" if actual_label == 1 else "Genuine-labelled"
)

st.divider()

st.markdown("### Decision Engine Recommendation")

decision_col1, decision_col2 = st.columns(2)

decision_col1.metric(
    "Risk Classification",
    risk_tier
)

decision_col2.metric(
    "Recommended Action",
    recommended_action
)

if risk_tier == "High":
    st.error(f"🚨 High Risk: {recommended_action}")

elif risk_tier == "Medium":
    st.warning(f"⚠️ Medium Risk: {recommended_action}")

else:
    st.success(f"✅ Low Risk: {recommended_action}")

st.markdown("**Decision Reason**")
st.write(decision_reason)

st.caption(
    "The XGBoost score is not a calibrated probability. "
    "The Decision Engine applies configurable demonstration thresholds. "
    "A high-risk result is a recommendation for human review, "
    "not confirmation of fraud."
)


# --------------------------------------------------
# SHAP EXPLANATION
# --------------------------------------------------

st.divider()
st.subheader("Why Did the Model Make This Prediction?")

try:

    explainer = load_explainer()

    explanation = explainer(transaction)

    shap_values = explanation.values

    if len(shap_values.shape) == 3:
        shap_values = shap_values[:, :, -1]

    single_explanation = shap.Explanation(
        values=shap_values[0],
        base_values=explanation.base_values[0],
        data=transaction.iloc[0].values,
        feature_names=transaction.columns.tolist()
    )

    # Waterfall chart
    fig = plt.figure(figsize=(10, 7))

    shap.plots.waterfall(
        single_explanation,
        max_display=15,
        show=False
    )

    st.pyplot(fig, use_container_width=True)
    plt.close("all")

    # Contribution table
    contributions = pd.DataFrame({
        "Feature": transaction.columns,
        "Feature Value": transaction.iloc[0].values,
        "SHAP Contribution": shap_values[0]
    })

    contributions["Absolute Contribution"] = (
        contributions["SHAP Contribution"].abs()
    )

    contributions = contributions.sort_values(
        "Absolute Contribution",
        ascending=False
    )

    st.subheader("Top Contributing Features")

    st.dataframe(
        contributions.head(15),
        use_container_width=True,
        hide_index=True
    )

except Exception as error:
    st.warning(f"Unable to generate SHAP explanation: {error}")


# --------------------------------------------------
# ANALYST CASE REVIEW
# --------------------------------------------------

st.divider()
st.subheader("Analyst Case Review")

st.caption(
    "Record an investigation outcome and supporting notes. "
    "This is a portfolio workflow, not a real-world fraud determination."
)

existing_review = get_review(transaction_id)

review_options = [
    "Pending review",
    "Confirmed fraud",
    "False positive",
    "Escalated",
    "Needs more information"
]

default_decision = "Pending review"

if existing_review:
    if existing_review["decision"] in review_options:
        default_decision = existing_review["decision"]

if existing_review:
    st.info(
        f"Previous review updated: {existing_review['updated_at']}"
    )

with st.form(key=f"review_form_{transaction_id}"):

    decision = st.selectbox(
        "Investigation decision",
        review_options,
        index=review_options.index(default_decision)
    )

    analyst_notes = st.text_area(
        "Investigation notes",
        value=(
            existing_review["analyst_notes"]
            if existing_review else ""
        ),
        placeholder=(
            "Describe the evidence reviewed, "
            "reason for the decision and next action..."
        ),
        height=120
    )

    submitted = st.form_submit_button(
        "Save Investigation Review",
        type="primary"
    )

    if submitted:

        if decision != "Pending review" and not analyst_notes.strip():
            st.warning(
                "Please enter investigation notes before recording "
                "a final decision or escalation."
            )

        else:
            save_review(
                transaction_id,
                decision,
                analyst_notes.strip()
            )

            st.success("Investigation review saved successfully.")
            st.rerun()


# --------------------------------------------------
# CASE REVIEW HISTORY
# --------------------------------------------------

st.subheader("Recent Investigation Reviews")

reviews = get_all_reviews()

if reviews:

    review_df = pd.DataFrame(reviews)

    review_df.columns = [
        "Transaction ID",
        "Decision",
        "Analyst Notes",
        "Last Updated"
    ]

    st.dataframe(
        review_df.head(20),
        use_container_width=True,
        hide_index=True
    )

else:
    st.info(
        "No analyst reviews have been recorded yet. "
        "Submit a review above to create the first case record."
    )


# --------------------------------------------------
# TRANSACTION DETAILS
# --------------------------------------------------

with st.expander("View all transaction features"):

    st.dataframe(
        transaction.T.rename(
            columns={transaction_id: "Feature Value"}
        ),
        use_container_width=True
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "FinRisk AI | Educational financial-risk analytics project | "
    "Historical test dataset | Human review required"
)


