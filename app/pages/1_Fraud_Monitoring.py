
from pathlib import Path
import sqlite3

import pandas as pd
import plotly.express as px
import streamlit as st


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data" / "finrisk.db"

st.set_page_config(
    page_title="Fraud Monitoring | FinRisk AI",
    page_icon="🛡️",
    layout="wide"
)


# --------------------------------------------------
# DATABASE CONNECTION
# --------------------------------------------------

@st.cache_data
def load_data():

    if not DB_PATH.exists():
        raise FileNotFoundError("FinRisk database not found.")

    connection = sqlite3.connect(DB_PATH)

    try:
        transactions = pd.read_sql_query(
            "SELECT * FROM fraud_transactions",
            connection
        )

        hourly = pd.read_sql_query(
            """
            SELECT
                CAST(Time / 3600 AS INTEGER) AS elapsed_hour,
                COUNT(*) AS fraud_count,
                ROUND(SUM(Amount), 2) AS fraud_amount
            FROM fraud_transactions
            WHERE Class = 1
            GROUP BY elapsed_hour
            ORDER BY elapsed_hour
            """,
            connection
        )

        distribution = pd.read_sql_query(
            """
            SELECT
                Class,
                COUNT(*) AS transaction_count
            FROM fraud_transactions
            GROUP BY Class
            ORDER BY Class
            """,
            connection
        )

        return transactions, hourly, distribution

    finally:
        connection.close()


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

try:
    df, hourly_df, distribution_df = load_data()

except Exception as error:
    st.error(f"Unable to load dashboard data: {error}")
    st.stop()


# --------------------------------------------------
# CALCULATE KPIs
# --------------------------------------------------

total_transactions = len(df)

fraud_df = df[df["Class"] == 1]
legitimate_df = df[df["Class"] == 0]

fraud_count = len(fraud_df)
legitimate_count = len(legitimate_df)

fraud_rate = (
    fraud_count / total_transactions * 100
    if total_transactions else 0
)

fraud_amount = fraud_df["Amount"].sum()

avg_fraud_amount = (
    fraud_df["Amount"].mean() if fraud_count else 0
)

avg_legitimate_amount = (
    legitimate_df["Amount"].mean()
    if len(legitimate_df) else 0
)


# --------------------------------------------------
# DASHBOARD HEADER
# --------------------------------------------------

st.title("🛡️ Fraud Monitoring Dashboard")

st.caption(
    "Transaction-level fraud analytics using the "
    "public Credit Card Fraud Detection dataset."
)

st.info(
    "Historical labelled dataset. These are descriptive "
    "analytics, not live fraud alerts."
)


# --------------------------------------------------
# KPI CARDS
# --------------------------------------------------

st.subheader("Business Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Transactions",
    f"{total_transactions:,}"
)

col2.metric(
    "Fraud Transactions",
    f"{fraud_count:,}"
)

col3.metric(
    "Fraud Prevalence",
    f"{fraud_rate:.4f}%"
)

col4.metric(
    "Fraud-labelled Amount",
    f"{fraud_amount:,.2f}"
)


# --------------------------------------------------
# TRANSACTION DISTRIBUTION
# --------------------------------------------------

st.divider()

st.subheader("Transaction Distribution")

distribution_chart = px.pie(
    distribution_df,
    names="Class",
    values="transaction_count",
    title="Fraud vs Legitimate Transactions",
    hole=0.55
)

distribution_chart.update_layout(
    legend_title="Transaction Class"
)

st.plotly_chart(
    distribution_chart,
    use_container_width=True
)


# --------------------------------------------------
# AMOUNT COMPARISON
# --------------------------------------------------

st.subheader("Average Transaction Amount")

amount_df = pd.DataFrame({
    "Transaction Type": [
        "Legitimate",
        "Fraud"
    ],
    "Average Amount": [
        avg_legitimate_amount,
        avg_fraud_amount
    ]
})

amount_chart = px.bar(
    amount_df,
    x="Transaction Type",
    y="Average Amount",
    title="Average Transaction Amount by Class",
    text_auto=".2f"
)

st.plotly_chart(
    amount_chart,
    use_container_width=True
)


# --------------------------------------------------
# FRAUD TREND
# --------------------------------------------------

st.subheader("Fraud Activity Over Elapsed Time")

st.caption(
    "Each bucket represents one hour elapsed since the "
    "dataset's first recorded transaction. It is not "
    "a real-world clock hour."
)

hourly_chart = px.line(
    hourly_df,
    x="elapsed_hour",
    y="fraud_count",
    markers=True,
    title="Fraud Transactions by Elapsed Hour"
)

hourly_chart.update_layout(
    xaxis_title="Elapsed Hour",
    yaxis_title="Fraud Transaction Count"
)

st.plotly_chart(
    hourly_chart,
    use_container_width=True
)


# --------------------------------------------------
# TOP FRAUD TRANSACTIONS
# --------------------------------------------------

st.divider()

st.subheader("Highest-Value Fraud-labelled Transactions")

top_fraud = fraud_df.nlargest(10, "Amount")[
    ["Time", "Amount", "Class"]
]

st.dataframe(
    top_fraud,
    use_container_width=True,
    hide_index=True
)


# --------------------------------------------------
# AMOUNT FILTER
# --------------------------------------------------

st.subheader("Transaction Explorer")

minimum_amount = float(df["Amount"].min())
maximum_amount = float(df["Amount"].max())

selected_range = st.slider(
    "Select transaction amount range",
    min_value=minimum_amount,
    max_value=maximum_amount,
    value=(minimum_amount, maximum_amount)
)

filtered_df = df[
    df["Amount"].between(
        selected_range[0],
        selected_range[1]
    )
]

st.write(
    f"Transactions matching filter: {len(filtered_df):,}"
)

st.dataframe(
    filtered_df.head(100),
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Data source: processed public dataset stored in SQLite. "
    "All monetary values retain the dataset's original unit."
)
