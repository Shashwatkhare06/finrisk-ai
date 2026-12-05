
from pathlib import Path

import pandas as pd
import plotly.express as px

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "creditcard_cleaned.csv"
OUTPUT_DIR = ROOT / "reports" / "fraud_eda"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. Load data
# --------------------------------------------------

print("Loading cleaned fraud dataset...")

df = pd.read_csv(DATA_PATH)

print(f"Dataset shape: {df.shape}")

# --------------------------------------------------
# 3. Basic analysis
# --------------------------------------------------

total_transactions = len(df)
fraud_transactions = int(df["Class"].sum())
genuine_transactions = total_transactions - fraud_transactions

fraud_percentage = (
    fraud_transactions / total_transactions
) * 100

summary = f"""
FINRISK AI - FRAUD DETECTION EDA REPORT
=======================================

Total transactions: {total_transactions:,}
Genuine transactions: {genuine_transactions:,}
Fraudulent transactions: {fraud_transactions:,}

Fraud percentage: {fraud_percentage:.4f}%

Missing values: {df.isna().sum().sum():,}
Duplicate rows: {df.duplicated().sum():,}

Average transaction amount: {df['Amount'].mean():.2f}
Median transaction amount: {df['Amount'].median():.2f}

Average fraud transaction amount:
{df.loc[df['Class'] == 1, 'Amount'].mean():.2f}

Average genuine transaction amount:
{df.loc[df['Class'] == 0, 'Amount'].mean():.2f}

IMPORTANT:
Time represents elapsed seconds from the beginning
of the dataset, not actual clock time.

V1-V28 are anonymized PCA-derived features.
"""

summary_path = OUTPUT_DIR / "eda_summary.txt"
summary_path.write_text(summary)

print(summary)

# --------------------------------------------------
# 4. Visualization 1: Class distribution
# --------------------------------------------------

class_data = (
    df["Class"]
    .value_counts()
    .rename(index={0: "Genuine", 1: "Fraud"})
    .reset_index()
)

class_data.columns = ["Transaction Type", "Count"]

fig1 = px.bar(
    class_data,
    x="Transaction Type",
    y="Count",
    color="Transaction Type",
    title="Genuine vs Fraudulent Transactions",
    text="Count",
)

fig1.update_layout(
    yaxis_title="Number of Transactions",
    xaxis_title="Transaction Category",
)

fig1.write_html(
    OUTPUT_DIR / "01_class_distribution.html"
)

# --------------------------------------------------
# 5. Visualization 2: Transaction amount distribution
# --------------------------------------------------

amount_data = df.copy()

amount_data["Transaction Type"] = amount_data["Class"].map(
    {0: "Genuine", 1: "Fraud"}
)

# Log transformation makes the long-tailed
# transaction amount distribution easier to inspect.
amount_data["Log Amount"] = (
    amount_data["Amount"].apply(lambda x: __import__("math").log1p(x))
)

fig2 = px.box(
    amount_data,
    x="Transaction Type",
    y="Log Amount",
    color="Transaction Type",
    title="Transaction Amount Distribution (Log1p Scale)",
    points=False,
)

fig2.update_layout(
    xaxis_title="Transaction Category",
    yaxis_title="Log(1 + Transaction Amount)",
)

fig2.write_html(
    OUTPUT_DIR / "02_amount_distribution.html"
)

# --------------------------------------------------
# 6. Visualization 3: Fraud activity by elapsed hour
# --------------------------------------------------

df["Elapsed Hour"] = (
    df["Time"] // 3600
).astype(int)

hourly_data = (
    df.groupby("Elapsed Hour")
    .agg(
        Total_Transactions=("Class", "count"),
        Fraud_Transactions=("Class", "sum"),
    )
    .reset_index()
)

fig3 = px.line(
    hourly_data,
    x="Elapsed Hour",
    y="Fraud_Transactions",
    markers=True,
    title="Fraud Activity Across Elapsed Hours",
)

fig3.update_layout(
    xaxis_title="Elapsed Hour Since Dataset Start",
    yaxis_title="Number of Fraud Transactions",
)

fig3.write_html(
    OUTPUT_DIR / "03_hourly_fraud_activity.html"
)

# --------------------------------------------------
# 7. Visualization 4: Feature correlation heatmap
# --------------------------------------------------

feature_columns = [
    column for column in df.columns
    if column.startswith("V")
]

correlation = df[feature_columns + ["Class"]].corr()

fig4 = px.imshow(
    correlation,
    text_auto=".2f",
    aspect="auto",
    color_continuous_scale="RdBu_r",
    zmin=-1,
    zmax=1,
    title="Correlation Heatmap: PCA Features and Fraud Label",
)

fig4.write_html(
    OUTPUT_DIR / "04_correlation_heatmap.html"
)

# --------------------------------------------------
# 8. Completion
# --------------------------------------------------

print("\nEDA completed successfully!")

print(f"Reports saved to: {OUTPUT_DIR}")

print("\nGenerated files:")
for file in OUTPUT_DIR.iterdir():
    print(f"- {file.name}")

