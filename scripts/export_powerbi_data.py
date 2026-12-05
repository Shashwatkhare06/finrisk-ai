
from pathlib import Path
import sqlite3
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "reports" / "powerbi"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = ROOT / "data" / "finrisk.db"

# 1. Fraud transaction summary
with sqlite3.connect(DB_PATH) as conn:
    fraud_summary = pd.read_sql_query("""
        SELECT
            Class,
            COUNT(*) AS transaction_count,
            ROUND(AVG(Amount), 2) AS average_amount,
            ROUND(SUM(Amount), 2) AS total_amount
        FROM fraud_transactions
        GROUP BY Class
    """, conn)

fraud_summary.to_csv(
    OUTPUT_DIR / "fraud_summary.csv",
    index=False
)

# 2. Fraud model metrics
with open(ROOT / "reports" / "fraud_model" / "xgboost_metrics.json") as f:
    fraud_metrics = json.load(f)

pd.DataFrame([
    {"metric": key, "value": value}
    for key, value in fraud_metrics.items()
    if isinstance(value, (int, float))
]).to_csv(OUTPUT_DIR / "fraud_model_metrics.csv", index=False)

# 3. Credit model metrics
with open(ROOT / "reports" / "credit_model" / "model_metrics.json") as f:
    credit_metrics = json.load(f)

credit_rows = []

for model_name, metrics in credit_metrics.items():
    for metric, value in metrics.items():
        if isinstance(value, (int, float)):
            credit_rows.append({
                "model": model_name,
                "metric": metric,
                "value": value
            })

pd.DataFrame(credit_rows).to_csv(
    OUTPUT_DIR / "credit_model_metrics.csv",
    index=False
)

print("Power BI exports created successfully:")
for file in OUTPUT_DIR.glob("*.csv"):
    print(file.name)
