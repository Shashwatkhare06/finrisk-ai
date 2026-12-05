
from pathlib import Path

import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "creditcard_cleaned.csv"
MODEL_PATH = ROOT / "models" / "fraud_xgboost.joblib"
OUTPUT_DIR = ROOT / "reports" / "fraud_model"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLD = 0.55003821849823

# Load data
df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["Class"])
y = df["Class"]

# Reproduce the original 70/15/15 split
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

# Load model
model = joblib.load(MODEL_PATH)

# Get model scores for test transactions
scores = model.predict_proba(X_test)[:, 1]

# Select the highest-scoring test transaction
selected_position = scores.argmax()

transaction = X_test.iloc[[selected_position]]
score = scores[selected_position]
actual_label = y_test.iloc[selected_position]

prediction = int(score >= THRESHOLD)

print("\nTRANSACTION INVESTIGATION")
print("-------------------------")
print(f"Model score: {score:.6f}")
print(f"Decision threshold: {THRESHOLD:.6f}")
print(f"Model classification: {'FLAGGED FOR REVIEW' if prediction else 'NOT FLAGGED'}")
print(f"Actual dataset label: {actual_label}")

# Calculate SHAP explanation
explainer = shap.TreeExplainer(model)
explanation = explainer(transaction)

# Save waterfall chart
plt.figure()
shap.plots.waterfall(
    explanation[0],
    max_display=15,
    show=False
)

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "single_transaction_waterfall.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# Save individual feature contributions
contributions = pd.DataFrame({
    "feature": transaction.columns,
    "feature_value": transaction.iloc[0].values,
    "shap_value": explanation.values[0]
})

contributions["absolute_shap"] = contributions["shap_value"].abs()

contributions = contributions.sort_values(
    "absolute_shap",
    ascending=False
)

contributions.to_csv(
    OUTPUT_DIR / "single_transaction_shap.csv",
    index=False
)

print("\nTop contributing features:")
print(contributions.head(15).to_string(index=False))

print("\nIndividual transaction explanation completed!")
print(f"Saved in: {OUTPUT_DIR}")
