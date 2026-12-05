
from pathlib import Path
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

# Project paths
ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "creditcard_cleaned.csv"
MODEL_PATH = ROOT / "models" / "fraud_xgboost.joblib"
OUTPUT_DIR = ROOT / "reports" / "fraud_model"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading cleaned dataset...")
df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["Class"])
y = df["Class"]

# Reproduce the same stratified 70/15/15 split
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

print("Loading trained XGBoost model...")
model = joblib.load(MODEL_PATH)

# Explain a sample of held-out test transactions
sample_size = min(1000, len(X_test))
X_sample = X_test.sample(
    n=sample_size,
    random_state=42
)

print(f"Calculating SHAP values for {sample_size} transactions...")

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_sample)

# Handle binary classification output
if isinstance(shap_values, list):
    shap_values = shap_values[-1]

# Global feature importance
importance = pd.DataFrame({
    "feature": X_sample.columns,
    "mean_abs_shap_value": abs(shap_values).mean(axis=0)
})

importance = importance.sort_values(
    "mean_abs_shap_value",
    ascending=False
)

importance.to_csv(
    OUTPUT_DIR / "xgboost_shap_importance.csv",
    index=False
)

# Global SHAP bar chart
plt.figure()
shap.summary_plot(
    shap_values,
    X_sample,
    plot_type="bar",
    show=False
)
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "xgboost_shap_bar.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# SHAP beeswarm summary
plt.figure()
shap.summary_plot(
    shap_values,
    X_sample,
    show=False
)
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "xgboost_shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("\nTop 15 SHAP features:")
print(importance.head(15).to_string(index=False))

print("\nSHAP explainability completed!")
print(f"Reports saved in: {OUTPUT_DIR}")
