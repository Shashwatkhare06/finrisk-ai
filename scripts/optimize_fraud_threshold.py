
from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score
)


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data/processed/creditcard_cleaned.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports/fraud_model"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# 1. Load data
print("Loading dataset...")
df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["Class"])
y = df["Class"]


# 2. Create training and temporary datasets
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    stratify=y,
    random_state=42
)


# 3. Divide temporary data into validation and test
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    stratify=y_temp,
    random_state=42
)


print("\nDataset split:")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))


# 4. Build model
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        solver="liblinear",
        random_state=42
    ))
])


# 5. Train only on training data
print("\nTraining Logistic Regression...")
model.fit(X_train, y_train)


# 6. Generate validation probabilities
val_probabilities = model.predict_proba(X_val)[:, 1]


# 7. Evaluate different thresholds
thresholds = [
    0.10, 0.20, 0.30, 0.40, 0.50,
    0.60, 0.70, 0.80, 0.90, 0.95
]

results = []

print("\nTHRESHOLD PERFORMANCE ON VALIDATION DATA")
print("-" * 75)

for threshold in thresholds:

    predictions = (
        val_probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_val,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        predictions,
        zero_division=0
    )

    flagged = int(predictions.sum())

    results.append({
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "flagged_transactions": flagged
    })

    print(
        f"Threshold: {threshold:.2f} | "
        f"Precision: {precision:.4f} | "
        f"Recall: {recall:.4f} | "
        f"F1: {f1:.4f} | "
        f"Flagged: {flagged}"
    )


# 8. Save validation results
results_df = pd.DataFrame(results)

results_df.to_csv(
    REPORT_DIR / "threshold_comparison.csv",
    index=False
)


# 9. Save model
joblib.dump(
    model,
    MODEL_DIR / "fraud_logistic_baseline.joblib"
)


# 10. Save split and validation metadata
metadata = {
    "training_rows": len(X_train),
    "validation_rows": len(X_val),
    "testing_rows": len(X_test),
    "validation_pr_auc": float(
        average_precision_score(y_val, val_probabilities)
    ),
    "validation_roc_auc": float(
        roc_auc_score(y_val, val_probabilities)
    ),
    "thresholds_evaluated": thresholds,
    "note": "Threshold selection uses validation data only. "
            "Test data is reserved for final evaluation."
}

with open(
    REPORT_DIR / "threshold_experiment_metadata.json",
    "w"
) as file:
    json.dump(metadata, file, indent=4)


print("\nValidation PR-AUC:", round(
    metadata["validation_pr_auc"], 4
))

print("Validation ROC-AUC:", round(
    metadata["validation_roc_auc"], 4
))

print("\nResults saved in:", REPORT_DIR)
print("Threshold experiment completed!")
print("Test data has NOT been used for threshold selection.")
