
from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "creditcard_cleaned.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports" / "fraud_model"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load cleaned dataset
# --------------------------------------------------

print("Loading cleaned fraud dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)


# --------------------------------------------------
# 3. Separate features and target
# --------------------------------------------------

X = df.drop(columns=["Class"])
y = df["Class"]

print("\nTarget distribution:")
print(y.value_counts())


# --------------------------------------------------
# 4. Train-test split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())


# --------------------------------------------------
# 5. Build Logistic Regression pipeline
# --------------------------------------------------

model = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        (
            "classifier",
            LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                solver="liblinear",
                random_state=42
            )
        )
    ]
)


# --------------------------------------------------
# 6. Train model
# --------------------------------------------------

print("\nTraining Logistic Regression model...")

model.fit(X_train, y_train)

print("Training completed!")


# --------------------------------------------------
# 7. Generate predictions
# --------------------------------------------------

y_pred = model.predict(X_test)

y_prob = model.predict_proba(X_test)[:, 1]


# --------------------------------------------------
# 8. Evaluate model
# --------------------------------------------------

metrics = {
    "accuracy": float(accuracy_score(y_test, y_pred)),
    "precision": float(precision_score(y_test, y_pred, zero_division=0)),
    "recall": float(recall_score(y_test, y_pred, zero_division=0)),
    "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
    "roc_auc": float(roc_auc_score(y_test, y_prob)),
    "pr_auc": float(average_precision_score(y_test, y_prob))
}


print("\n" + "=" * 50)
print("FRAUD DETECTION - BASELINE MODEL RESULTS")
print("=" * 50)

for metric, value in metrics.items():
    print(f"{metric.upper():<15}: {value:.4f}")


# --------------------------------------------------
# 9. Confusion matrix
# --------------------------------------------------

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Genuine", "Fraud"],
        zero_division=0
    )
)


# --------------------------------------------------
# 10. Save model
# --------------------------------------------------

model_path = MODEL_DIR / "fraud_logistic_baseline.joblib"

joblib.dump(model, model_path)

print("\nModel saved:", model_path)


# --------------------------------------------------
# 11. Save evaluation report
# --------------------------------------------------

metrics["confusion_matrix"] = cm.tolist()

report_path = REPORT_DIR / "baseline_metrics.json"

with open(report_path, "w") as file:
    json.dump(metrics, file, indent=4)

print("Metrics saved:", report_path)

print("\nBASELINE MODEL TRAINING COMPLETED!")
