
from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


# --------------------------------------------------
# 1. Paths and experiment settings
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data/processed/creditcard_cleaned.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports/fraud_model"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MINIMUM_RECALL = 0.80


# --------------------------------------------------
# 2. Load data
# --------------------------------------------------

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["Class"])
y = df["Class"]


# --------------------------------------------------
# 3. Reproduce the same 70/15/15 split
# --------------------------------------------------

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    stratify=y,
    random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    stratify=y_temp,
    random_state=42
)

print("\nData split:")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))


# --------------------------------------------------
# 4. Train Logistic Regression
# --------------------------------------------------

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        solver="liblinear",
        random_state=42
    ))
])

print("\nTraining model...")
model.fit(X_train, y_train)


# --------------------------------------------------
# 5. Generate validation probabilities
# --------------------------------------------------

val_prob = model.predict_proba(X_val)[:, 1]

precision_values, recall_values, thresholds = (
    precision_recall_curve(y_val, val_prob)
)

# The final precision and recall values have no
# corresponding threshold, so exclude them.
curve = pd.DataFrame({
    "threshold": thresholds,
    "precision": precision_values[:-1],
    "recall": recall_values[:-1]
})

curve["f1_score"] = (
    2 * curve["precision"] * curve["recall"]
    / (curve["precision"] + curve["recall"]).replace(0, float("nan"))
)

curve["flagged_transactions"] = [
    int((val_prob >= threshold).sum())
    for threshold in thresholds
]


# --------------------------------------------------
# 6. Select threshold using validation data only
# --------------------------------------------------

eligible = curve[
    curve["recall"] >= MINIMUM_RECALL
].copy()

if eligible.empty:
    raise RuntimeError(
        "No threshold satisfies the minimum recall requirement."
    )

# Highest precision, then highest recall as tie-breaker
best_row = eligible.sort_values(
    ["precision", "recall"],
    ascending=[False, False]
).iloc[0]

best_threshold = float(best_row["threshold"])

print("\nSELECTED VALIDATION THRESHOLD")
print("-" * 45)
print("Threshold:", round(best_threshold, 6))
print("Precision:", round(float(best_row["precision"]), 4))
print("Recall:", round(float(best_row["recall"]), 4))
print("F1-score:", round(float(best_row["f1_score"]), 4))
print("Flagged transactions:", int(best_row["flagged_transactions"]))


# Save the complete threshold curve
curve.to_csv(
    REPORT_DIR / "full_threshold_curve.csv",
    index=False
)


# --------------------------------------------------
# 7. Final evaluation on untouched test data
# --------------------------------------------------

print("\nEvaluating selected threshold on test data...")

test_prob = model.predict_proba(X_test)[:, 1]

test_pred = (
    test_prob >= best_threshold
).astype(int)

test_metrics = {
    "selected_threshold": best_threshold,
    "minimum_validation_recall": MINIMUM_RECALL,
    "test_precision": float(
        precision_score(y_test, test_pred, zero_division=0)
    ),
    "test_recall": float(
        recall_score(y_test, test_pred, zero_division=0)
    ),
    "test_f1_score": float(
        f1_score(y_test, test_pred, zero_division=0)
    ),
    "test_roc_auc": float(
        roc_auc_score(y_test, test_prob)
    ),
    "test_pr_auc": float(
        average_precision_score(y_test, test_prob)
    ),
    "test_transactions": int(len(y_test)),
    "test_flagged_transactions": int(test_pred.sum()),
    "confusion_matrix": confusion_matrix(
        y_test, test_pred
    ).tolist()
}

print("\nFINAL TEST RESULTS")
print("=" * 50)

for key, value in test_metrics.items():
    print(f"{key}: {value}")


# --------------------------------------------------
# 8. Save model and experiment results
# --------------------------------------------------

joblib.dump(
    model,
    MODEL_DIR / "fraud_logistic_baseline.joblib"
)

with open(
    REPORT_DIR / "selected_threshold.json",
    "w"
) as file:
    json.dump({
        "selection_method": (
            "Maximize validation precision subject to "
            "validation recall >= 0.80"
        ),
        "validation_precision": float(best_row["precision"]),
        "validation_recall": float(best_row["recall"]),
        "validation_f1": float(best_row["f1_score"]),
        "validation_flagged": int(best_row["flagged_transactions"]),
        "test_results": test_metrics
    }, file, indent=4)


print("\nSaved:")
print("- full_threshold_curve.csv")
print("- selected_threshold.json")
print("- fraud_logistic_baseline.joblib")

print("\nThreshold evaluation completed!")
