
from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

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
# 1. Project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data/processed/creditcard_cleaned.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports/fraud_model"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MINIMUM_RECALL = 0.80


# --------------------------------------------------
# 2. Load dataset
# --------------------------------------------------

print("Loading fraud dataset...")

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["Class"])
y = df["Class"]

print("Dataset shape:", df.shape)


# --------------------------------------------------
# 3. Reproduce the 70/15/15 split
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

print("\nDataset split:")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))


# --------------------------------------------------
# 4. Build Random Forest
# --------------------------------------------------

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)


# --------------------------------------------------
# 5. Train model
# --------------------------------------------------

print("\nTraining Random Forest...")
model.fit(X_train, y_train)

print("Training completed!")


# --------------------------------------------------
# 6. Validation predictions
# --------------------------------------------------

val_prob = model.predict_proba(X_val)[:, 1]

precision_values, recall_values, thresholds = (
    precision_recall_curve(y_val, val_prob)
)

curve = pd.DataFrame({
    "threshold": thresholds,
    "precision": precision_values[:-1],
    "recall": recall_values[:-1]
})

curve["f1_score"] = (
    2 * curve["precision"] * curve["recall"]
    / (
        curve["precision"] + curve["recall"]
    ).replace(0, float("nan"))
)

curve["flagged_transactions"] = [
    int((val_prob >= threshold).sum())
    for threshold in thresholds
]


# --------------------------------------------------
# 7. Select threshold using validation data
# --------------------------------------------------

eligible = curve[
    curve["recall"] >= MINIMUM_RECALL
].copy()

if eligible.empty:
    raise RuntimeError(
        "No threshold satisfies minimum validation recall."
    )

best_row = eligible.sort_values(
    ["precision", "recall"],
    ascending=[False, False]
).iloc[0]

best_threshold = float(best_row["threshold"])

print("\nSELECTED VALIDATION THRESHOLD")
print("-" * 45)
print("Threshold:", best_threshold)
print("Precision:", round(float(best_row["precision"]), 4))
print("Recall:", round(float(best_row["recall"]), 4))
print("F1-score:", round(float(best_row["f1_score"]), 4))
print("Flagged:", int(best_row["flagged_transactions"]))


# Save validation curve
curve.to_csv(
    REPORT_DIR / "random_forest_threshold_curve.csv",
    index=False
)


# --------------------------------------------------
# 8. Final test evaluation
# --------------------------------------------------

print("\nEvaluating Random Forest on test data...")

test_prob = model.predict_proba(X_test)[:, 1]

test_pred = (
    test_prob >= best_threshold
).astype(int)

cm = confusion_matrix(y_test, test_pred)

metrics = {
    "model": "Random Forest",
    "selected_threshold": best_threshold,
    "validation_precision": float(best_row["precision"]),
    "validation_recall": float(best_row["recall"]),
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
    "test_flagged_transactions": int(test_pred.sum()),
    "test_transactions": int(len(y_test)),
    "confusion_matrix": cm.tolist()
}


print("\nRANDOM FOREST - FINAL TEST RESULTS")
print("=" * 50)

for key, value in metrics.items():
    print(f"{key}: {value}")


# --------------------------------------------------
# 9. Save model and metrics
# --------------------------------------------------

model_path = MODEL_DIR / "fraud_random_forest.joblib"

joblib.dump(model, model_path)

metrics_path = REPORT_DIR / "random_forest_metrics.json"

with open(metrics_path, "w") as file:
    json.dump(metrics, file, indent=4)


# --------------------------------------------------
# 10. Feature importance
# --------------------------------------------------

feature_importance = pd.DataFrame({
    "feature": X.columns,
    "importance": model.feature_importances_
}).sort_values(
    "importance",
    ascending=False
)

feature_importance.to_csv(
    REPORT_DIR / "random_forest_feature_importance.csv",
    index=False
)

print("\nSaved files:")
print("- fraud_random_forest.joblib")
print("- random_forest_metrics.json")
print("- random_forest_threshold_curve.csv")
print("- random_forest_feature_importance.csv")

print("\nRandom Forest training completed!")
