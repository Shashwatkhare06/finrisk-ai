
from pathlib import Path
import json

import joblib
import pandas as pd

from xgboost import XGBClassifier

from sklearn.model_selection import train_test_split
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
# 1. Paths and settings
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
# 3. Reproduce 70/15/15 split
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
# 4. Calculate class imbalance weight
# --------------------------------------------------

negative_count = int((y_train == 0).sum())
positive_count = int((y_train == 1).sum())

scale_pos_weight = negative_count / positive_count

print("\nClass imbalance:")
print("Genuine:", negative_count)
print("Fraud:", positive_count)
print("Scale positive weight:", round(scale_pos_weight, 2))


# --------------------------------------------------
# 5. Build XGBoost classifier
# --------------------------------------------------

model = XGBClassifier(
    n_estimators=500,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=5,
    scale_pos_weight=scale_pos_weight,
    objective="binary:logistic",
    eval_metric="aucpr",
    tree_method="hist",
    random_state=42,
    n_jobs=4
)


# --------------------------------------------------
# 6. Train model
# --------------------------------------------------

print("\nTraining XGBoost...")

model.fit(X_train, y_train)

print("Training completed!")


# --------------------------------------------------
# 7. Generate validation probabilities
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
# 8. Select threshold on validation data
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
    REPORT_DIR / "xgboost_threshold_curve.csv",
    index=False
)


# --------------------------------------------------
# 9. Evaluate once on untouched test data
# --------------------------------------------------

print("\nEvaluating XGBoost on test data...")

test_prob = model.predict_proba(X_test)[:, 1]

test_pred = (
    test_prob >= best_threshold
).astype(int)

cm = confusion_matrix(y_test, test_pred)

metrics = {
    "model": "XGBoost",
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

print("\nXGBOOST - FINAL TEST RESULTS")
print("=" * 50)

for key, value in metrics.items():
    print(f"{key}: {value}")


# --------------------------------------------------
# 10. Save model and metrics
# --------------------------------------------------

joblib.dump(
    model,
    MODEL_DIR / "fraud_xgboost.joblib"
)

with open(
    REPORT_DIR / "xgboost_metrics.json",
    "w"
) as file:
    json.dump(metrics, file, indent=4)


# --------------------------------------------------
# 11. Save feature importance
# --------------------------------------------------

importance = pd.DataFrame({
    "feature": X.columns,
    "importance": model.feature_importances_
}).sort_values(
    "importance",
    ascending=False
)

importance.to_csv(
    REPORT_DIR / "xgboost_feature_importance.csv",
    index=False
)


# --------------------------------------------------
# 12. Completion
# --------------------------------------------------

print("\nSaved files:")
print("- fraud_xgboost.joblib")
print("- xgboost_metrics.json")
print("- xgboost_threshold_curve.csv")
print("- xgboost_feature_importance.csv")

print("\nXGBoost training completed!")
