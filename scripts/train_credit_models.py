
from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "raw" / "application_train.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports" / "credit_model"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# 1. Load data
print("Loading credit dataset...")
df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["TARGET", "SK_ID_CURR"])
y = df["TARGET"]

# 2. Identify feature types
numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

print("Numerical features:", len(numeric_features))
print("Categorical features:", len(categorical_features))

# 3. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# 4. Preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])


# 5. Calculate class imbalance
negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

class_weight_ratio = negative_count / positive_count

print("Class weight ratio:", round(class_weight_ratio, 2))


# 6. Define models
models = {
    "logistic_regression": LogisticRegression(
        max_iter=500,
        class_weight="balanced",
        solver="saga",
        random_state=42
    ),

    "xgboost": XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5,
        scale_pos_weight=class_weight_ratio,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        random_state=42,
        n_jobs=4
    )
}


# 7. Train and evaluate
results = {}

for model_name, classifier in models.items():

    print(f"\n========== Training {model_name} ==========")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    scores = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(
            y_test, predictions, zero_division=0
        )),
        "recall": float(recall_score(
            y_test, predictions, zero_division=0
        )),
        "f1": float(f1_score(
            y_test, predictions, zero_division=0
        )),
        "roc_auc": float(roc_auc_score(y_test, scores)),
        "pr_auc": float(average_precision_score(y_test, scores)),
        "confusion_matrix": confusion_matrix(
            y_test, predictions
        ).tolist()
    }

    results[model_name] = metrics

    joblib.dump(
        pipeline,
        MODEL_DIR / f"credit_{model_name}.joblib"
    )

    print(json.dumps(metrics, indent=4))


# 8. Save evaluation results
with open(REPORT_DIR / "model_metrics.json", "w") as file:
    json.dump(results, file, indent=4)

print("\nTraining completed.")
print("Models saved in:", MODEL_DIR)
print("Metrics saved in:", REPORT_DIR)
