## 🎬 Project Demo

**Watch the working demonstration of FinRisk AI:**

[▶ Watch FinRisk AI – Application Demo]https://github.com/Shashwatkhare06/finrisk-ai/releases/download/v1.0-demo/FinRisk.working.Demo.mov

The demo covers:
- Fraud detection and monitoring
- Credit default risk prediction
- Transaction-level investigation with SHAP explainability
- Rule-based risk classification
- Financial risk ROI simulation

### FinRisk AI – Financial Risk Intelligence Platform

*Machine Learning | Fraud Analytics | Credit Risk | Explainable AI | SQL | Business Intelligence*


# FinRisk AI – Financial Risk Intelligence Platform

An end-to-end financial risk analytics application combining machine learning, explainable AI, SQL-based data management and interactive dashboards to support fraud detection and credit default risk assessment.

## Overview

FinRisk AI is a portfolio project designed to demonstrate how machine learning can support two important financial risk use cases:

1. **Fraud Detection:** Identify potentially fraudulent payment transactions using an XGBoost classification model.
2. **Credit Risk Prediction:** Estimate loan applicant default risk using historical applicant information and an XGBoost classification model.

The application provides model predictions, risk classifications, SHAP-based explanations, transaction investigation capabilities and an ROI scenario simulator.

## Business Problems

### 1. Transaction Fraud Detection

Financial institutions process large volumes of transactions, making manual identification of suspicious activity difficult.

This module aims to:
- Identify potentially fraudulent transactions.
- Reduce unnecessary alerts through threshold optimization.
- Explain individual model predictions using SHAP.
- Support analyst investigation and case review.
- Evaluate model performance using precision, recall and PR-AUC.

### 2. Credit Default Risk Prediction

Lenders need to assess the likelihood of borrowers defaulting on their financial obligations.

This module aims to:
- Evaluate historical loan applicant information.
- Predict default-risk scores.
- Compare Logistic Regression and XGBoost.
- Identify applicants with higher model-assessed risk.
- Demonstrate how predictive analytics can support credit risk assessment.

## System Architecture

```mermaid
flowchart TD
    A[Fraud Transaction Dataset] --> B[Data Cleaning and Validation]
    C[Home Credit Dataset] --> D[Credit Data Preparation]

    B --> E[Fraud Feature Dataset]
    D --> F[Credit Feature Dataset]

    E --> G[Fraud ML Models]
    F --> H[Credit ML Models]

    G --> I[XGBoost Fraud Model]
    H --> J[XGBoost Credit Model]

    I --> K[SHAP Explainability]
    I --> L[Decision Engine]
    L --> M[Transaction Investigation]

    J --> N[Credit Risk Prediction]

    E --> O[SQLite Database]
    O --> P[Fraud Monitoring]

    M --> Q[Analyst Case Reviews]
    Q --> O

    P --> R[Streamlit Application]
    M --> R
    N --> R
    S[ROI Simulator] --> R
```

## Key Features

### Fraud Detection
- Logistic Regression, Random Forest and XGBoost model comparison.
- Class imbalance handling using `scale_pos_weight`.
- Validation-based classification threshold selection.
- Precision, Recall, F1-score, ROC-AUC and PR-AUC evaluation.
- Global and individual prediction explanations using SHAP.
- Transaction investigation interface.

### Credit Risk Prediction
- Home Credit Default Risk dataset.
- Numerical and categorical preprocessing.
- Missing-value imputation.
- StandardScaler and OneHotEncoder.
- Logistic Regression and XGBoost comparison.
- Applicant-level risk score generation.

### Decision Intelligence
- Configurable risk thresholds.
- Low, Medium and High risk classifications.
- Recommended transaction actions.
- Unit tests for decision rules.

### Data Management
- SQLite database integration.
- SQL-based transaction analysis.
- Analyst review storage.
- Transaction-level investigation records.

### Business Impact Simulation
- Interactive ROI simulator.
- Estimated fraud exposure and recovery.
- False-positive investigation costs.
- Scenario-based financial benefit calculations.

## Model Performance

### Fraud Detection – XGBoost

Evaluation on the held-out test dataset:

| Metric | Result |
|---|---:|
| Precision | 82.61% |
| Recall | 80.28% |
| F1-score | 81.43% |
| ROC-AUC | 0.9652 |
| PR-AUC | 0.8032 |
| False Positives | 12 |
| False Negatives | 14 |

Classification threshold: 0.550038.

The threshold was selected using validation data with a minimum recall constraint of 80%.

### Credit Default Prediction – XGBoost

Evaluation on the held-out test dataset:

| Metric | Result |
|---|---:|
| Accuracy | 69.57% |
| Precision | 16.54% |
| Recall | 68.46% |
| F1-score | 26.65% |
| ROC-AUC | 0.7566 |
| PR-AUC | 0.2462 |

The credit model uses an illustrative classification threshold of 0.50.

**Important:** The model scores are not calibrated probabilities. These results are experimental and do not represent production lending or fraud detection performance.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Explainable AI | SHAP |
| Database | SQLite, SQL |
| Visualization | Plotly, Matplotlib |
| Application | Streamlit |
| Model Storage | Joblib |
| Testing | Pytest |

## Datasets

**1. Credit Card Fraud Detection**

Source: [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

Contains anonymized transaction features, transaction amounts and historical fraud labels.

**2. Home Credit Default Risk**

Source: [Kaggle – Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data)

Uses the `application_train.csv` dataset to predict historical loan default outcomes.

Download the datasets separately and place them in the following locations:

```text
data/
├── raw/
│   ├── creditcard.csv
│   └── application_train.csv
└── processed/
    └── creditcard_cleaned.csv
```

## Project Structure

```text
FinRisk-AI/
│
├── app/
│   ├── home.py
│   └── pages/
│       ├── 1_Fraud_Monitoring.py
│       ├── 2_Credit_Risk_Prediction.py
|       ├── 2_Fraud_operations_dashboard.py
│       ├── 3_Transaction_Investigation.py
│       └── 4_ROI_Simulator.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── finrisk.db
│
├── models/
│   ├── fraud_xgboost.joblib
│   ├── fraud_random_forest.joblib
│   ├── credit_xgboost.joblib
│   └── credit_logistic_regression.joblib
│
├── reports/
│   ├── fraud_eda/
│   └── fraud_model/
│
├── scripts/
├── sql/
├── src/
│   └── decision_engine/
├── test/
├── requirements.txt
├── pytest.ini
└── README.md
```

## Installation and Execution

### Prerequisites
- Python 3.11
- pip
- Git

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd FinRisk-AI
```

### 2. Create a virtual environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download datasets

Download the two Kaggle datasets and place the CSV files in the locations specified in the Datasets section.

### 5. Launch the application

```bash
streamlit run app/home.py
```

Open the local Streamlit URL displayed in your terminal.

### 6. Run unit tests

```bash
pytest test/test_decision_engine.py -v
```

## Important Limitations

- This is an educational portfolio project, not a production financial risk system.
- Fraud dataset features V1–V28 are anonymized PCA-derived variables and do not have direct business interpretations.
- Fraud dataset transaction amounts have no explicitly specified currency unit.
- Credit model scores are not calibrated probabilities.
- Classification thresholds are experimental and should not be treated as validated financial policies.
- ROI simulator outputs depend on user-defined assumptions and are not measured business savings.
- Historical dataset labels do not establish real-time fraud or actual lending outcomes.
- The project does not make or automate actual loan approval decisions.

## Future Improvements

- Probability calibration and additional model validation.
- Real-time transaction scoring.
- Model monitoring and drift detection.
- Cloud-based deployment.
- API integration for model inference.
- Improved credit risk explainability.

---

