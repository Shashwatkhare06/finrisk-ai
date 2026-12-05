
from pathlib import Path
import pandas as pd

# Locate the project directory
ROOT = Path(__file__).resolve().parents[1]

# Dataset location
DATA_PATH = ROOT / "data" / "raw" / "creditcard.csv"


def inspect_fraud_dataset():

    print("\n" + "=" * 55)
    print("FINRISK AI - FRAUD DATASET INSPECTION")
    print("=" * 55)

    # Check whether the dataset exists
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Download creditcard.csv and place it inside data/raw/"
        )

    print("\nLoading dataset...")

    df = pd.read_csv(DATA_PATH)

    # 1. Dataset dimensions
    print("\n1. DATASET DIMENSIONS")
    print("-" * 40)
    print(f"Rows: {df.shape[0]:,}")
    print(f"Columns: {df.shape[1]}")

    # 2. Column information
    print("\n2. COLUMN NAMES")
    print("-" * 40)
    print(df.columns.tolist())

    # 3. Missing values
    print("\n3. MISSING VALUES")
    print("-" * 40)
    print(df.isnull().sum().sort_values(ascending=False).head(10))

    # 4. Duplicate records
    print("\n4. DUPLICATE RECORDS")
    print("-" * 40)
    print(f"Duplicate rows: {df.duplicated().sum():,}")

    # 5. Fraud distribution
    print("\n5. FRAUD DISTRIBUTION")
    print("-" * 40)

    class_counts = df["Class"].value_counts().sort_index()
    print(class_counts)

    # 6. Fraud percentage
    print("\n6. FRAUD PERCENTAGE")
    print("-" * 40)

    fraud_percentage = (
        df["Class"].eq(1).mean() * 100
    )

    print(f"Fraud percentage: {fraud_percentage:.4f}%")

    # 7. Statistical summary
    print("\n7. STATISTICAL SUMMARY")
    print("-" * 40)
    print(df[["Time", "Amount"]].describe())

    # 8. Final summary
    print("\n8. FINAL DATA QUALITY SUMMARY")
    print("-" * 40)

    print(f"Total transactions: {len(df):,}")
    print(f"Fraud transactions: {(df['Class'] == 1).sum():,}")
    print(f"Legitimate transactions: {(df['Class'] == 0).sum():,}")
    print(f"Missing cells: {df.isnull().sum().sum():,}")
    print(f"Duplicate rows: {df.duplicated().sum():,}")

    print("\nDataset inspection completed successfully.")
    print(df.head(5))


if __name__ == "__main__":
    inspect_fraud_dataset()

