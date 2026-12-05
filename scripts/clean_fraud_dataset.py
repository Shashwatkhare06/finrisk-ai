
from pathlib import Path
import pandas as pd

# Project paths
ROOT = Path(__file__).resolve().parents[1]

RAW_PATH = ROOT / "data" / "raw" / "creditcard.csv"
PROCESSED_DIR = ROOT / "data" / "processed"

OUTPUT_PATH = PROCESSED_DIR / "creditcard_cleaned.csv"
REPORT_PATH = PROCESSED_DIR / "fraud_cleaning_report.txt"


def clean_fraud_dataset():

    print("\n" + "=" * 60)
    print("FINRISK AI - FRAUD DATA CLEANING")
    print("=" * 60)

    # 1. Check source file
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {RAW_PATH}")

    # 2. Load original data
    df = pd.read_csv(RAW_PATH)

    original_rows = len(df)

    print(f"\nOriginal rows: {original_rows:,}")

    # 3. Validate expected columns
    if "Class" not in df.columns:
        raise ValueError("Target column 'Class' is missing.")

    if df["Class"].isna().any():
        raise ValueError("Target column contains missing values.")

    if not set(df["Class"].unique()).issubset({0, 1}):
        raise ValueError("Unexpected target labels found.")

    # 4. Check missing values
    missing_before = int(df.isnull().sum().sum())

    print(f"Missing cells before cleaning: {missing_before:,}")

    # 5. Measure duplicates
    duplicate_rows = int(df.duplicated().sum())

    print(f"Extra duplicate occurrences: {duplicate_rows:,}")

    # 6. Capture original target distribution
    original_distribution = (
        df["Class"].value_counts().sort_index().to_dict()
    )

    # 7. Remove exact duplicate rows
    cleaned_df = df.drop_duplicates(keep="first").copy()

    cleaned_rows = len(cleaned_df)

    # 8. Validate cleaned data
    remaining_duplicates = int(cleaned_df.duplicated().sum())
    missing_after = int(cleaned_df.isnull().sum().sum())

    if remaining_duplicates != 0:
        raise ValueError("Duplicate records remain after cleaning.")

    if missing_after != 0:
        raise ValueError("Missing values detected after cleaning.")

    if cleaned_rows + duplicate_rows != original_rows:
        raise ValueError("Unexpected row count after deduplication.")

    # 9. Create output directory
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # 10. Save processed dataset
    cleaned_df.to_csv(OUTPUT_PATH, index=False)

    # 11. Capture cleaned target distribution
    cleaned_distribution = (
        cleaned_df["Class"].value_counts().sort_index().to_dict()
    )

    # 12. Generate cleaning report
    report = f"""
FINRISK AI - FRAUD DATA CLEANING REPORT
=======================================

Original rows: {original_rows:,}
Rows after cleaning: {cleaned_rows:,}
Removed duplicate occurrences: {duplicate_rows:,}

Missing cells before cleaning: {missing_before:,}
Missing cells after cleaning: {missing_after:,}

Duplicates after cleaning: {remaining_duplicates}

Original target distribution:
{original_distribution}

Cleaned target distribution:
{cleaned_distribution}

Cleaning method:
Exact duplicate removal using drop_duplicates(keep='first').

Raw dataset preserved: YES
Processed dataset saved: YES
"""

    REPORT_PATH.write_text(report, encoding="utf-8")

    print("\nCLEANING SUMMARY")
    print("-" * 40)
    print(report)


    print(f"Processed dataset: {OUTPUT_PATH}")
    print(f"Cleaning report: {REPORT_PATH}")

    print("\nFraud dataset cleaning completed successfully!")


if __name__ == "__main__":
    clean_fraud_dataset()
