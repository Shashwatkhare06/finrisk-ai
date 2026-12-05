
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "creditcard.csv"


def analyze_duplicates():

    print("\nFINRISK AI - DUPLICATE INVESTIGATION")
    print("=" * 55)

    df = pd.read_csv(DATA_PATH)

    # 1. Exact duplicate records
    exact_duplicates = df.duplicated(keep=False)

    print("\n1. EXACT DUPLICATE ANALYSIS")
    print("-" * 40)
    print("Rows involved in exact duplicates:", exact_duplicates.sum())
    print("Duplicate occurrences after first:", df.duplicated().sum())

    # 2. Compare feature values without the target
    feature_columns = [
        column for column in df.columns if column != "Class"
    ]

    feature_duplicates = df.duplicated(
        subset=feature_columns,
        keep=False
    )

    print("\n2. DUPLICATE FEATURES")
    print("-" * 40)
    print("Rows sharing identical features:", feature_duplicates.sum())

    # 3. Check whether identical features have conflicting labels
    duplicate_groups = (
        df.groupby(feature_columns, dropna=False)["Class"]
        .nunique()
    )

    conflicting_groups = duplicate_groups[
        duplicate_groups > 1
    ]

    print("\n3. CONFLICTING TARGET LABELS")
    print("-" * 40)
    print("Groups with conflicting labels:", len(conflicting_groups))

    # 4. Fraud distribution among exact duplicate rows
    print("\n4. EXACT DUPLICATE LABEL DISTRIBUTION")
    print("-" * 40)

    duplicate_records = df[exact_duplicates]

    print(duplicate_records["Class"].value_counts())

    # 5. Final recommendation
    print("\n5. INVESTIGATION SUMMARY")
    print("-" * 40)

    if len(conflicting_groups) > 0:
        print(
            "WARNING: Identical feature records have "
            "different target labels."
        )
        print("Investigate these records before deduplication.")
    else:
        print(
            "No conflicting labels found among identical "
            "feature groups."
        )

    print("\nInvestigation completed.")


if __name__ == "__main__":
    analyze_duplicates()
