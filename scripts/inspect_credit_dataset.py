
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "application_train.csv"

df = pd.read_csv(DATA_PATH)

print("\n========== DATASET OVERVIEW ==========")
print("Shape:", df.shape)
print("Duplicate rows:", df.duplicated().sum())

print("\n========== MISSING VALUES ==========")
missing = df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)

missing_report = pd.DataFrame({
    "missing_count": missing,
    "missing_percentage": (missing / len(df) * 100).round(2)
})

print(missing_report.head(20))

print("\n========== DATA TYPES ==========")
print(df.dtypes.value_counts())

print("\n========== TARGET DISTRIBUTION ==========")
print(df["TARGET"].value_counts())
print((df["TARGET"].value_counts(normalize=True) * 100).round(2))

print("\n========== NUMERIC SUMMARY ==========")
print(df.describe().round(2))
