
from pathlib import Path
import sqlite3
import pandas as pd

# Project paths
ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "creditcard_cleaned.csv"
DB_PATH = ROOT / "data" / "finrisk.db"


def load_fraud_data():

    print("\n" + "=" * 55)
    print("FINRISK AI - SQLITE DATA LOADING")
    print("=" * 55)

    # 1. Validate source file
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {DATA_PATH}"
        )

    # 2. Create database directory if necessary
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    # 3. Connect to SQLite
    connection = sqlite3.connect(DB_PATH)

    try:
        print("\nLoading processed CSV...")

        df = pd.read_csv(DATA_PATH)

        # 4. Validate required columns
        if "Class" not in df.columns:
            raise ValueError("Class column is missing.")

        if df["Class"].isna().any():
            raise ValueError("Target column contains missing values.")

        print(f"Records to load: {len(df):,}")

        # 5. Load data into SQLite in chunks
        df.to_sql(
            name="fraud_transactions",
            con=connection,
            if_exists="replace",
            index=False,
            chunksize=10000
        )

        # 6. Create indexes for frequently queried columns
        cursor = connection.cursor()

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_fraud_class
            ON fraud_transactions(Class)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_fraud_time
            ON fraud_transactions(Time)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_fraud_amount
            ON fraud_transactions(Amount)
        """)

        connection.commit()

        # 7. Verify database records
        result = pd.read_sql_query(
            "SELECT COUNT(*) AS total_records FROM fraud_transactions",
            connection
        )

        database_count = int(result.iloc[0]["total_records"])

        # 8. Validate target distribution
        distribution = pd.read_sql_query(
            """
            SELECT Class, COUNT(*) AS transaction_count
            FROM fraud_transactions
            GROUP BY Class
            ORDER BY Class
            """,
            connection
        )

        print("\nDATABASE VERIFICATION")
        print("-" * 40)
        print(f"CSV records: {len(df):,}")
        print(f"Database records: {database_count:,}")

        print("\nTARGET DISTRIBUTION")
        print(distribution.to_string(index=False))

        if database_count != len(df):
            raise ValueError("CSV and database row counts do not match.")

        print("\nIndexes created:")
        print("- idx_fraud_class")
        print("- idx_fraud_time")
        print("- idx_fraud_amount")

        print(f"\nDatabase saved at: {DB_PATH}")
        print("\nSQLite loading completed successfully!")

    finally:
        connection.close()


if __name__ == "__main__":
    load_fraud_data()
