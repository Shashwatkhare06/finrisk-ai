
from pathlib import Path
import sqlite3

ROOT = Path(__file__).resolve().parents[1]

DB_PATH = ROOT / "data" / "finrisk.db"
SQL_PATH = ROOT / "sql" / "fraud_analysis.sql"


def run_queries():

    if not DB_PATH.exists():
        raise FileNotFoundError("SQLite database not found.")

    if not SQL_PATH.exists():
        raise FileNotFoundError("SQL analysis file not found.")

    connection = sqlite3.connect(DB_PATH)

    try:
        sql_text = SQL_PATH.read_text(encoding="utf-8")

        # Split SQL statements and execute individually
        queries = [
            query.strip()
            for query in sql_text.split(";")
            if query.strip()
        ]

        cursor = connection.cursor()

        for number, query in enumerate(queries, start=1):

            print("\n" + "=" * 55)
            print(f"QUERY {number}")
            print("=" * 55)

            cursor.execute(query)

            if cursor.description:
                columns = [
                    column[0] for column in cursor.description
                ]

                rows = cursor.fetchall()

                print(" | ".join(columns))
                print("-" * 55)

                for row in rows:
                    print(" | ".join(str(value) for value in row))

    finally:
        connection.close()


if __name__ == "__main__":
    run_queries()

