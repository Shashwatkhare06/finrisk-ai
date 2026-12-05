
from pathlib import Path
import sqlite3
from datetime import datetime


ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data" / "finrisk.db"


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def initialize_review_table():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS fraud_case_reviews (
                transaction_id INTEGER PRIMARY KEY,
                decision TEXT NOT NULL,
                analyst_notes TEXT,
                updated_at TEXT NOT NULL
            )
        """)
        conn.commit()


def save_review(transaction_id, decision, analyst_notes):
    updated_at = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )

    with get_connection() as conn:
        conn.execute("""
            INSERT INTO fraud_case_reviews (
                transaction_id,
                decision,
                analyst_notes,
                updated_at
            )
            VALUES (?, ?, ?, ?)
            ON CONFLICT(transaction_id)
            DO UPDATE SET
                decision = excluded.decision,
                analyst_notes = excluded.analyst_notes,
                updated_at = excluded.updated_at
        """, (
            int(transaction_id),
            decision,
            analyst_notes,
            updated_at
        ))
        conn.commit()


def get_review(transaction_id):
    with get_connection() as conn:
        row = conn.execute("""
            SELECT transaction_id, decision, analyst_notes, updated_at
            FROM fraud_case_reviews
            WHERE transaction_id = ?
        """, (int(transaction_id),)).fetchone()

    if row is None:
        return None

    return {
        "transaction_id": row[0],
        "decision": row[1],
        "analyst_notes": row[2] or "",
        "updated_at": row[3]
    }


def get_all_reviews():
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT transaction_id, decision, analyst_notes, updated_at
            FROM fraud_case_reviews
            ORDER BY updated_at DESC
        """).fetchall()

    return [
        {
            "transaction_id": row[0],
            "decision": row[1],
            "analyst_notes": row[2] or "",
            "updated_at": row[3]
        }
        for row in rows
    ]
