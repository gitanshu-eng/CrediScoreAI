"""
CrediScore AI — Phase 7: SQLite Prediction History Manager (Feature 9)
Persists applicant inputs (INR schema), predicted risk band, 300–900 credit score, and model used.

Databases created before the India localization stored a 0–100 risk score and DM-based
inputs. Those rows cannot be shown on the 300–900 scale, so on first use the old table is
renamed to `prediction_history_legacy_dm` (kept, not deleted) and a fresh table is created.
"""

import os
import json
import sqlite3
from datetime import datetime
import pandas as pd


class PredictionDatabase:
    def __init__(self, db_path: str):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._init_table()

    def _connect(self):
        return sqlite3.connect(self.db_path)

    def _init_table(self):
        with self._connect() as conn:
            cols = {row[1] for row in conn.execute("PRAGMA table_info(prediction_history)")}
            if cols and "credit_score" not in cols:
                existing = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                legacy, n = "prediction_history_legacy_dm", 2
                while legacy in existing:
                    legacy, n = f"prediction_history_legacy_dm_{n}", n + 1
                conn.execute(f"ALTER TABLE prediction_history RENAME TO {legacy}")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS prediction_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    model_used TEXT NOT NULL,
                    predicted_label TEXT NOT NULL,
                    credit_score INTEGER NOT NULL,
                    risk_category TEXT NOT NULL,
                    bad_risk_probability REAL NOT NULL,
                    applicant_inputs_json TEXT NOT NULL
                )
            """)
            conn.commit()

    def log_prediction(self, applicant_inputs: dict, prediction_result: dict) -> int:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO prediction_history (
                    timestamp, model_used, predicted_label, credit_score,
                    risk_category, bad_risk_probability, applicant_inputs_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    prediction_result["model_used"],
                    prediction_result["predicted_label"],
                    int(prediction_result["credit_score"]),
                    prediction_result["risk_category"],
                    float(prediction_result["bad_risk_probability"]),
                    json.dumps(applicant_inputs, ensure_ascii=False),
                ),
            )
            conn.commit()
            return cur.lastrowid

    def get_history(self, limit: int = 100) -> pd.DataFrame:
        with self._connect() as conn:
            df = pd.read_sql_query(
                "SELECT * FROM prediction_history ORDER BY id DESC LIMIT ?",
                conn,
                params=(limit,),
            )
        return df

    def clear_history(self):
        with self._connect() as conn:
            conn.execute("DELETE FROM prediction_history")
            conn.commit()
