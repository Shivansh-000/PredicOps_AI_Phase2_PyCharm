from contextlib import closing
import os
import sqlite3
from datetime import datetime, timedelta, timezone

IST = timezone(timedelta(hours=5, minutes=30))


class TelemetryDatabase:
    """SQLite persistence layer for telemetry, predictions, and alerts."""

    def __init__(self, db_path):
        self.db_path = db_path
        self._insert_counter = 0
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self._init_schema()

    def _connect(self):
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self):
        with closing(self._connect()) as conn, conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS telemetry_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    machine_id TEXT NOT NULL,
                    machine_name TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    temperature REAL NOT NULL,
                    vibration REAL NOT NULL,
                    pressure REAL NOT NULL,
                    rpm REAL NOT NULL,
                    voltage REAL NOT NULL,
                    op_hours REAL NOT NULL,
                    status TEXT NOT NULL,
                    failure_probability REAL NOT NULL,
                    predicted_rul REAL NOT NULL,
                    is_anomaly INTEGER NOT NULL,
                    anomaly_score REAL NOT NULL
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_telemetry_machine_id
                ON telemetry_logs (machine_id, id DESC)
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS alert_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    machine_id TEXT NOT NULL,
                    machine_name TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    message TEXT NOT NULL,
                    email_sent INTEGER NOT NULL,
                    failure_probability REAL NOT NULL,
                    predicted_rul REAL NOT NULL
                )
            """)

    def insert_telemetry(self, payload, source_type="simulator"):
        ts = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S")
        s = payload["sensors"]
        ai = payload["ai"]
        self._insert_counter += 1

        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO telemetry_logs (
                    timestamp, machine_id, machine_name, source_type,
                    temperature, vibration, pressure, rpm, voltage, op_hours,
                    status, failure_probability, predicted_rul, is_anomaly, anomaly_score
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    payload["machine_id"],
                    payload["machine_name"],
                    source_type,
                    s["temperature"],
                    s["vibration"],
                    s["pressure"],
                    s["rpm"],
                    s["voltage"],
                    s["op_hours"],
                    payload["status"],
                    ai["failure_probability"],
                    ai["rul_hours"],
                    1 if ai["is_anomaly"] else 0,
                    ai["anomaly_score"],
                ),
            )
            if self._insert_counter % 60 == 0:
                conn.execute("""
                    DELETE FROM telemetry_logs
                    WHERE id NOT IN (
                        SELECT id FROM telemetry_logs ORDER BY id DESC LIMIT 6000
                    )
                """)

    def insert_alert(self, machine_id, machine_name, severity, message, email_sent, fail_prob, rul_hours):
        ts = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S")
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO alert_logs (
                    timestamp, machine_id, machine_name, severity, message,
                    email_sent, failure_probability, predicted_rul
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    machine_id,
                    machine_name,
                    severity,
                    message,
                    1 if email_sent else 0,
                    fail_prob,
                    rul_hours,
                ),
            )

    def get_machine_history(self, machine_id, limit=60):
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT timestamp, machine_id, source_type, temperature, vibration,
                       pressure, rpm, voltage, op_hours, status,
                       failure_probability, predicted_rul, is_anomaly
                FROM telemetry_logs
                WHERE machine_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (machine_id, int(limit)),
            ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def get_recent_alerts(self, limit=25):
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT id, timestamp, machine_id, machine_name, severity,
                       message, email_sent, failure_probability, predicted_rul
                FROM alert_logs
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]
