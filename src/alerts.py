import os
import smtplib
import time
from email.mime.text import MIMEText


class AlertManager:
    """
    Handles CRITICAL machine alerts with:
    1. Per-machine cooldown (default 300s) to prevent inbox and database spam.
    2. Optional SMTP email delivery configured strictly via environment variables
       (never hard-coded credentials).
    """

    def __init__(self, db, cooldown_seconds=300):
        self.db = db
        self.cooldown_seconds = cooldown_seconds
        self._last_alert_time = {}

    def _send_smtp_email(self, subject, body):
        sender = os.environ.get("ALERT_EMAIL_SENDER", "").strip()
        password = os.environ.get("ALERT_EMAIL_PASSWORD", "").strip()
        receiver = os.environ.get("ALERT_EMAIL_RECEIVER", "").strip()
        smtp_server = os.environ.get("SMTP_SERVER", "smtp.gmail.com").strip()
        smtp_port = int(os.environ.get("SMTP_PORT", "587"))

        if not (sender and password and receiver):
            return False

        msg = MIMEText(body)
        msg["Subject"] = subject
        msg["From"] = sender
        msg["To"] = receiver

        try:
            with smtplib.SMTP(smtp_server, smtp_port, timeout=5) as server:
                server.starttls()
                server.login(sender, password)
                server.sendmail(sender, [receiver], msg.as_string())
            return True
        except Exception as exc:
            print(f"[AlertManager] SMTP delivery skipped/failed: {exc}")
            return False

    def evaluate_and_notify(self, telemetry_payload):
        """
        Logs WARNING and CRITICAL alerts with per-(machine, severity) cooldown,
        and dispatches optional SMTP email for CRITICAL events.
        """
        severity = telemetry_payload["status"]
        if severity not in ("WARNING", "CRITICAL"):
            return None

        machine_id = telemetry_payload["machine_id"]
        now = time.time()
        cooldown_key = (machine_id, severity)
        last_sent = self._last_alert_time.get(cooldown_key, 0.0)

        if (now - last_sent) < self.cooldown_seconds:
            return None

        self._last_alert_time[cooldown_key] = now
        ai = telemetry_payload["ai"]
        sensors = telemetry_payload["sensors"]

        email_sent = False
        if severity == "CRITICAL":
            subject = f"[PredicOps AI CRITICAL] {telemetry_payload['machine_name']} ({machine_id})"
            body = (
                f"Machine: {telemetry_payload['machine_name']} ({machine_id})\n"
                f"Status: CRITICAL\n"
                f"Failure Probability: {ai['failure_probability']}%\n"
                f"Predicted RUL: {ai['rul_hours']} hours\n"
                f"Live Sensors -> Temp: {sensors['temperature']} C, Vib: {sensors['vibration']} mm/s, "
                f"Pressure: {sensors['pressure']} PSI, RPM: {sensors['rpm']}, Voltage: {sensors['voltage']} V\n"
                f"Action Required: {ai['recommendation']}\n"
            )
            email_sent = self._send_smtp_email(subject, body)

        self.db.insert_alert(
            machine_id=machine_id,
            machine_name=telemetry_payload["machine_name"],
            severity=severity,
            message=ai["recommendation"],
            email_sent=email_sent,
            fail_prob=ai["failure_probability"],
            rul_hours=ai["rul_hours"],
        )
        return {
            "machine_id": machine_id,
            "machine_name": telemetry_payload["machine_name"],
            "severity": severity,
            "message": ai["recommendation"],
            "email_sent": email_sent,
        }
