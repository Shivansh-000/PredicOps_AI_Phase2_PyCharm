"""
Example IoT Edge Client (ESP32 / Raspberry Pi / Python Gateway Simulator)
Demonstrates how real sensor hardware pushes live JSON telemetry to PredicOps AI's
POST /api/ingest endpoint, replacing the built-in simulator for that machine ID.
"""
import time
import urllib.request
import json
import random

API_URL = "http://127.0.0.1:5000/api/ingest"
MACHINE_ID = "M1"  # Overrides Machine 1 with live external sensor packets


def send_sensor_packet(step):
    # Simulate gradual overheating after step 10 to demonstrate live hardware alert triggering
    wear = max(0.0, (step - 10) * 0.04)
    payload = {
        "machine_id": MACHINE_ID,
        "temperature": round(68.5 + wear * 25.0 + random.uniform(-1.0, 1.0), 2),
        "vibration": round(0.34 + wear * 0.85 + random.uniform(-0.03, 0.03), 3),
        "pressure": round(115.0 + wear * 14.0 + random.uniform(-1.5, 1.5), 1),
        "rpm": round(3200 + wear * 260 + random.uniform(-15, 15), 0),
        "voltage": round(230.0 - wear * 14.0 + random.uniform(-0.8, 0.8), 1),
        "op_hours": round(500.0 + step * 0.1, 2),
    }

    req = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        ai = body["result"]["ai"]
        print(
            f"[Step {step:02d}] Sent {payload['temperature']}°C, {payload['vibration']} mm/s -> "
            f"Status: {body['result']['status']} | Fail Risk: {ai['failure_probability']}% | "
            f"Pred RUL: {ai['rul_hours']}h"
        )


if __name__ == "__main__":
    print(f"Streaming live IoT sensor packets to {API_URL} for {MACHINE_ID}...")
    print("Keep app.py running in another tab and watch Machine 1 switch to HARDWARE mode!\n")
    for step in range(1, 35):
        try:
            send_sensor_packet(step)
        except Exception as e:
            print(f"Connection error (is app.py running?): {e}")
        time.sleep(1.2)
