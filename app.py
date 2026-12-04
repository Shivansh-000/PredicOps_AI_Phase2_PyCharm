import json
import os
from collections import deque
from datetime import datetime, timedelta, timezone
import joblib
import numpy as np
import pandas as pd
import torch
from flask import Flask, jsonify, render_template, request, send_from_directory

import train_pipeline
from src.alerts import AlertManager
from src.data_source import TelemetryDataSource
from src.database import TelemetryDatabase
from src.features import FEATURE_COLUMNS, WINDOW_SIZE, compute_live_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
PLOTS_DIR = os.path.join(MODELS_DIR, "plots")
DB_PATH = os.path.join(BASE_DIR, "data", "predicops.db")

app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"))

REQUIRED_ARTIFACTS = [
    os.path.join(MODELS_DIR, "iso_forest.pkl"),
    os.path.join(MODELS_DIR, "rf_classifier.pkl"),
    os.path.join(MODELS_DIR, "xgb_classifier.pkl"),
    os.path.join(MODELS_DIR, "lstm_classifier.pt"),
    os.path.join(MODELS_DIR, "rul_regressor.pkl"),
    os.path.join(MODELS_DIR, "feature_scaler.pkl"),
    os.path.join(MODELS_DIR, "evaluation_metrics.json"),
]

if not all(os.path.exists(p) for p in REQUIRED_ARTIFACTS):
    print("[PredicOps AI] Training models for initial startup...")
    train_pipeline.run_training_pipeline()

iso_forest = joblib.load(os.path.join(MODELS_DIR, "iso_forest.pkl"))
rf_clf = joblib.load(os.path.join(MODELS_DIR, "rf_classifier.pkl"))
xgb_clf = joblib.load(os.path.join(MODELS_DIR, "xgb_classifier.pkl"))
rul_regressor = joblib.load(os.path.join(MODELS_DIR, "rul_regressor.pkl"))
feature_scaler = joblib.load(os.path.join(MODELS_DIR, "feature_scaler.pkl"))

lstm_ckpt = torch.load(os.path.join(MODELS_DIR, "lstm_classifier.pt"), map_location="cpu", weights_only=True)
lstm_model = train_pipeline.FailureLSTM(
    input_dim=lstm_ckpt["input_dim"],
    hidden_dim=lstm_ckpt["hidden_dim"],
    num_layers=lstm_ckpt["num_layers"],
)
lstm_model.load_state_dict(lstm_ckpt["state_dict"])
lstm_model.eval()

data_source = TelemetryDataSource(base_dir=BASE_DIR, seed=42)
db = TelemetryDatabase(DB_PATH)
alert_manager = AlertManager(db=db, cooldown_seconds=300)

raw_buffers = {}
scaled_seq_buffers = {}
stream_history_buffers = {}
machine_status_rank = {}

IST = timezone(timedelta(hours=5, minutes=30))
STATUS_RANK = {"HEALTHY": 0, "WARNING": 1, "CRITICAL": 2}
RANK_TO_STATUS = {0: "HEALTHY", 1: "WARNING", 2: "CRITICAL"}

UNIT_ACTION_HINTS = {
    "robotic_arm": {
        "thermal": "inspect joint servo drives and axis cooling fan",
        "vibration": "check harmonic reducer backlash and wrist bearing alignment",
        "pressure": "verify pneumatic gripper line regulator and seals",
        "electrical": "check 48V servo bus regulation and encoder cabling",
        "default": "inspect primary axis actuators and servo calibration",
    },
    "hydraulic_press": {
        "thermal": "inspect hydraulic oil cooler and reservoir temperature",
        "vibration": "check main pump coupling and ram guide gibs",
        "pressure": "inspect relief valve, accumulator pre-charge, and cylinder seals",
        "electrical": "check proportional valve solenoid supply voltage",
        "default": "inspect hydraulic manifold pressure and cylinder seals",
    },
    "cnc_spindle": {
        "thermal": "inspect spindle chiller loop and coolant flow rate",
        "vibration": "check ceramic spindle bearings and toolholder balance",
        "pressure": "verify air-oil mist lubrication and drawbar pressure",
        "electrical": "check VFD drive output and spindle motor phase balance",
        "default": "inspect main spindle bearing and thermal cooling loop",
    },
    "compressor": {
        "thermal": "inspect intercooler fins and oil-injection cooling loop",
        "vibration": "check rotary screw bearings and motor mount isolation",
        "pressure": "inspect intake unloader valve and discharge check valve",
        "electrical": "check main contactor and motor starter line voltage",
        "default": "inspect compression stage seals and discharge cooler",
    },
    "drive_motor": {
        "thermal": "inspect motor stator cooling shroud and gearbox oil level",
        "vibration": "check drive pulley alignment, belt tension, and shaft bearings",
        "pressure": "inspect pneumatic brake actuator pressure",
        "electrical": "check VFD bus stability and stator phase current",
        "default": "inspect drive shaft bearings and belt tension",
    },
    "chiller_pump": {
        "thermal": "inspect condenser heat exchanger and glycol loop flow",
        "vibration": "check impeller cavitation and mechanical shaft seal",
        "pressure": "inspect suction strainer and differential bypass valve",
        "electrical": "check pump motor drive voltage and relay contacts",
        "default": "inspect impeller shaft seal and coolant circulation loop",
    },
    "iot_node": {
        "thermal": "inspect housing thermal dissipation and cooling airflow",
        "vibration": "check mounting brackets and rotating shaft balance",
        "pressure": "inspect line pressure regulator and seals",
        "electrical": "check power supply stability and wiring terminals",
        "default": "inspect rotating assembly and thermal cooling path",
    },
}


def _detect_primary_driver(reading, feat_dict):
    drivers = []
    if feat_dict["temperature_roll_mean"] >= 69.2 or reading["temperature"] >= 69.6:
        drivers.append(("thermal", f"elevated temp ({reading['temperature']}°C)"))
    if feat_dict["vibration_roll_mean"] >= 0.50 or reading["vibration"] >= 0.55:
        drivers.append(("vibration", f"high vibration ({reading['vibration']} mm/s)"))
    if reading["pressure"] >= 117.0:
        drivers.append(("pressure", f"pressure drift ({reading['pressure']} PSI)"))
    if reading["voltage"] <= 228.5:
        drivers.append(("electrical", f"voltage sag ({reading['voltage']} V)"))

    if not drivers:
        return "default", "multi-sensor wear drift"
    return drivers[0][0], ", ".join(desc for _, desc in drivers[:2])


def _build_recommendation(status, unit_type, reading, feat_dict, ensemble_prob, predicted_rul):
    hints = UNIT_ACTION_HINTS.get(unit_type, UNIT_ACTION_HINTS["iot_node"])
    driver_key, driver_summary = _detect_primary_driver(reading, feat_dict)
    action = hints.get(driver_key, hints["default"])

    if status == "CRITICAL":
        return (
            f"CRITICAL: Imminent failure risk ({ensemble_prob}%, RUL {predicted_rul}h) driven by {driver_summary}. "
            f"Stop unit at safe cycle boundary and {action}."
        )
    if status == "WARNING":
        return (
            f"WARNING: Progressive degradation ({ensemble_prob}% risk, RUL ~{predicted_rul}h) with {driver_summary}. "
            f"Schedule preventive maintenance to {action}."
        )
    return (
        f"NOMINAL: Operating smoothly within healthy baseline clusters. "
        f"Estimated remaining useful life ~{predicted_rul} hrs."
    )


def _ensure_buffers(machine_id):
    if machine_id in raw_buffers:
        return

    raw_buffers[machine_id] = deque(maxlen=WINDOW_SIZE)
    scaled_seq_buffers[machine_id] = deque(maxlen=WINDOW_SIZE)
    stream_history_buffers[machine_id] = deque(maxlen=WINDOW_SIZE)

    warmup = data_source.get_warmup_readings(machine_id, count=WINDOW_SIZE - 1)
    now_dt = datetime.now(IST)
    total = len(warmup)
    for idx, r in enumerate(warmup):
        raw_buffers[machine_id].append(r)
        feat_vec, feat_dict = compute_live_features(raw_buffers[machine_id])
        X_df = pd.DataFrame([feat_vec], columns=FEATURE_COLUMNS)
        X_scaled = feature_scaler.transform(X_df)
        scaled_seq_buffers[machine_id].append(X_scaled[0])
        is_anom = int(iso_forest.predict(X_scaled)[0]) == -1
        tick_ts = (now_dt - timedelta(seconds=(total - idx) * 2)).strftime("%H:%M:%S")
        stream_history_buffers[machine_id].append({
            "label": tick_ts,
            "temperature": round(float(r["temperature"]), 2),
            "temp_roll_mean": round(float(feat_dict["temperature_roll_mean"]), 2),
            "vibration": round(float(r["vibration"]), 3),
            "is_anomaly": is_anom,
        })


def process_reading(machine_id, machine_name, reading, source_type="simulator"):
    _ensure_buffers(machine_id)
    buf = raw_buffers[machine_id]
    buf.append(reading)

    feat_vec, feat_dict = compute_live_features(buf)
    X_df = pd.DataFrame([feat_vec], columns=FEATURE_COLUMNS)
    X_scaled = feature_scaler.transform(X_df)

    seq_buf = scaled_seq_buffers[machine_id]
    seq_buf.append(X_scaled[0])
    seq_list = list(seq_buf)
    if len(seq_list) < WINDOW_SIZE:
        pad = [seq_list[0]] * (WINDOW_SIZE - len(seq_list))
        seq_list = pad + seq_list
    seq_tensor = torch.tensor(np.array([seq_list], dtype=np.float32))

    is_anomaly = int(iso_forest.predict(X_scaled)[0]) == -1
    anomaly_score = round(float(iso_forest.decision_function(X_scaled)[0]), 3)

    rf_prob = float(rf_clf.predict_proba(X_df)[0][1]) * 100.0
    xgb_prob = float(xgb_clf.predict_proba(X_df)[0][1]) * 100.0
    with torch.no_grad():
        lstm_prob = float(torch.sigmoid(lstm_model(seq_tensor)).item()) * 100.0

    ensemble_prob = round(0.40 * xgb_prob + 0.35 * rf_prob + 0.25 * lstm_prob, 1)
    predicted_rul = round(float(max(1.0, rul_regressor.predict(X_df)[0])), 1)

    if ensemble_prob >= 65.0 or (is_anomaly and ensemble_prob >= 45.0) or predicted_rul <= 18.0:
        raw_status = "CRITICAL"
    elif ensemble_prob >= 25.0 or (is_anomaly and ensemble_prob >= 12.0) or predicted_rul <= 45.0:
        raw_status = "WARNING"
    else:
        raw_status = "HEALTHY"

    # Enforce monotonic degradation: Healthy -> Warning -> Critical (never regress without maintenance)
    prev_rank = machine_status_rank.get(machine_id, 0)
    new_rank = max(prev_rank, STATUS_RANK[raw_status])
    machine_status_rank[machine_id] = new_rank
    status = RANK_TO_STATUS[new_rank]

    meta = data_source.get_machine_meta(machine_id)
    recommendation = _build_recommendation(
        status, meta["unit_type"], reading, feat_dict, ensemble_prob, predicted_rul
    )

    engineered_summary = {
        "temp_roll_mean": round(feat_dict["temperature_roll_mean"], 2),
        "temp_roll_std": round(feat_dict["temperature_roll_std"], 2),
        "vib_roll_mean": round(feat_dict["vibration_roll_mean"], 3),
        "vib_roll_max": round(feat_dict["vibration_roll_max"], 3),
        "temp_roc": round(feat_dict["temperature_roc"], 2),
        "feature_x": round(reading["temperature"], 2),
        "feature_y": round(reading["vibration"], 3),
    }

    payload = {
        "machine_id": machine_id,
        "machine_name": machine_name,
        "short_name": meta["short_name"],
        "zone": meta["zone"],
        "source_type": source_type,
        "status": status,
        "sensors": reading,
        "engineered": engineered_summary,
        "ai": {
            "is_anomaly": is_anomaly,
            "anomaly_score": anomaly_score,
            "failure_probability": ensemble_prob,
            "model_breakdown": {
                "random_forest": round(rf_prob, 1),
                "xgboost": round(xgb_prob, 1),
                "lstm": round(lstm_prob, 1),
            },
            "rul_hours": predicted_rul,
            "recommendation": recommendation,
        },
    }

    db.insert_telemetry(payload, source_type=source_type)
    stream_history_buffers[machine_id].append({
        "label": datetime.now(IST).strftime("%H:%M:%S"),
        "temperature": round(float(reading["temperature"]), 2),
        "temp_roll_mean": round(float(feat_dict["temperature_roll_mean"]), 2),
        "vibration": round(float(reading["vibration"]), 3),
        "is_anomaly": is_anomaly,
    })
    triggered_alert = alert_manager.evaluate_and_notify(payload)
    payload["triggered_alert"] = triggered_alert
    return payload


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/telemetry", methods=["GET"])
def api_telemetry():
    machine_ids = data_source.get_machine_ids()
    selected = request.args.get("machine", "M3")
    if selected not in machine_ids:
        selected = machine_ids[0]

    results = {}
    for m_id in machine_ids:
        m_name, reading, src_type = data_source.get_reading(m_id)
        results[m_id] = process_reading(m_id, m_name, reading, source_type=src_type)

    return jsonify({
        "active": results[selected],
        "recent_stream": list(stream_history_buffers.get(selected, [])),
        "baseline_points": data_source.baseline_points,
        "overview": {
            m_id: {
                "name": results[m_id]["machine_name"],
                "short_name": results[m_id]["short_name"],
                "zone": results[m_id]["zone"],
                "source_type": results[m_id]["source_type"],
                "status": results[m_id]["status"],
                "failure_probability": results[m_id]["ai"]["failure_probability"],
                "rul_hours": results[m_id]["ai"]["rul_hours"],
            }
            for m_id in machine_ids
        },
    })


@app.route("/api/ingest", methods=["POST"])
def api_ingest():
    """Ingests a live sensor reading from an external IoT device or gateway."""
    body = request.get_json(silent=True)
    if not body:
        return jsonify({"error": "Invalid or missing JSON payload."}), 400

    required_fields = ["temperature", "vibration", "pressure", "rpm", "voltage"]
    missing = [f for f in required_fields if f not in body]
    if missing:
        return jsonify({"error": f"Missing required sensor fields: {missing}"}), 400

    try:
        m_id, m_name, reading = data_source.ingest_hardware_reading(body)
    except (ValueError, TypeError) as exc:
        return jsonify({"error": f"Invalid numeric sensor value: {exc}"}), 400

    result = process_reading(m_id, m_name, reading, source_type="hardware")
    return jsonify({"message": "Telemetry ingested and evaluated.", "result": result}), 201


@app.route("/api/maintenance", methods=["POST"])
def api_maintenance():
    """Resets a machine to healthy post-maintenance baseline and re-warms rolling buffers."""
    body = request.get_json(silent=True) or {}
    machine_id = str(body.get("machine_id", "")).strip()
    if machine_id not in data_source.get_machine_ids():
        return jsonify({"error": f"Unknown machine_id: '{machine_id}'"}), 404

    data_source.perform_maintenance(machine_id)
    raw_buffers.pop(machine_id, None)
    scaled_seq_buffers.pop(machine_id, None)
    stream_history_buffers.pop(machine_id, None)
    machine_status_rank[machine_id] = 0

    m_name, reading, src_type = data_source.get_reading(machine_id)
    result = process_reading(machine_id, m_name, reading, source_type=src_type)
    return jsonify({"message": f"Maintenance completed for {machine_id}.", "result": result}), 200


@app.route("/api/history", methods=["GET"])
def api_history():
    machine_id = request.args.get("machine", "M3")
    limit = min(int(request.args.get("limit", 60)), 500)
    rows = db.get_machine_history(machine_id=machine_id, limit=limit)
    return jsonify({"machine_id": machine_id, "count": len(rows), "history": rows})


@app.route("/api/alerts", methods=["GET"])
def api_alerts():
    limit = min(int(request.args.get("limit", 25)), 100)
    alerts = db.get_recent_alerts(limit=limit)
    return jsonify({"count": len(alerts), "alerts": alerts})


@app.route("/api/metrics", methods=["GET"])
def api_metrics():
    metrics_path = os.path.join(MODELS_DIR, "evaluation_metrics.json")
    if not os.path.exists(metrics_path):
        return jsonify({"error": "Evaluation metrics not generated yet."}), 404
    with open(metrics_path, "r", encoding="utf-8") as f:
        return jsonify(json.load(f))


@app.route("/plots/<path:filename>", methods=["GET"])
def serve_plot(filename):
    return send_from_directory(PLOTS_DIR, filename)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    print("\n=======================================================")
    print(f" PredicOps AI Running at: http://127.0.0.1:{port}")
    print("=======================================================\n")
    app.run(host="0.0.0.0", port=port, debug=False)
