import pytest
import app as app_module
from src.alerts import AlertManager
from src.database import TelemetryDatabase


@pytest.fixture
def client(tmp_path, monkeypatch):
    test_db = TelemetryDatabase(str(tmp_path / "test_predicops.db"))
    monkeypatch.setattr(app_module, "db", test_db)
    monkeypatch.setattr(app_module, "alert_manager", AlertManager(db=test_db, cooldown_seconds=300))
    app_module.app.config["TESTING"] = True
    with app_module.app.test_client() as client:
        yield client


def test_telemetry_endpoint(client):
    res = client.get("/api/telemetry?machine=M1")
    assert res.status_code == 200
    data = res.get_json()
    assert "active" in data
    assert "overview" in data
    assert "recent_stream" in data
    assert len(data["recent_stream"]) == 20
    assert len(data["overview"]) >= 6
    for mid in ("M1", "M2", "M3", "M4", "M5", "M6"):
        assert mid in data["overview"]
    assert data["active"]["machine_id"] == "M1"
    assert data["active"]["status"] == "HEALTHY"
    assert "rul_hours" in data["active"]["ai"]
    assert "model_breakdown" in data["active"]["ai"]


def test_hardware_ingest_and_history_endpoints(client):
    payload = {
        "machine_id": "TEST-NODE-01",
        "temperature": 91.5,
        "vibration": 1.15,
        "pressure": 130.2,
        "rpm": 3460,
        "voltage": 215.0,
        "op_hours": 120.5,
    }
    res = client.post("/api/ingest", json=payload)
    assert res.status_code == 201
    body = res.get_json()
    assert body["result"]["source_type"] == "hardware"
    assert body["result"]["status"] in ("WARNING", "CRITICAL")

    hist_res = client.get("/api/history?machine=TEST-NODE-01&limit=5")
    assert hist_res.status_code == 200
    hist_data = hist_res.get_json()
    assert hist_data["count"] >= 1


def test_ingest_validation_rejects_missing_fields(client):
    res = client.post("/api/ingest", json={"machine_id": "M1", "temperature": 70.0})
    assert res.status_code == 400


def test_metrics_and_alerts_endpoints(client):
    m_res = client.get("/api/metrics")
    assert m_res.status_code == 200
    metrics = m_res.get_json()
    assert len(metrics["classifiers"]) == 3
    assert "mae_hours" in metrics["rul_regression"]

    a_res = client.get("/api/alerts")
    assert a_res.status_code == 200
    assert "alerts" in a_res.get_json()


def test_critical_machine_holds_state_until_maintenance(client):
    for _ in range(25):
        res = client.get("/api/telemetry?machine=M3")
        assert res.status_code == 200
        data = res.get_json()
        assert data["active"]["status"] == "CRITICAL"

    maint_res = client.post("/api/maintenance", json={"machine_id": "M3"})
    assert maint_res.status_code == 200
    maint_data = maint_res.get_json()
    assert maint_data["result"]["status"] == "HEALTHY"


def test_warning_machines_never_regress_and_log_warnings(client):
    # Reset M2 to warning band start and verify it stays WARNING without regressing to HEALTHY
    app_module.data_source.dataset_pointers["M2"] = max(
        20, len(app_module.data_source.dataset_streams["M2"]) - 44
    )
    app_module.machine_status_rank["M2"] = 0
    app_module.raw_buffers.pop("M2", None)
    app_module.scaled_seq_buffers.pop("M2", None)

    for _ in range(15):
        res = client.get("/api/telemetry?machine=M2")
        assert res.status_code == 200
        overview = res.get_json()["overview"]
        assert overview["M2"]["status"] == "WARNING"
        assert overview["M1"]["status"] == "HEALTHY"
        assert overview["M4"]["status"] == "HEALTHY"

    alerts_res = client.get("/api/alerts")
    assert alerts_res.status_code == 200
    severities = {a["severity"] for a in alerts_res.get_json()["alerts"]}
    assert "WARNING" in severities
    assert "CRITICAL" in severities
