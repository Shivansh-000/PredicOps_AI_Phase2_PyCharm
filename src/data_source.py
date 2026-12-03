import os
import time
import numpy as np
import pandas as pd

from src.data_generator import load_nasa_cmapss_fd001


class TelemetryDataSource:
    """
    Telemetry provider supporting live hardware ingestion, dataset replay,
    and a multi-machine fallback simulator.
    """

    MACHINE_CONFIGS = {
        "M1": {
            "name": "Machine 1 — Assembly Robotic Arm",
            "short_name": "Machine 1 (Robotic Arm)",
            "unit_type": "robotic_arm",
            "zone": "Bay A • Line 1",
            "sim_wear": 0.08,
            "sim_step": 0.0005,
            "sim_hours": 420.5,
            "stage": "healthy_early",
        },
        "M2": {
            "name": "Machine 2 — Hydraulic Press",
            "short_name": "Machine 2 (Hydraulic Press)",
            "unit_type": "hydraulic_press",
            "zone": "Bay A • Line 2",
            "sim_wear": 0.64,
            "sim_step": 0.0020,
            "sim_hours": 1910.0,
            "stage": "warning",
        },
        "M3": {
            "name": "Machine 3 — Milling CNC Spindle",
            "short_name": "Machine 3 (Milling CNC)",
            "unit_type": "cnc_spindle",
            "zone": "Bay B • Precision Cell",
            "sim_wear": 0.94,
            "sim_step": 0.0015,
            "sim_hours": 3480.0,
            "stage": "critical",
        },
        "M4": {
            "name": "Machine 4 — Air Compressor Unit",
            "short_name": "Machine 4 (Air Compressor)",
            "unit_type": "compressor",
            "zone": "Bay C • Utilities",
            "sim_wear": 0.14,
            "sim_step": 0.0006,
            "sim_hours": 860.0,
            "stage": "healthy_mid",
        },
        "M5": {
            "name": "Machine 5 — Conveyor Drive Motor",
            "short_name": "Machine 5 (Conveyor Motor)",
            "unit_type": "drive_motor",
            "zone": "Bay B • Packaging",
            "sim_wear": 0.68,
            "sim_step": 0.0018,
            "sim_hours": 2415.0,
            "stage": "warning_late",
        },
        "M6": {
            "name": "Machine 6 — Industrial Chiller Pump",
            "short_name": "Machine 6 (Chiller Pump)",
            "unit_type": "chiller_pump",
            "zone": "Bay C • Thermal Loop",
            "sim_wear": 0.96,
            "sim_step": 0.0014,
            "sim_hours": 4120.0,
            "stage": "critical_high",
        },
    }

    def __init__(self, base_dir=None, seed=42):
        self.rng = np.random.default_rng(seed)
        self.hardware_latest = {}
        self.hardware_timestamps = {}
        self.machine_names = {k: v["name"] for k, v in self.MACHINE_CONFIGS.items()}
        self.machine_meta = {
            k: {
                "short_name": v["short_name"],
                "unit_type": v["unit_type"],
                "zone": v["zone"],
            }
            for k, v in self.MACHINE_CONFIGS.items()
        }
        self.sim_state = {
            k: {"wear": v["sim_wear"], "step": v["sim_step"], "hours": v["sim_hours"]}
            for k, v in self.MACHINE_CONFIGS.items()
        }

        self.dataset_streams = {}
        self.dataset_pointers = {}
        self.dataset_label = "simulator"
        self.baseline_points = []
        self._load_dataset_streams(base_dir)

    def _row_to_reading(self, row):
        return {
            "temperature": round(float(row["temperature"]), 2),
            "vibration": round(float(row["vibration"]), 3),
            "pressure": round(float(row["pressure"]), 1),
            "rpm": round(float(row["rpm"]), 0),
            "voltage": round(float(row["voltage"]), 1),
            "op_hours": round(float(row["op_hours"]), 2),
        }

    def _load_dataset_streams(self, base_dir):
        if not base_dir:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        nasa_path = os.path.join(base_dir, "data", "train_FD001.txt")
        csv_path = os.path.join(base_dir, "data", "run_to_failure_telemetry.csv")

        df = None
        if os.path.exists(nasa_path):
            df = load_nasa_cmapss_fd001(
                nasa_path,
                test_txt_path=os.path.join(base_dir, "data", "test_FD001.txt"),
                rul_txt_path=os.path.join(base_dir, "data", "RUL_FD001.txt"),
                include_test=True,
            )
            self.dataset_label = "dataset_nasa"
        elif os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            self.dataset_label = "dataset_csv"

        if df is None or df.empty:
            return

        # Select complete run-to-failure trajectories (ending at rul == 0, >= 140 cycles)
        run_stats = df.groupby("machine_id").agg(min_rul=("rul", "min"), length=("rul", "count"))
        full_runs = run_stats[(run_stats["min_rul"] == 0) & (run_stats["length"] >= 140)].index.tolist()
        if len(full_runs) < len(self.MACHINE_CONFIGS):
            full_runs = sorted(df["machine_id"].unique().tolist())

        if not full_runs:
            return

        healthy_df = df[df["rul"] > 60]
        if not healthy_df.empty:
            sample_n = min(50, len(healthy_df))
            sampled = healthy_df.sample(n=sample_n, random_state=42)
            self.baseline_points = [
                {
                    "x": round(float(r["temperature"]), 2),
                    "y": round(float(r["vibration"]), 3),
                }
                for _, r in sampled.iterrows()
            ]

        slot_ids = list(self.MACHINE_CONFIGS.keys())
        indices = np.linspace(0, len(full_runs) - 1, len(slot_ids), dtype=int)

        for slot_id, run_idx in zip(slot_ids, indices):
            run_id = full_runs[run_idx]
            run_rows = df[df["machine_id"] == run_id].reset_index(drop=True)
            if run_rows.empty:
                continue

            self.dataset_streams[slot_id] = run_rows
            n_rows = len(run_rows)
            stage = self.MACHINE_CONFIGS[slot_id]["stage"]

            if stage == "healthy_early":
                ptr = min(n_rows - 1, max(20, int(n_rows * 0.15)))
            elif stage == "healthy_mid":
                ptr = min(n_rows - 1, max(20, int(n_rows * 0.25)))
            elif stage == "warning":
                ptr = max(20, n_rows - 44)
            elif stage == "warning_late":
                ptr = max(20, n_rows - 30)
            elif stage == "critical":
                ptr = max(20, n_rows - 15)
            else:
                ptr = max(20, n_rows - 11)

            self.dataset_pointers[slot_id] = ptr

    def get_warmup_readings(self, machine_id, count=19):
        """Returns up to `count` historical readings prior to the current pointer for clean window initialization."""
        if machine_id in self.dataset_streams and not self.dataset_streams[machine_id].empty:
            stream_df = self.dataset_streams[machine_id]
            ptr = self.dataset_pointers.get(machine_id, 0)
            start = max(0, ptr - count)
            if ptr > start:
                return [self._row_to_reading(stream_df.iloc[i]) for i in range(start, ptr)]

        if machine_id in self.sim_state:
            st = self.sim_state[machine_id]
            w = st["wear"]
            readings = []
            for i in range(count, 0, -1):
                w_hist = max(0.05, w - i * st["step"])
                readings.append({
                    "temperature": round(float(68.0 + 27.0 * (w_hist ** 1.4)), 2),
                    "vibration": round(float(max(0.05, 0.35 + 0.95 * (w_hist ** 1.5))), 3),
                    "pressure": round(float(115.0 + 18.0 * (w_hist ** 1.3)), 1),
                    "rpm": round(float(3200.0 + 310.0 * (w_hist ** 1.3)), 0),
                    "voltage": round(float(230.0 - 16.0 * (w_hist ** 1.3)), 1),
                    "op_hours": round(max(0.0, st["hours"] - i * 0.05), 2),
                })
            return readings
        return []

    def get_machine_meta(self, machine_id):
        if machine_id in self.machine_meta:
            return self.machine_meta[machine_id]
        return {
            "short_name": machine_id,
            "unit_type": "iot_node",
            "zone": "Edge Telemetry",
        }

    def ingest_hardware_reading(self, payload):
        """Stores a real sensor reading pushed from an external device."""
        machine_id = str(payload.get("machine_id", "ESP32-01")).strip()
        if machine_id not in self.machine_names:
            self.machine_names[machine_id] = f"{machine_id} — Live IoT Sensor Node"
            self.machine_meta[machine_id] = {
                "short_name": machine_id,
                "unit_type": "iot_node",
                "zone": "Edge Gateway",
            }

        reading = {
            "temperature": round(float(payload["temperature"]), 2),
            "vibration": round(float(payload["vibration"]), 3),
            "pressure": round(float(payload["pressure"]), 1),
            "rpm": round(float(payload["rpm"]), 0),
            "voltage": round(float(payload["voltage"]), 1),
            "op_hours": round(float(payload.get("op_hours", 100.0)), 2),
        }
        self.hardware_latest[machine_id] = reading
        self.hardware_timestamps[machine_id] = time.time()
        return machine_id, self.machine_names[machine_id], reading

    def perform_maintenance(self, machine_id):
        """Resets a machine back to post-maintenance healthy baseline after servicing."""
        self.hardware_latest.pop(machine_id, None)
        self.hardware_timestamps.pop(machine_id, None)

        if machine_id in self.dataset_streams and not self.dataset_streams[machine_id].empty:
            n_rows = len(self.dataset_streams[machine_id])
            self.dataset_pointers[machine_id] = min(n_rows - 1, 20)

        if machine_id in self.sim_state:
            self.sim_state[machine_id]["wear"] = 0.08
            self.sim_state[machine_id]["step"] = 0.0005

        return machine_id in self.machine_names

    def get_machine_ids(self):
        return list(self.machine_names.keys())

    def get_reading(self, machine_id):
        """
        Returns (machine_name, reading_dict, source_type) for the requested machine.
        Priority: hardware (within 15s) -> dataset stream -> simulator fallback.
        """
        now = time.time()
        if machine_id in self.hardware_latest and (now - self.hardware_timestamps.get(machine_id, 0)) <= 15.0:
            return self.machine_names[machine_id], dict(self.hardware_latest[machine_id]), "hardware"

        if machine_id in self.dataset_streams and not self.dataset_streams[machine_id].empty:
            stream_df = self.dataset_streams[machine_id]
            n_rows = len(stream_df)
            idx = min(self.dataset_pointers[machine_id], n_rows - 1)
            row = stream_df.iloc[idx]

            stage = self.MACHINE_CONFIGS.get(machine_id, {}).get("stage", "")
            if stage.startswith("healthy"):
                healthy_cap = max(21, int(n_rows * 0.50))
                next_idx = idx + 1
                if next_idx >= healthy_cap:
                    next_idx = 20
                self.dataset_pointers[machine_id] = next_idx
            elif stage == "warning":
                # Keep steady warning unit inside its warning operating band
                warn_start = max(20, n_rows - 45)
                warn_end = max(warn_start + 1, n_rows - 33)
                next_idx = idx + 1
                if next_idx >= warn_end:
                    next_idx = warn_start
                self.dataset_pointers[machine_id] = next_idx
            else:
                if idx < n_rows - 1:
                    self.dataset_pointers[machine_id] = idx + 1
                else:
                    # Hold in terminal critical window until maintenance is performed
                    self.dataset_pointers[machine_id] = max(0, n_rows - 3)

            return self.machine_names[machine_id], self._row_to_reading(row), "dataset"

        if machine_id not in self.sim_state:
            self.sim_state[machine_id] = {"wear": 0.15, "step": 0.001, "hours": 100.0}
            self.machine_names[machine_id] = f"{machine_id} — Industrial Unit"

        st = self.sim_state[machine_id]
        st["hours"] += 0.05
        st["wear"] += st["step"]

        if machine_id in ("M1", "M4") and st["wear"] > 0.25:
            st["wear"] = 0.08
        elif st["wear"] > 1.02:
            st["wear"] = 0.96

        w = st["wear"]
        reading = {
            "temperature": round(float(68.0 + 27.0 * (w ** 1.4) + self.rng.normal(0, 1.8)), 2),
            "vibration": round(float(max(0.05, 0.35 + 0.95 * (w ** 1.5) + self.rng.normal(0, 0.05))), 3),
            "pressure": round(float(115.0 + 18.0 * (w ** 1.3) + self.rng.normal(0, 2.5)), 1),
            "rpm": round(float(3200.0 + 310.0 * (w ** 1.3) + self.rng.normal(0, 30.0)), 0),
            "voltage": round(float(230.0 - 16.0 * (w ** 1.3) + self.rng.normal(0, 1.5)), 1),
            "op_hours": round(st["hours"], 2),
        }
        return self.machine_names[machine_id], reading, "simulator"
