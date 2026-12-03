import os
import numpy as np
import pandas as pd

# Warning horizon: target = 1 if machine fails within the next 24 operating hours
FAILURE_HORIZON_HOURS = 24


def generate_run_to_failure_data(
    n_machines=120,
    output_csv_path=None,
    seed=42,
):
    """
    Generates realistic run-to-failure trajectories for multiple machines:
    - Each machine has unique initial calibration offsets (causes healthy vs. early-wear overlap).
    - Gradual nonlinear degradation across 3 fault modes (thermal, mechanical bearing, combined).
    - Transient load bursts & realistic Gaussian sensor noise so accuracy stays honest (~91-96%).
    - Ground-truth Remaining Useful Life (rul) and binary failure_soon label.
    """
    rng = np.random.default_rng(seed)
    all_runs = []

    for machine_id in range(1, n_machines + 1):
        total_life = int(rng.integers(180, 321))
        start_op_hours = float(rng.uniform(0, 1200))

        base_temp = rng.normal(68.0, 2.8)
        base_vib = rng.normal(0.35, 0.06)
        base_press = rng.normal(115.0, 3.5)
        base_rpm = rng.normal(3200.0, 35.0)
        base_volt = rng.normal(230.0, 1.8)

        fault_mode = machine_id % 3
        wear_onset = rng.uniform(0.45, 0.72)
        wear_severity = rng.uniform(0.80, 1.25)

        t = np.arange(total_life, dtype=np.float64)
        life_frac = t / max(total_life - 1, 1)

        raw_wear = np.maximum(0.0, (life_frac - wear_onset) / (1.0 - wear_onset))
        degradation = wear_severity * (raw_wear ** 1.65)

        benign_spike = (rng.random(total_life) < 0.06).astype(float) * rng.uniform(3.5, 8.0, total_life)

        if fault_mode == 0:
            temp_drift = 25.0 * degradation + benign_spike
            vib_drift = 0.32 * degradation
            press_drift = 15.0 * degradation + 0.5 * benign_spike
            rpm_drift = 135.0 * degradation
            volt_drift = -10.5 * degradation
        elif fault_mode == 1:
            temp_drift = 13.5 * degradation + benign_spike
            vib_drift = 0.92 * degradation
            press_drift = 7.5 * degradation
            rpm_drift = 250.0 * degradation
            volt_drift = -6.5 * degradation
        else:
            temp_drift = 20.0 * degradation + benign_spike
            vib_drift = 0.68 * degradation
            press_drift = 12.5 * degradation
            rpm_drift = 200.0 * degradation
            volt_drift = -14.5 * degradation

        noise_mult = 1.0 + 0.65 * degradation
        temperature = base_temp + temp_drift + rng.normal(0, 3.6 * noise_mult, total_life)
        vibration = np.maximum(0.05, base_vib + vib_drift + rng.normal(0, 0.11 * noise_mult, total_life))
        pressure = base_press + press_drift + rng.normal(0, 5.0 * noise_mult, total_life)
        rpm = base_rpm + rpm_drift + rng.normal(0, 62.0 * noise_mult, total_life)
        voltage = base_volt + volt_drift + rng.normal(0, 3.2 * noise_mult, total_life)
        op_hours = start_op_hours + t

        rul = (total_life - 1) - t
        failure_soon = (rul <= FAILURE_HORIZON_HOURS).astype(int)

        run_df = pd.DataFrame({
            "machine_id": machine_id,
            "cycle": t.astype(int) + 1,
            "fault_mode": fault_mode,
            "temperature": np.round(temperature, 3),
            "vibration": np.round(vibration, 4),
            "pressure": np.round(pressure, 3),
            "rpm": np.round(rpm, 2),
            "voltage": np.round(voltage, 2),
            "op_hours": np.round(op_hours, 2),
            "rul": rul.astype(int),
            "failure_soon": failure_soon,
        })
        all_runs.append(run_df)

    full_df = pd.concat(all_runs, ignore_index=True)

    if output_csv_path:
        os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
        full_df.to_csv(output_csv_path, index=False)

    return full_df


def _map_cmapss_raw_to_schema(raw_df, final_rul_by_machine=None, id_offset=0):
    """
    Maps NASA C-MAPSS columns (machine_id, cycle, op_setting_1..3, s1..s21) into
    PredicOps AI's 6-sensor telemetry schema using calibrated physical scaling:
      - temperature (~67-69 C normal, rising with s2/s4 thermal load)
      - vibration (~0.30-0.90 mm/s derived from s12 physical ratio drop)
      - pressure (~113-117 PSI derived from s11 static pressure)
      - rpm (~3188 RPM derived from s8 physical fan speed)
      - voltage (~228-231 V derived from s14 core speed drift)
    If final_rul_by_machine is provided (as for test_FD001.txt + RUL_FD001.txt),
    uses the true remaining cycles from RUL_FD001.txt; otherwise computes run-to-failure
    remaining cycles from each engine's final cycle in train_FD001.txt.
    """
    m_ids = raw_df["machine_id"].astype(int) + id_offset
    cycles = raw_df["cycle"].astype(int)

    if final_rul_by_machine is not None:
        max_c = raw_df.groupby("machine_id")["cycle"].transform("max")
        extra_rul = raw_df["machine_id"].astype(int).map(final_rul_by_machine).fillna(0)
        rul = (max_c - cycles) + extra_rul
    else:
        max_c = raw_df.groupby("machine_id")["cycle"].transform("max")
        rul = max_c - cycles

    # Calibrated mappings aligned with PredicOps AI's sensor ranges
    temperature = 67.5 + (raw_df["s2"] - 642.0) * 0.9 + (raw_df["s4"] - 1400.0) * 0.05
    vibration = np.clip(0.32 + (522.2 - raw_df["s12"]) * 0.18, 0.08, 1.80)
    pressure = 115.0 + (raw_df["s11"] - 47.5) * 1.8
    rpm = raw_df["s8"] + 800.0
    voltage = 230.0 - (raw_df["s14"] - 8140.0) * 0.04

    return pd.DataFrame({
        "machine_id": m_ids,
        "cycle": cycles,
        "fault_mode": 0,
        "temperature": np.round(temperature, 3),
        "vibration": np.round(vibration, 4),
        "pressure": np.round(pressure, 3),
        "rpm": np.round(rpm, 2),
        "voltage": np.round(voltage, 2),
        "op_hours": cycles.astype(float),
        "rul": rul.astype(int),
        "failure_soon": (rul <= FAILURE_HORIZON_HOURS).astype(int),
    })


def load_nasa_cmapss_fd001(train_txt_path, test_txt_path=None, rul_txt_path=None, include_test=True):
    """
    Loads NASA C-MAPSS FD001 files (train_FD001.txt, and optionally test_FD001.txt + RUL_FD001.txt).
    Returns a combined run-to-failure DataFrame with unique machine_id per engine run
    (engines 1..100 from train_FD001, and 101..200 from test_FD001 when included)
    so GroupShuffleSplit can split cleanly across engine runs without leakage.
    """
    if not os.path.exists(train_txt_path):
        raise FileNotFoundError(f"NASA C-MAPSS training file not found at '{train_txt_path}'.")

    col_names = ["machine_id", "cycle", "op_setting_1", "op_setting_2", "op_setting_3"] + [
        f"s{i}" for i in range(1, 22)
    ]
    train_raw = pd.read_csv(train_txt_path, sep=r"\s+", header=None, names=col_names)
    parts = [_map_cmapss_raw_to_schema(train_raw, final_rul_by_machine=None, id_offset=0)]

    if include_test and test_txt_path and os.path.exists(test_txt_path):
        test_raw = pd.read_csv(test_txt_path, sep=r"\s+", header=None, names=col_names)
        rul_map = None
        if rul_txt_path and os.path.exists(rul_txt_path):
            rul_vals = pd.read_csv(rul_txt_path, sep=r"\s+", header=None, names=["rul"])["rul"].tolist()
            engine_ids = sorted(test_raw["machine_id"].astype(int).unique())
            rul_map = {eid: int(rul_vals[i]) for i, eid in enumerate(engine_ids) if i < len(rul_vals)}
        parts.append(_map_cmapss_raw_to_schema(test_raw, final_rul_by_machine=rul_map, id_offset=100))

    return pd.concat(parts, ignore_index=True)
