import numpy as np
import pandas as pd

RAW_SENSORS = ["temperature", "vibration", "pressure", "rpm", "voltage", "op_hours"]
WINDOW_SIZE = 20
DYNAMIC_SENSORS = ["temperature", "vibration", "pressure", "rpm", "voltage"]


def get_feature_columns():
    """Returns the exact ordered list of 28 engineered features used across all models."""
    cols = list(RAW_SENSORS)
    for sensor in DYNAMIC_SENSORS:
        cols.extend([
            f"{sensor}_roll_mean",
            f"{sensor}_roll_std",
            f"{sensor}_roll_max",
            f"{sensor}_roc",
        ])
    cols.extend(["temp_pressure_ratio", "vib_rpm_ratio"])
    return cols


FEATURE_COLUMNS = get_feature_columns()


def add_rolling_features_df(df, window=WINDOW_SIZE):
    """
    Computes sliding-window rolling features per machine_id on an offline DataFrame.
    Guarantees zero leakage across different machine runs.
    """
    df = df.copy()
    grouped = df.groupby("machine_id", sort=False)

    for sensor in DYNAMIC_SENSORS:
        df[f"{sensor}_roll_mean"] = grouped[sensor].transform(
            lambda s: s.rolling(window=window, min_periods=1).mean()
        )
        df[f"{sensor}_roll_std"] = (
            grouped[sensor]
            .transform(lambda s: s.rolling(window=window, min_periods=1).std())
            .fillna(0.0)
        )
        df[f"{sensor}_roll_max"] = grouped[sensor].transform(
            lambda s: s.rolling(window=window, min_periods=1).max()
        )
        df[f"{sensor}_roc"] = (
            grouped[sensor]
            .transform(lambda s: s.diff())
            .fillna(0.0)
        )

    df["temp_pressure_ratio"] = df["temperature"] / np.maximum(df["pressure"], 1e-5)
    df["vib_rpm_ratio"] = (df["vibration"] * 1000.0) / np.maximum(df["rpm"], 1.0)
    return df


def compute_live_features(buffer_records):
    """
    Computes the exact same 28-element feature vector from a live deque/list of dicts.
    Matches add_rolling_features_df() to floating-point precision so there is no
    training/serving skew.
    """
    if not buffer_records:
        raise ValueError("Sensor buffer cannot be empty.")

    latest = buffer_records[-1]
    feat_dict = {sensor: float(latest[sensor]) for sensor in RAW_SENSORS}

    for sensor in DYNAMIC_SENSORS:
        vals = np.array([float(r[sensor]) for r in buffer_records], dtype=np.float64)
        feat_dict[f"{sensor}_roll_mean"] = float(np.mean(vals))
        feat_dict[f"{sensor}_roll_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        feat_dict[f"{sensor}_roll_max"] = float(np.max(vals))
        feat_dict[f"{sensor}_roc"] = float(vals[-1] - vals[-2]) if len(vals) > 1 else 0.0

    feat_dict["temp_pressure_ratio"] = feat_dict["temperature"] / max(feat_dict["pressure"], 1e-5)
    feat_dict["vib_rpm_ratio"] = (feat_dict["vibration"] * 1000.0) / max(feat_dict["rpm"], 1.0)

    vector = np.array([feat_dict[col] for col in FEATURE_COLUMNS], dtype=np.float64)
    return vector, feat_dict


def build_lstm_sequences(df, feature_cols, seq_len=WINDOW_SIZE):
    """
    Builds 3D temporal tensors of shape (num_samples, seq_len, num_features)
    strictly within each machine_id run. Left-pads early cycles with the first
    observation of that run so every row gets a valid sequence.
    """
    X_seqs = []
    y_class = []
    y_rul = []
    groups = []

    for m_id, group in df.groupby("machine_id", sort=False):
        vals = group[feature_cols].to_numpy(dtype=np.float32)
        labels = group["failure_soon"].to_numpy(dtype=np.float32)
        ruls = group["rul"].to_numpy(dtype=np.float32)

        for idx in range(len(group)):
            start = max(0, idx - seq_len + 1)
            window_slice = vals[start : idx + 1]
            if len(window_slice) < seq_len:
                pad = np.repeat(window_slice[0:1], seq_len - len(window_slice), axis=0)
                window_slice = np.vstack([pad, window_slice])
            X_seqs.append(window_slice)
            y_class.append(labels[idx])
            y_rul.append(ruls[idx])
            groups.append(m_id)

    return (
        np.asarray(X_seqs, dtype=np.float32),
        np.asarray(y_class, dtype=np.float32),
        np.asarray(y_rul, dtype=np.float32),
        np.asarray(groups),
    )
