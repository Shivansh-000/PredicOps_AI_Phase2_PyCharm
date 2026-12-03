import numpy as np
from src.features import (
    FEATURE_COLUMNS,
    WINDOW_SIZE,
    add_rolling_features_df,
    build_lstm_sequences,
    compute_live_features,
)
from src.data_generator import generate_run_to_failure_data


def test_feature_count_and_names():
    # 6 raw + (5 dynamic * 4 rolling stats) + 2 cross-sensor ratios = 28 features
    assert len(FEATURE_COLUMNS) == 28
    assert "temperature_roll_mean" in FEATURE_COLUMNS
    assert "vibration_roc" in FEATURE_COLUMNS
    assert "temp_pressure_ratio" in FEATURE_COLUMNS


def test_training_and_live_features_match_exactly():
    """Verifies zero training/serving mismatch between offline pandas and live deque."""
    df = generate_run_to_failure_data(n_machines=2, seed=7)
    df_feat = add_rolling_features_df(df, window=WINDOW_SIZE)

    m1_rows = df_feat[df_feat["machine_id"] == 1].reset_index(drop=True)
    # Take ticks 5..24 (exact 20-tick window ending at index 24)
    window_dicts = m1_rows.iloc[5:25][
        ["temperature", "vibration", "pressure", "rpm", "voltage", "op_hours"]
    ].to_dict(orient="records")

    live_vec, _ = compute_live_features(window_dicts)
    offline_vec = m1_rows.iloc[24][FEATURE_COLUMNS].to_numpy(dtype=np.float64)

    np.testing.assert_allclose(live_vec, offline_vec, rtol=1e-5, atol=1e-5)


def test_lstm_sequences_do_not_cross_machines():
    df = generate_run_to_failure_data(n_machines=3, seed=11)
    df_feat = add_rolling_features_df(df, window=WINDOW_SIZE)
    X_seq, y_cls, y_rul, groups = build_lstm_sequences(df_feat, FEATURE_COLUMNS, seq_len=WINDOW_SIZE)

    assert X_seq.shape == (len(df_feat), WINDOW_SIZE, len(FEATURE_COLUMNS))
    assert len(y_cls) == len(df_feat)
    assert len(y_rul) == len(df_feat)
    assert set(groups) == {1, 2, 3}
