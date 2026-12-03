import json
import os
import joblib
import matplotlib
matplotlib.use("Agg")  # Headless rendering for Windows/PyCharm stability
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import (
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
    HistGradientBoostingClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

from src.data_generator import generate_run_to_failure_data, load_nasa_cmapss_fd001
from src.features import (
    FEATURE_COLUMNS,
    WINDOW_SIZE,
    add_rolling_features_df,
    build_lstm_sequences,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_CSV = os.path.join(BASE_DIR, "data", "run_to_failure_telemetry.csv")
NASA_TXT = os.path.join(BASE_DIR, "data", "train_FD001.txt")
NASA_TEST_TXT = os.path.join(BASE_DIR, "data", "test_FD001.txt")
NASA_RUL_TXT = os.path.join(BASE_DIR, "data", "RUL_FD001.txt")
MODELS_DIR = os.path.join(BASE_DIR, "models")
PLOTS_DIR = os.path.join(MODELS_DIR, "plots")


class FailureLSTM(nn.Module):
    """Lightweight 2-layer PyTorch LSTM for temporal failure classification."""

    def __init__(self, input_dim, hidden_dim=48, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 24),
            nn.ReLU(),
            nn.Linear(24, 1),
        )

    def forward(self, x):
        # x shape: (batch, seq_len, input_dim)
        out, _ = self.lstm(x)
        last_hidden = out[:, -1, :]
        return self.head(last_hidden).squeeze(-1)


def train_pytorch_lstm(X_train_seq, y_train_seq, X_test_seq, pos_weight_val, epochs=14, batch_size=128):
    """Trains the LSTM classifier on CPU with class-imbalance pos_weight."""
    torch.manual_seed(42)
    device = torch.device("cpu")

    model = FailureLSTM(input_dim=X_train_seq.shape[2], hidden_dim=48, num_layers=2).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    train_ds = TensorDataset(
        torch.tensor(X_train_seq, dtype=torch.float32),
        torch.tensor(y_train_seq, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model.train()
    for epoch in range(epochs):
        for bx, by in train_loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        test_logits = model(torch.tensor(X_test_seq, dtype=torch.float32))
        probs = torch.sigmoid(test_logits).numpy()

    return model, probs


def evaluate_classifier(name, y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred).tolist()
    return {
        "model": name,
        "accuracy": round(float(accuracy_score(y_true, y_pred)) * 100, 2),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)) * 100, 2),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)) * 100, 2),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)) * 100, 2),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)) * 100, 2),
        "confusion_matrix": cm,
    }


def evaluate_isolation_forest(iso_forest, scaler, X_test_healthy):
    """
    Evaluates Isolation Forest by combining unseen healthy test points (label=0)
    with injected synthetic industrial anomalies (label=1: thermal runaway,
    severe bearing shock, and voltage brownout).
    """
    rng = np.random.default_rng(99)
    n_clean = min(400, len(X_test_healthy))
    clean_sample = X_test_healthy.iloc[:n_clean].copy()

    n_anom = 120
    anom_sample = X_test_healthy.iloc[:n_anom].copy()
    # Inject out-of-distribution sensor faults
    anom_sample["temperature"] += rng.uniform(22.0, 38.0, size=n_anom)
    anom_sample["vibration"] += rng.uniform(0.75, 1.50, size=n_anom)
    anom_sample["voltage"] -= rng.uniform(14.0, 26.0, size=n_anom)
    anom_sample["temperature_roll_mean"] += 18.0
    anom_sample["vibration_roll_mean"] += 0.65
    anom_sample["vibration_roll_max"] += 0.90
    anom_sample["temp_pressure_ratio"] = anom_sample["temperature"] / np.maximum(anom_sample["pressure"], 1e-5)
    anom_sample["vib_rpm_ratio"] = (anom_sample["vibration"] * 1000.0) / np.maximum(anom_sample["rpm"], 1.0)

    eval_df = pd.concat([clean_sample, anom_sample], ignore_index=True)
    y_true = np.array([0] * n_clean + [1] * n_anom)

    X_scaled = scaler.transform(eval_df[FEATURE_COLUMNS])
    raw_preds = iso_forest.predict(X_scaled)  # -1 = anomaly, +1 = normal
    y_pred = (raw_preds == -1).astype(int)

    return {
        "clean_samples": int(n_clean),
        "injected_anomalies": int(n_anom),
        "accuracy": round(float(accuracy_score(y_true, y_pred)) * 100, 2),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)) * 100, 2),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)) * 100, 2),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)) * 100, 2),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def save_evaluation_plots(clf_results, y_rul_test, y_rul_pred, mae, rmse):
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # 1. Classifier Comparison Bar Chart
    models = [r["model"] for r in clf_results]
    metrics = ["accuracy", "precision", "recall", "f1_score"]
    labels = ["Accuracy (%)", "Precision (%)", "Recall (%)", "F1-Score (%)"]

    x = np.arange(len(models))
    width = 0.18
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=140)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")

    colors = ["#3b82f6", "#10b981", "#f59e0b", "#a855f7"]
    for idx, (m_key, m_label, color) in enumerate(zip(metrics, labels, colors)):
        vals = [r[m_key] for r in clf_results]
        bars = ax.bar(x + (idx - 1.5) * width, vals, width, label=m_label, color=color)
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.8,
                f"{b.get_height():.1f}",
                ha="center",
                va="bottom",
                color="#e2e8f0",
                fontsize=7.5,
            )

    ax.set_title("Failure Prediction Model Comparison (Group Split by Machine Run)", color="white", fontsize=11, pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(models, color="#e2e8f0", fontsize=10)
    ax.set_ylim(0, 108)
    ax.tick_params(axis="y", colors="#94a3b8")
    ax.grid(axis="y", linestyle="--", alpha=0.25, color="#94a3b8")
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="white", fontsize=8.5, loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "model_comparison.png"))
    plt.close(fig)

    # 2. Predicted vs Actual RUL Scatter Plot
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=140)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")

    sample_idx = np.linspace(0, len(y_rul_test) - 1, min(800, len(y_rul_test)), dtype=int)
    ax.scatter(
        y_rul_test[sample_idx],
        y_rul_pred[sample_idx],
        alpha=0.45,
        s=16,
        color="#38bdf8",
        label="Test Machine Cycles",
    )
    max_val = float(max(y_rul_test.max(), y_rul_pred.max()))
    ax.plot([0, max_val], [0, max_val], "--", color="#f43f5e", linewidth=1.8, label="Ideal Prediction (y = x)")
    ax.set_title(
        f"Trained RUL Regressor: Actual vs. Predicted (MAE = {mae:.2f} hrs, RMSE = {rmse:.2f} hrs)",
        color="white",
        fontsize=10.5,
        pad=12,
    )
    ax.set_xlabel("Actual Remaining Useful Life (Hours)", color="#cbd5e1", fontsize=9.5)
    ax.set_ylabel("Predicted Remaining Useful Life (Hours)", color="#cbd5e1", fontsize=9.5)
    ax.tick_params(colors="#94a3b8")
    ax.grid(True, linestyle="--", alpha=0.25, color="#94a3b8")
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="white", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "rul_actual_vs_predicted.png"))
    plt.close(fig)


def run_training_pipeline():
    os.makedirs(MODELS_DIR, exist_ok=True)

    # Use manual NASA C-MAPSS file if placed in data/train_FD001.txt, otherwise generate run-to-failure CSV
    if os.path.exists(NASA_TXT):
        print(f"Loading manual NASA C-MAPSS dataset from {NASA_TXT}...")
        raw_df = load_nasa_cmapss_fd001(NASA_TXT, test_txt_path=NASA_TEST_TXT, rul_txt_path=NASA_RUL_TXT, include_test=True)
        dataset_source = "NASA C-MAPSS FD001 (Manual Benchmark)"
    else:
        print("Generating realistic multi-run degradation dataset (120 machines)...")
        raw_df = generate_run_to_failure_data(n_machines=120, output_csv_path=DATA_CSV, seed=42)
        dataset_source = "Synthetic Run-to-Failure Multi-Mode Dataset (120 Machine Lifecycles)"

    print("Computing 28 sliding-window engineered features per machine run...")
    feat_df = add_rolling_features_df(raw_df, window=WINDOW_SIZE)

    # STRICT GROUP SPLIT BY MACHINE_ID (prevents temporal data leakage across rows of the same machine)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(gss.split(feat_df, feat_df["failure_soon"], groups=feat_df["machine_id"]))

    train_df = feat_df.iloc[train_idx].reset_index(drop=True)
    test_df = feat_df.iloc[test_idx].reset_index(drop=True)

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["failure_soon"].to_numpy()
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["failure_soon"].to_numpy()

    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    imbalance_ratio = n_neg / max(n_pos, 1)
    print(f"Train runs: {train_df['machine_id'].nunique()} | Test runs: {test_df['machine_id'].nunique()}")
    print(f"Minority class ratio (failure_soon=1): {y_train.mean()*100:.2f}% (pos_weight={imbalance_ratio:.2f})")

    # Fit scaler on training runs only
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    joblib.dump(scaler, os.path.join(MODELS_DIR, "feature_scaler.pkl"))

    # 1. Random Forest Classifier (balanced class weights)
    print("Training Random Forest Classifier...")
    rf_clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=8,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf_clf.fit(X_train, y_train)
    joblib.dump(rf_clf, os.path.join(MODELS_DIR, "rf_classifier.pkl"))
    rf_probs = rf_clf.predict_proba(X_test)[:, 1]
    rf_metrics = evaluate_classifier("Random Forest", y_test, rf_probs)

    # 2. XGBoost Classifier (scale_pos_weight for class imbalance)
    if HAS_XGBOOST:
        print("Training XGBoost Classifier...")
        xgb_clf = XGBClassifier(
            n_estimators=160,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=imbalance_ratio,
            eval_metric="logloss",
            random_state=42,
        )
        xgb_label = "XGBoost"
    else:
        print("XGBoost not installed yet — training HistGradientBoosting fallback...")
        xgb_clf = HistGradientBoostingClassifier(max_depth=5, learning_rate=0.06, random_state=42)
        xgb_label = "Gradient Boosting (XGB Fallback)"

    xgb_clf.fit(X_train, y_train)
    joblib.dump(xgb_clf, os.path.join(MODELS_DIR, "xgb_classifier.pkl"))
    xgb_probs = xgb_clf.predict_proba(X_test)[:, 1]
    xgb_metrics = evaluate_classifier(xgb_label, y_test, xgb_probs)

    # 3. PyTorch LSTM Temporal Classifier
    print("Building 20-step 3D sequences & training PyTorch LSTM...")
    scaled_full = feat_df.copy()
    scaled_full[FEATURE_COLUMNS] = scaler.transform(feat_df[FEATURE_COLUMNS])
    train_scaled_df = scaled_full.iloc[train_idx].reset_index(drop=True)
    test_scaled_df = scaled_full.iloc[test_idx].reset_index(drop=True)

    X_train_seq, y_train_seq, _, _ = build_lstm_sequences(train_scaled_df, FEATURE_COLUMNS, seq_len=WINDOW_SIZE)
    X_test_seq, y_test_seq, _, _ = build_lstm_sequences(test_scaled_df, FEATURE_COLUMNS, seq_len=WINDOW_SIZE)

    lstm_model, lstm_probs = train_pytorch_lstm(
        X_train_seq, y_train_seq, X_test_seq, pos_weight_val=imbalance_ratio, epochs=14
    )
    torch.save(
        {
            "state_dict": lstm_model.state_dict(),
            "input_dim": len(FEATURE_COLUMNS),
            "hidden_dim": 48,
            "num_layers": 2,
        },
        os.path.join(MODELS_DIR, "lstm_classifier.pt"),
    )
    lstm_metrics = evaluate_classifier("PyTorch LSTM", y_test_seq, lstm_probs)

    clf_results = [rf_metrics, xgb_metrics, lstm_metrics]

    # 4. Trained RUL Regressor (Random Forest Regressor on 28 engineered features)
    print("Training Remaining Useful Life (RUL) Regressor...")
    y_rul_train = train_df["rul"].to_numpy()
    y_rul_test = test_df["rul"].to_numpy()

    rul_reg = RandomForestRegressor(
        n_estimators=150,
        max_depth=10,
        min_samples_leaf=4,
        random_state=42,
        n_jobs=-1,
    )
    rul_reg.fit(X_train, y_rul_train)
    joblib.dump(rul_reg, os.path.join(MODELS_DIR, "rul_regressor.pkl"))
    y_rul_pred = np.maximum(0.0, rul_reg.predict(X_test))

    rul_mae = round(float(mean_absolute_error(y_rul_test, y_rul_pred)), 2)
    rul_rmse = round(float(np.sqrt(mean_squared_error(y_rul_test, y_rul_pred))), 2)

    # 5. Unsupervised Isolation Forest (trained on healthy baseline cycles where RUL > 48h)
    print("Training & evaluating Isolation Forest on healthy baseline + injected anomalies...")
    healthy_train_mask = train_df["rul"] > 48
    X_healthy_train_scaled = scaler.transform(train_df.loc[healthy_train_mask, FEATURE_COLUMNS])
    iso_forest = IsolationForest(n_estimators=150, contamination=0.05, random_state=42)
    iso_forest.fit(X_healthy_train_scaled)
    joblib.dump(iso_forest, os.path.join(MODELS_DIR, "iso_forest.pkl"))

    healthy_test_df = test_df[test_df["rul"] > 48].reset_index(drop=True)
    iso_metrics = evaluate_isolation_forest(iso_forest, scaler, healthy_test_df)

    # Save charts
    save_evaluation_plots(clf_results, y_rul_test, y_rul_pred, rul_mae, rul_rmse)

    # Top 8 most important features from Random Forest
    importances = sorted(
        zip(FEATURE_COLUMNS, rf_clf.feature_importances_),
        key=lambda x: x[1],
        reverse=True,
    )[:8]

    summary = {
        "dataset_source": dataset_source,
        "total_rows": int(len(feat_df)),
        "total_machines": int(feat_df["machine_id"].nunique()),
        "train_machines": int(train_df["machine_id"].nunique()),
        "test_machines": int(test_df["machine_id"].nunique()),
        "num_features": len(FEATURE_COLUMNS),
        "positive_class_pct": round(float(feat_df["failure_soon"].mean() * 100), 2),
        "classifiers": clf_results,
        "rul_regression": {
            "model": "Random Forest Regressor",
            "mae_hours": rul_mae,
            "rmse_hours": rul_rmse,
        },
        "isolation_forest": iso_metrics,
        "top_features": [
            {"feature": f, "importance_pct": round(float(imp) * 100, 2)}
            for f, imp in importances
        ],
    }

    metrics_path = os.path.join(MODELS_DIR, "evaluation_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n================ MODEL EVALUATION SUMMARY ================")
    for r in clf_results:
        print(
            f"{r['model']:16s} | Acc: {r['accuracy']:5.2f}% | Prec: {r['precision']:5.2f}% | "
            f"Rec: {r['recall']:5.2f}% | F1: {r['f1_score']:5.2f}% | AUC: {r['roc_auc']:5.2f}%"
        )
    print(f"RUL Regressor    | MAE: {rul_mae:.2f} hrs | RMSE: {rul_rmse:.2f} hrs")
    print(
        f"Isolation Forest | Injected Anomaly Recall: {iso_metrics['recall']:.2f}% | "
        f"Precision: {iso_metrics['precision']:.2f}% | F1: {iso_metrics['f1_score']:.2f}%"
    )
    print(f"Saved all models, metrics & plots to: {MODELS_DIR}")
    return summary


if __name__ == "__main__":
    run_training_pipeline()
