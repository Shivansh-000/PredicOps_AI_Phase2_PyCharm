---
title: PredicOps AI
emoji: 🏭
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# PredicOps AI — Industrial Predictive Maintenance Platform

Real-time Industrial IoT Predictive Maintenance system combining sliding-window feature engineering, supervised failure classification (**Random Forest**, **XGBoost**, and **PyTorch LSTM**), trained **Remaining Useful Life (RUL)** regression, unsupervised **Isolation Forest** anomaly detection, **SQLite** telemetry history, **SMTP cooldown alerts**, and a **hardware-ready `POST /api/ingest` API**.

## Folder Structure
```text
PredicOps_AI_Phase2_PyCharm/
├── .idea/runConfigurations/        # Pre-configured PyCharm Run buttons
├── data/
│   ├── run_to_failure_telemetry.csv # Generated multi-run degradation dataset
│   └── predicops.db                 # SQLite database (auto-created on server start)
├── models/
│   ├── iso_forest.pkl               # Unsupervised anomaly detector
│   ├── rf_classifier.pkl            # Balanced Random Forest classifier
│   ├── xgb_classifier.pkl           # Imbalance-weighted XGBoost classifier
│   ├── lstm_classifier.pt           # PyTorch 2-layer temporal LSTM
│   ├── rul_regressor.pkl            # Trained RUL regression model (hours)
│   ├── feature_scaler.pkl           # StandardScaler fitted on training runs
│   ├── evaluation_metrics.json      # Saved benchmark metrics & confusion matrices
│   └── plots/                       # model_comparison.png & rul_actual_vs_predicted.png
├── scripts/
│   └── esp32_sensor_simulator.py    # Example external IoT device streaming script
├── src/
│   ├── features.py                  # Shared 28-feature rolling window calculator
│   ├── data_generator.py            # Run-to-failure simulator + NASA C-MAPSS loader
│   ├── data_source.py               # Decoupled Simulator vs. Hardware ingestion layer
│   ├── database.py                  # SQLite telemetry & alert storage
│   └── alerts.py                    # Cooldown alert engine + env-var SMTP email
├── templates/
│   └── index.html                   # 4-tab Tailwind + Chart.js dashboard
├── tests/
│   ├── test_features.py             # Unit tests for rolling features & LSTM tensors
│   └── test_api.py                  # Integration tests for Flask API & SQLite
├── train_pipeline.py                # Trains all models, saves plots & metrics
├── app.py                           # Flask web server & REST API
└── requirements.txt
```

## Setup & Run Instructions (Windows & PyCharm)
1. **Unzip** `PredicOps_AI_Phase2_PyCharm.zip` and open the folder in **PyCharm**.
2. Open the **PyCharm Terminal** (`Alt + F12`) and install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
   *(Tip: If PyTorch downloads slowly on Windows, install the lightweight CPU wheel first: `pip install torch --index-url https://download.pytorch.org/whl/cpu` and then `pip install -r requirements.txt`.)*
3. **Train & Evaluate All Models** (generates dataset, metrics, and evaluation plots):
   ```powershell
   python train_pipeline.py
   ```
4. **Start the Dashboard Server**:
   ```powershell
   python app.py
   ```
   Open `http://127.0.0.1:5000` in your browser.
5. **(Optional) Test Live Hardware Ingestion**:
   In a second terminal while `app.py` is running:
   ```powershell
   python scripts/esp32_sensor_simulator.py
   ```
6. **Run Automated Tests**:
   ```powershell
   pytest -v
   ```

## Optional: Email Alert Configuration (Environment Variables)
Credentials are never hard-coded. To enable real SMTP alerts when a machine enters `CRITICAL` status, set these environment variables before starting `app.py`:
```powershell
set ALERT_EMAIL_SENDER=your_email@gmail.com
set ALERT_EMAIL_PASSWORD=your_app_password
set ALERT_EMAIL_RECEIVER=supervisor@factory.com
```

## Optional: Using the Real NASA C-MAPSS Turbofan Dataset
1. Download `train_FD001.txt` manually from the NASA Open Data Portal or Kaggle (`NASA Turbofan Jet Engine Data Set`).
2. Place `train_FD001.txt` inside the `data/` folder.
3. Run `python train_pipeline.py` — it automatically detects `data/train_FD001.txt` and trains on the NASA benchmark.
