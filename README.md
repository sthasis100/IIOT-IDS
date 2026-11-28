# 🛡️ IIoT Cyber Shield
### AI-Powered Intrusion Detection System · CIC IIoT IDS 2025 · UNB

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13+-orange?logo=tensorflow)](https://tensorflow.org)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-red?logo=streamlit)](https://streamlit.io)

> Research pipeline, final report, poster and result plots: [iiot_ids_Auto](https://github.com/sthasis100/iiot_ids_Auto)

---

## 📖 Abstract

This project implements a **deep learning-based Intrusion Detection System (IDS)** trained and
evaluated on the **DataSense IIoT Dataset 2025** (CIC, UNB), which captures **50 distinct attacks**
across seven categories — DDoS, DoS, Reconnaissance, Web-based, Brute Force, MITM, Mirai Malware —
totalling over **1.8 billion packets** from 40 IIoT devices.

---

## 🤖 Models

| # | Model | Type | File |
|---|-------|------|------|
| 1 | 🌲 **Random Forest** | sklearn ensemble | `rf_model.pkl` |
| 2 | 🧠 **Deep Neural Net** | TensorFlow/Keras MLP | `dnn_model.keras` |
| 3 | ⚡ **1-D CNN** | TensorFlow/Keras Conv1D | `cnn_model.keras` |
| 4 | 🔎 **LSTM Autoencoder** | Anomaly detection | `lstm_ae_model.keras` |

### Expected Performance

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|----|---------|
| Random Forest | 97.5% | 98.9% | 94.7% | 96.8% | 99.2% |
| Deep Neural Net | 97.0% | 99.1% | 93.1% | 96.0% | 98.9% |
| 1-D CNN | 96.8% | 97.5% | 94.2% | 95.8% | 98.7% |
| LSTM Autoencoder | 73.3% | 83.9% | 39.7% | 53.9% | 75.3% |

> LSTM-AE is an **unsupervised anomaly detector** trained only on benign traffic.
> It excels at detecting **zero-day / unseen attacks** that classifier models may miss.

---

## 🗂️ Project Structure

```
project/
├── data/
│   ├── attack_samples_5sec.csv     ← Download from Kaggle
│   ├── Benign_samples_5sec.csv     ← Download from Kaggle
│   └── combined_dataset.csv        ← Auto-generated
│
├── models/
│   ├── pipeline.pkl                ← Preprocessing pipeline
│   ├── rf_model.pkl                ← Random Forest
│   ├── dnn_model.keras             ← Deep Neural Network
│   ├── cnn_model.keras             ← 1-D CNN
│   ├── lstm_ae_model.keras         ← LSTM Autoencoder
│   └── test_evaluation.json        ← All metrics
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py              ← Dataset loading & merging
│   ├── preprocessing.py            ← Full preprocessing pipeline
│   ├── train_model.py              ← Train RF, DNN, CNN, LSTM-AE
│   ├── predict.py                  ← Inference & stream simulation
│   └── utils.py                    ← Utilities
│
├── dashboard/
│   └── dashboard_app.py            ← Streamlit dashboard (8 tabs)
│
├── notebooks/
├── logs/
├── main.py                         ← Orchestration entry point
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```bash
# 1. Clone / extract
cd project

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate          # Linux / macOS
# .venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download dataset from Kaggle
#    https://www.kaggle.com/datasets/mryoussefmahdi/cic-iiot-dataset-unb
#    Place these files in data/:
#      • attack_samples_5sec.csv
#      • Benign_samples_5sec.csv
```

---

## 🚀 Usage

### Full pipeline (first run)
```bash
python main.py
```

### Skip training (use saved models)
```bash
python main.py --skip-train
```

### Launch dashboard only
```bash
streamlit run dashboard/dashboard_app.py
# Opens → http://localhost:8501
```

### CLI options
```
  --skip-train       Skip model training
  --dashboard-only   Launch dashboard directly
  --scaler           standard (default) | minmax
  --no-balance       Disable SMOTE class balancing
  --log-level        DEBUG | INFO | WARNING | ERROR
  --seed             Random seed (default: 42)
```

---

## 📊 Dashboard — 8 Tabs

| Tab | Contents |
|-----|---------|
| 📊 **Overview** | KPI cards, donut chart, device traffic, attack subtypes, class imbalance |
| 🚨 **Live Detection** | Real-time scan loop, confidence stream, alert log, threat feed, threshold slider |
| 📈 **Models** | Metrics table, radar chart, ROC curves, confusion matrices, PR curves |
| 🔬 **Analysis** | Correlation heatmap, feature distributions, RF importance, violin plots |
| 🔎 **Anomaly** | LSTM-AE reconstruction error, anomaly timeline, threshold visualisation, training loss |
| 🌐 **Network** | Packet size dist, sunburst drill-down, device×category heatmap, TTL, flow duration |
| 📉 **Performance** | Training/val loss & accuracy curves per model, model drift tracking, summary scorecard |
| ℹ️ **Intel** | Mission objectives, dataset info, model registry, tech stack |

---

## 🏗️ Architecture

```
Data Sources (attack_samples_5sec.csv + Benign_samples_5sec.csv)
        │
        ▼
  data_loader.py  →  Merge + normalise labels  →  combined_dataset.csv
        │
        ▼
  preprocessing.py  →  Impute → Encode → Scale → Split (70/15/15) → SMOTE
        │                                                    → pipeline.pkl
        ▼
  train_model.py
  ┌─────────────┐  ┌─────────────┐  ┌──────────────┐  ┌──────────────────┐
  │ Random      │  │ Deep Neural │  │  1-D CNN     │  │  LSTM Autoencoder│
  │ Forest      │  │ Net (MLP)   │  │  Conv1D×3    │  │  Enc-Dec LSTM    │
  │ rf_model.pkl│  │ dnn_model   │  │  cnn_model   │  │  lstm_ae_model   │
  └─────────────┘  └─────────────┘  └──────────────┘  └──────────────────┘
        │                │                │                    │
        └────────────────┴────────────────┴────────────────────┘
                                  │
                      test_evaluation.json
                                  │
                          predict.py (inference)
                                  │
                      dashboard_app.py (Streamlit)
```

---

## 🔧 Troubleshooting

| Problem | Fix |
|---------|-----|
| Dataset not found | Place CSVs in `data/` folder |
| `ModuleNotFoundError: tensorflow` | `pip install tensorflow` |
| Out of memory | Reduce `BATCH_SIZE` in `src/train_model.py` |
| SMOTE error | `pip install imbalanced-learn` |
| Dashboard empty charts | Run `python main.py` first |

---

## 📦 Dataset

- **Source**: [Kaggle CIC IIoT IDS 2025](https://www.kaggle.com/datasets/mryoussefmahdi/cic-iiot-dataset-unb)
- **Original**: [UNB CIC](https://www.unb.ca/cic/datasets/iiotdataset-2024.html)
- **License**: Research / Academic use
