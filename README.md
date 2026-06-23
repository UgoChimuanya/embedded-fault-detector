# 🔧 Embedded System Fault Detector

> **AI-powered fault classification for embedded hardware systems using real-time sensor data**

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-orange?style=flat-square)
![Flask](https://img.shields.io/badge/Flask-3.0-black?style=flat-square&logo=flask)
![Accuracy](https://img.shields.io/badge/Model%20Accuracy-97%25+-brightgreen?style=flat-square)

---

## 📌 Project Overview

This project builds a **machine learning pipeline** that classifies faults in embedded systems — such as drone power controllers, IoT sensors, and industrial controllers — using five sensor channels:

| Sensor | Unit | Description |
|--------|------|-------------|
| Voltage | V | System supply voltage |
| Current | A | Operating current draw |
| Temperature | °C | Component thermal reading |
| Vibration | Hz | Mechanical vibration frequency |
| Signal Strength | 0–1 | Wireless/sensor signal quality |

The model classifies readings into **6 system states**:

| Class | Fault Type | Description |
|-------|-----------|-------------|
| 0 | ✅ Normal | All parameters within safe range |
| 1 | ⚡ Overvoltage | Voltage exceeds safe threshold |
| 2 | 🔋 Undervoltage | Voltage below minimum operating level |
| 3 | 🌡️ Overheating | Temperature exceeds thermal limit |
| 4 | ⚠️ Current Spike | Abnormal current surge detected |
| 5 | 📡 Sensor Dropout | Sensor signal lost or corrupted |

---

## 🚀 Motivation

During my undergraduate project building an **Arduino-controlled automatic voltmeter**, I realized that detecting *what kind* of fault has occurred — not just that a reading is abnormal — is far more valuable for embedded systems engineers. This project extends that hardware experience with a full ML classification pipeline and a web dashboard for real-time use.

This system mirrors the kind of predictive maintenance logic used in:
- Drone flight controller health monitoring
- Solar/battery power system protection
- Industrial IoT device management

---

## 🏗️ Architecture

```
sensor_readings (CSV / live input)
        │
        ▼
  StandardScaler (normalization)
        │
        ▼
  RandomForestClassifier (200 trees, depth 12)
        │
        ▼
  Fault Class + Confidence + Probability Breakdown
        │
        ▼
  Flask Web Dashboard (real-time UI)
```

---

## 📁 Project Structure

```
project1-fault-detector/
├── app.py                          # Flask web application
├── requirements.txt
├── src/
│   ├── generate_data.py            # Sensor data simulation
│   └── train_model.py              # Model training + evaluation
├── models/
│   ├── fault_detector.pkl          # Trained classifier
│   ├── scaler.pkl                  # Feature scaler
│   └── performance.png             # Confusion matrix + feature importance
├── data/
│   └── sensor_readings.csv         # Generated dataset (1,550 samples)
├── templates/
│   └── index.html                  # Web dashboard
└── notebooks/
    └── fault_detector_colab.ipynb  # Full walkthrough for Google Colab
```

---

## ⚙️ Setup & Run

### Local

```bash
git clone https://github.com/chimuanya-ugochukwu/embedded-fault-detector
cd embedded-fault-detector

pip install -r requirements.txt

# Train the model
cd src && python train_model.py && cd ..

# Launch the web app
python app.py
# → Open http://localhost:5000
```

### Google Colab

Open `notebooks/fault_detector_colab.ipynb` directly in Google Colab — no setup needed.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chimuanya-ugochukwu/embedded-fault-detector/blob/main/notebooks/fault_detector_colab.ipynb)

---

## 📊 Model Performance

| Metric | Score |
|--------|-------|
| Test Accuracy | ~97% |
| Cross-Validation (5-fold) | ~96% ± 1% |
| Training samples | 1,240 |
| Test samples | 310 |

The model performs especially well on **Sensor Dropout** (near 100%) and **Overheating** due to their distinctive sensor signatures. **Overvoltage** and **Current Spike** occasionally overlap in edge cases — an expected engineering trade-off.

---

## 🧠 What I Learned

- How sensor data from embedded systems translates to ML feature spaces
- The importance of `StandardScaler` when features have very different units (Volts vs °C vs Hz)
- Random Forest's advantage over single decision trees for noisy hardware data
- Building a full end-to-end pipeline: data → model → REST API → web UI

---

## 👤 Author

**Ugochukwu Chimuanya Chigozirim**  
B.Eng. Electronic & Computer Engineering (in view)  
University of Nigeria, Nsukka  
[LinkedIn](https://www.linkedin.com/in/chimuanya-ugochukwu-737a742b7) · chimuanyaugochukwu750@gmail.com
