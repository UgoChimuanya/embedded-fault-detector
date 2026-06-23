"""
app.py
Flask web application for the Embedded System Fault Detector.
Loads the trained model and serves a clean dashboard where engineers
can input live sensor readings and receive instant fault classifications.
"""

import os
import sys
import joblib
import numpy as np
from flask import Flask, render_template, request, jsonify

# ── Bootstrap: auto-train if model doesn't exist ──────────────────────────────
MODEL_PATH  = "models/fault_detector.pkl"
SCALER_PATH = "models/scaler.pkl"

if not os.path.exists(MODEL_PATH):
    sys.path.insert(0, "src")
    from train_model import train
    train()

clf    = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

FAULT_TYPES = {
    0: ("Normal Operation",  "✅", "#27AE60", "All systems operating within safe parameters."),
    1: ("Overvoltage Fault", "⚡", "#E74C3C", "Voltage exceeds safe threshold. Check power supply immediately."),
    2: ("Undervoltage Fault","🔋", "#E67E22", "Voltage below minimum. Check battery or power source."),
    3: ("Overheating Fault", "🌡️", "#C0392B", "Temperature critical. Shut down and inspect cooling systems."),
    4: ("Current Spike",     "⚠️", "#8E44AD", "Abnormal current detected. Inspect load and wiring."),
    5: ("Sensor Dropout",    "📡", "#2C3E50", "Sensor signal lost. Check wiring and sensor integrity."),
}

FEATURES = ["voltage_v", "current_a", "temperature_c", "vibration_hz", "signal_strength"]

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        values = [float(data[f]) for f in FEATURES]
        X = np.array(values).reshape(1, -1)
        X_scaled = scaler.transform(X)

        pred   = int(clf.predict(X_scaled)[0])
        probs  = clf.predict_proba(X_scaled)[0]
        conf   = float(probs[pred]) * 100

        fault  = FAULT_TYPES[pred]
        all_probs = {FAULT_TYPES[i][0]: round(float(p)*100, 1)
                     for i, p in enumerate(probs)}

        return jsonify({
            "status":      "ok",
            "fault_id":    pred,
            "fault_name":  fault[0],
            "icon":        fault[1],
            "color":       fault[2],
            "message":     fault[3],
            "confidence":  round(conf, 1),
            "all_probs":   all_probs,
        })

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400


@app.route("/presets")
def presets():
    """Return example sensor readings for each fault type."""
    presets = {
        "Normal":          {"voltage_v": 12.0, "current_a": 2.5, "temperature_c": 35.0, "vibration_hz": 50.0, "signal_strength": 0.85},
        "Overvoltage":     {"voltage_v": 16.8, "current_a": 3.3, "temperature_c": 43.0, "vibration_hz": 52.0, "signal_strength": 0.70},
        "Undervoltage":    {"voltage_v": 7.2,  "current_a": 1.7, "temperature_c": 29.0, "vibration_hz": 44.0, "signal_strength": 0.58},
        "Overheating":     {"voltage_v": 12.1, "current_a": 3.6, "temperature_c": 74.0, "vibration_hz": 56.0, "signal_strength": 0.74},
        "Current Spike":   {"voltage_v": 11.3, "current_a": 9.2, "temperature_c": 51.0, "vibration_hz": 63.0, "signal_strength": 0.62},
        "Sensor Dropout":  {"voltage_v": 0.0,  "current_a": 0.0, "temperature_c": 0.0,  "vibration_hz": 49.0, "signal_strength": 0.08},
    }
    return jsonify(presets)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
