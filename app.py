"""
Flask REST API + Interactive Dashboard — AI Option Pricing Emulator
====================================================================
Serves a premium dark-themed web dashboard with real-time option pricing.
"""

import os
import pickle
import time
import numpy as np
import torch
from flask import Flask, render_template, jsonify, request
from flask_cors import CORS

from black_scholes import black_scholes_call, black_scholes_put, greeks
from train_model import OptionPricingMLP, DEVICE, _add_features

BASE_DIR  = os.path.dirname(__file__)
MODEL_DIR = os.path.join(BASE_DIR, "models")

app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)

# ---------------------------------------------------------------------------
# Load model at startup
# ---------------------------------------------------------------------------
model = None
scaler = None
y_scaler = None


def load_model():
    global model, scaler, y_scaler
    model = OptionPricingMLP(n_inputs=7, n_outputs=2)
    model.load_state_dict(
        torch.load(os.path.join(MODEL_DIR, "best_model.pt"),
                   map_location=DEVICE, weights_only=True)
    )
    model.to(DEVICE)
    model.eval()

    with open(os.path.join(MODEL_DIR, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "y_scaler.pkl"), "rb") as f:
        y_scaler = pickle.load(f)

    print("  ✓ Model and scalers loaded")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    POST JSON with keys: S, K, T, sigma, r
    Returns: AI prices, BS prices, Greeks, speed comparison
    """
    data = request.get_json(force=True)

    S     = float(data["S"])
    K     = float(data["K"])
    T     = float(data["T"])
    sigma = float(data["sigma"])
    r     = float(data["r"])

    # --- Black-Scholes (timed) ---
    t0 = time.perf_counter()
    for _ in range(1000):  # average over 1000 runs for stable timing
        bs_call = float(black_scholes_call(S, K, T, sigma, r))
        bs_put  = float(black_scholes_put(S, K, T, sigma, r))
    bs_time = (time.perf_counter() - t0) / 1000 * 1e6  # μs

    g = greeks(S, K, T, sigma, r)

    # --- AI Prediction (timed) ---
    X_raw = np.array([[S, K, T, sigma, r]], dtype=np.float32)
    X_feat = _add_features(X_raw)
    X_scaled = scaler.transform(X_feat).astype(np.float32)
    X_tensor = torch.from_numpy(X_scaled).to(DEVICE)

    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(1000):
            preds_scaled = model(X_tensor)
    ai_time = (time.perf_counter() - t0) / 1000 * 1e6  # μs

    preds = y_scaler.inverse_transform(preds_scaled.cpu().numpy())
    ai_call = float(max(preds[0, 0], 0))
    ai_put  = float(max(preds[0, 1], 0))

    return jsonify({
        "ai": {"call": round(ai_call, 4), "put": round(ai_put, 4)},
        "bs": {"call": round(bs_call, 4), "put": round(bs_put, 4)},
        "greeks": {
            "delta": round(float(g["delta"]), 6),
            "gamma": round(float(g["gamma"]), 6),
            "theta": round(float(g["theta"]), 6),
            "vega":  round(float(g["vega"]),  6),
            "rho":   round(float(g["rho"]),   6),
        },
        "speed": {
            "bs_us":  round(bs_time, 2),
            "ai_us":  round(ai_time, 2),
            "speedup": round(bs_time / max(ai_time, 0.001), 1),
        },
        "errors": {
            "call_abs": round(abs(ai_call - bs_call), 6),
            "put_abs":  round(abs(ai_put - bs_put), 6),
            "call_pct": round(abs(ai_call - bs_call) / max(abs(bs_call), 1e-8) * 100, 4),
            "put_pct":  round(abs(ai_put - bs_put) / max(abs(bs_put), 1e-8) * 100, 4),
        },
    })


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    load_model()
    print("\n  🚀 Starting server at http://localhost:5050\n")
    app.run(host="0.0.0.0", port=5050, debug=False)
