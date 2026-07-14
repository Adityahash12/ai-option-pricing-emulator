"""
Model Evaluation — AI Option Pricing Emulator
===============================================
Loads the trained model, evaluates on fresh data, benchmarks speed,
computes feature importance, and prints a comprehensive results table.
"""

import os
import time
import pickle
import numpy as np
import pandas as pd
import torch
import json

from black_scholes import black_scholes_call, black_scholes_put
from train_model import OptionPricingMLP, INPUT_COLS, OUTPUT_COLS, DEVICE, _add_features, RAW_INPUT_COLS

BASE_DIR  = os.path.dirname(__file__)
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR  = os.path.join(BASE_DIR, "data")


# ---------------------------------------------------------------------------
# Load model and scaler
# ---------------------------------------------------------------------------

def load_trained_model():
    """Load the best checkpoint and the fitted scalers."""
    model = OptionPricingMLP(n_inputs=7, n_outputs=2)
    model.load_state_dict(
        torch.load(os.path.join(MODEL_DIR, "best_model.pt"), map_location=DEVICE, weights_only=True)
    )
    model.to(DEVICE)
    model.eval()

    with open(os.path.join(MODEL_DIR, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "y_scaler.pkl"), "rb") as f:
        y_scaler = pickle.load(f)

    return model, scaler, y_scaler


def _predict(model, scaler, y_scaler, X_raw):
    """Run prediction pipeline: feature engineering → scale → model → inverse scale → clamp."""
    X_feat = _add_features(X_raw)
    X_scaled = scaler.transform(X_feat).astype(np.float32)
    X_tensor = torch.from_numpy(X_scaled).to(DEVICE)
    with torch.no_grad():
        preds_scaled = model(X_tensor).cpu().numpy()
    preds = y_scaler.inverse_transform(preds_scaled)
    preds = np.clip(preds, 0, None)  # option prices ≥ 0
    return preds


# ---------------------------------------------------------------------------
# Fresh evaluation samples
# ---------------------------------------------------------------------------

def generate_fresh_samples(n: int = 5000, seed: int = 999):
    """Generate n fresh, unseen samples for evaluation."""
    rng = np.random.default_rng(seed)

    S     = rng.uniform(50,   200,  n)
    K     = rng.uniform(50,   200,  n)
    T     = rng.uniform(0.1,  3.0,  n)
    sigma = rng.uniform(0.1,  0.6,  n)
    r     = rng.uniform(0.01, 0.08, n)

    call_true = black_scholes_call(S, K, T, sigma, r)
    put_true  = black_scholes_put(S, K, T, sigma, r)

    df = pd.DataFrame({
        "S": S, "K": K, "T": T, "sigma": sigma, "r": r,
        "call_price": call_true, "put_price": put_true,
    })
    return df


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(y_true, y_pred, label=""):
    """Compute MSE, MAE, R², and MAPE."""
    errors = y_true - y_pred
    mse  = np.mean(errors ** 2)
    mae  = np.mean(np.abs(errors))
    ss_res = np.sum(errors ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2   = 1.0 - ss_res / ss_tot

    # MAPE: exclude near-zero prices (< $1) where % error is meaningless
    mask = np.abs(y_true) > 1.0
    mape = np.mean(np.abs(errors[mask] / y_true[mask])) * 100.0

    metrics = {"MSE": mse, "MAE": mae, "R²": r2, "MAPE (%)": mape}

    if label:
        print(f"\n  {label}")
        print(f"  {'─' * 35}")
    for k, v in metrics.items():
        print(f"    {k:<12}: {v:.6f}")

    return metrics


# ---------------------------------------------------------------------------
# Speed benchmark
# ---------------------------------------------------------------------------

def benchmark_speed(model, scaler, y_scaler, n: int = 100_000, n_runs: int = 5):
    """
    Time Black-Scholes vs. neural network inference over n samples.
    Averages over n_runs.
    """
    rng = np.random.default_rng(77)
    S     = rng.uniform(50,   200,  n).astype(np.float32)
    K     = rng.uniform(50,   200,  n).astype(np.float32)
    T     = rng.uniform(0.1,  3.0,  n).astype(np.float32)
    sigma = rng.uniform(0.1,  0.6,  n).astype(np.float32)
    r     = rng.uniform(0.01, 0.08, n).astype(np.float32)

    # --- Black-Scholes timing (per-sample loop — realistic use case) ---
    n_loop = 10_000
    bs_times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        for i in range(n_loop):
            _ = black_scholes_call(S[i], K[i], T[i], sigma[i], r[i])
        bs_times.append(time.perf_counter() - t0)

    bs_avg = np.mean(bs_times)
    bs_per = bs_avg / n_loop * 1e6  # microseconds per call

    # --- Neural Network timing (batched, includes feature engineering) ---
    X_raw = np.column_stack([S, K, T, sigma, r])
    X_feat = _add_features(X_raw)
    X_scaled = scaler.transform(X_feat).astype(np.float32)
    X_tensor = torch.from_numpy(X_scaled).to(DEVICE)

    nn_times = []
    with torch.no_grad():
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = model(X_tensor)
            nn_times.append(time.perf_counter() - t0)

    nn_avg = np.mean(nn_times)
    nn_per = nn_avg / n * 1e6

    # Speedup: compare per-sample times
    speedup = bs_per / nn_per

    result = {
        "bs_total_ms": bs_avg * 1000,
        "nn_total_ms": nn_avg * 1000,
        "bs_per_us": bs_per,
        "nn_per_us": nn_per,
        "speedup": speedup,
        "n_samples": n,
    }

    print(f"\n  ⏱  Speed Benchmark")
    print(f"  {'─' * 50}")
    print(f"    Black-Scholes : {bs_per:.2f} μs/call  (per-sample loop, {n_loop:,} samples)")
    print(f"    Neural Network: {nn_per:.2f} μs/call  (batched, {n:,} samples)")
    print(f"    Speedup       : {speedup:.1f}x faster")

    return result


# ---------------------------------------------------------------------------
# Feature importance (gradient-based)
# ---------------------------------------------------------------------------

def feature_importance(model, scaler, y_scaler, n: int = 10_000):
    """
    Estimate feature importance as mean |∂call_price / ∂input_i|.
    Reports importance for the 5 raw features (S, K, T, sigma, r).
    """
    rng = np.random.default_rng(123)
    S     = rng.uniform(50,   200,  n).astype(np.float32)
    K     = rng.uniform(50,   200,  n).astype(np.float32)
    T     = rng.uniform(0.1,  3.0,  n).astype(np.float32)
    sigma = rng.uniform(0.1,  0.6,  n).astype(np.float32)
    r     = rng.uniform(0.01, 0.08, n).astype(np.float32)

    X_raw = np.column_stack([S, K, T, sigma, r])
    X_feat = _add_features(X_raw)
    X_scaled = scaler.transform(X_feat).astype(np.float32)
    X_tensor = torch.from_numpy(X_scaled).to(DEVICE).requires_grad_(True)

    preds = model(X_tensor)
    call_preds = preds[:, 0]  # call price output

    call_preds.sum().backward()

    grads = X_tensor.grad.abs().mean(dim=0).cpu().numpy()
    # Map back to the 5 raw features (first 5 columns)
    feature_names = ["S", "K", "T", "sigma", "r"]
    raw_grads = grads[:5]
    importance = dict(zip(feature_names, raw_grads))

    # Normalize to percentages
    total = sum(importance.values())
    importance_pct = {k: v / total * 100 for k, v in importance.items()}

    print(f"\n  📊 Feature Importance (gradient-based, {n:,} samples)")
    print(f"  {'─' * 35}")
    for name, pct in sorted(importance_pct.items(), key=lambda x: -x[1]):
        bar = "█" * int(pct / 2)
        print(f"    {name:<8}: {pct:5.1f}%  {bar}")

    return importance_pct


# ---------------------------------------------------------------------------
# Edge-case analysis
# ---------------------------------------------------------------------------

def edge_case_analysis(model, scaler, y_scaler):
    """Test model on extreme moneyness and near-expiry scenarios."""
    scenarios = {
        "Deep ITM Call":      {"S": 200, "K": 50,  "T": 1.0, "sigma": 0.2, "r": 0.05},
        "Deep OTM Call":      {"S": 50,  "K": 200, "T": 1.0, "sigma": 0.2, "r": 0.05},
        "ATM (at-the-money)": {"S": 125, "K": 125, "T": 1.0, "sigma": 0.3, "r": 0.05},
        "Near Expiry ITM":    {"S": 150, "K": 100, "T": 0.1, "sigma": 0.3, "r": 0.05},
        "Near Expiry OTM":    {"S": 100, "K": 150, "T": 0.1, "sigma": 0.3, "r": 0.05},
        "High Volatility":    {"S": 125, "K": 125, "T": 1.0, "sigma": 0.6, "r": 0.05},
        "Low Volatility":     {"S": 125, "K": 125, "T": 1.0, "sigma": 0.1, "r": 0.05},
    }

    print(f"\n  🔬 Edge-Case Analysis")
    print(f"  {'─' * 75}")
    print(f"  {'Scenario':<22} {'BS Call':>10} {'AI Call':>10} {'Error':>10} {'Rel Err %':>10}")
    print(f"  {'─' * 75}")

    results = []
    for name, params in scenarios.items():
        bs_call = black_scholes_call(**params)

        X_raw = np.array([[params["S"], params["K"], params["T"],
                           params["sigma"], params["r"]]], dtype=np.float32)
        preds = _predict(model, scaler, y_scaler, X_raw)
        ai_call = preds[0, 0]

        error = abs(ai_call - bs_call)
        rel_err = error / max(abs(bs_call), 1e-8) * 100

        print(f"  {name:<22} {bs_call:>10.4f} {ai_call:>10.4f} {error:>10.4f} {rel_err:>9.2f}%")
        results.append({"scenario": name, "bs": float(bs_call), "ai": float(ai_call),
                        "error": float(error), "rel_err_pct": float(rel_err)})

    return results


# ---------------------------------------------------------------------------
# Main evaluation pipeline
# ---------------------------------------------------------------------------

def evaluate_model():
    """Run the full evaluation suite and return all results."""
    print("=" * 60)
    print("  AI OPTION PRICING EMULATOR — EVALUATION")
    print("=" * 60)

    model, scaler, y_scaler = load_trained_model()

    # 1. Fresh sample evaluation
    fresh_df = generate_fresh_samples(n=5000)
    X_fresh = fresh_df[RAW_INPUT_COLS].values.astype(np.float32)
    preds = _predict(model, scaler, y_scaler, X_fresh)

    call_metrics = compute_metrics(
        fresh_df["call_price"].values, preds[:, 0], label="Call Option Metrics"
    )
    put_metrics = compute_metrics(
        fresh_df["put_price"].values, preds[:, 1], label="Put Option Metrics"
    )

    # 2. Speed benchmark
    speed = benchmark_speed(model, scaler, y_scaler)

    # 3. Feature importance
    importance = feature_importance(model, scaler, y_scaler)

    # 4. Edge cases
    edge_results = edge_case_analysis(model, scaler, y_scaler)

    # Save all results
    all_results = {
        "call_metrics": call_metrics,
        "put_metrics": put_metrics,
        "speed": speed,
        "feature_importance": importance,
        "edge_cases": edge_results,
    }

    # Also save predictions for visualization
    fresh_df["call_pred"] = preds[:, 0]
    fresh_df["put_pred"]  = preds[:, 1]
    fresh_df.to_csv(os.path.join(DATA_DIR, "evaluation_predictions.csv"), index=False)

    with open(os.path.join(MODEL_DIR, "evaluation_results.json"), "w") as f:
        json.dump(all_results, f, indent=2, default=float)

    print(f"\n{'=' * 60}")
    print(f"  SUMMARY")
    print(f"{'=' * 60}")
    print(f"  Call R²:  {call_metrics['R²']:.6f}  (target: >0.999)")
    print(f"  Put  R²:  {put_metrics['R²']:.6f}  (target: >0.999)")
    print(f"  Call MAPE: {call_metrics['MAPE (%)']:.4f}%  (target: <0.5%)")
    print(f"  Put  MAPE: {put_metrics['MAPE (%)']:.4f}%  (target: <0.5%)")
    print(f"  Speedup:   {speed['speedup']:.1f}x")
    r2_ok = call_metrics["R²"] > 0.999 and put_metrics["R²"] > 0.999
    mape_ok = call_metrics["MAPE (%)"] < 0.5 and put_metrics["MAPE (%)"] < 0.5
    speed_ok = speed["speedup"] > 5.0
    print(f"\n  R² > 0.999     : {'✅ PASS' if r2_ok else '❌ FAIL'}")
    print(f"  MAPE < 0.5%    : {'✅ PASS' if mape_ok else '❌ FAIL'}")
    print(f"  Speedup > 5x   : {'✅ PASS' if speed_ok else '❌ FAIL'}")

    return all_results


if __name__ == "__main__":
    evaluate_model()
