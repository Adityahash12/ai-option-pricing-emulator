"""
Visualization Module — AI Option Pricing Emulator
===================================================
Generates publication-quality plots for the project report.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

BASE_DIR  = os.path.dirname(__file__)
DATA_DIR  = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
PLOT_DIR  = os.path.join(BASE_DIR, "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
plt.style.use("dark_background")
COLORS = {
    "primary":    "#6C63FF",
    "secondary":  "#00D2FF",
    "accent":     "#FF6584",
    "success":    "#2ED573",
    "warning":    "#FFA502",
    "bg_dark":    "#0D1117",
    "bg_card":    "#161B22",
    "text":       "#E6EDF3",
    "grid":       "#21262D",
}


def _apply_style(ax, title="", xlabel="", ylabel=""):
    """Apply consistent dark-theme styling to an axis."""
    ax.set_facecolor(COLORS["bg_dark"])
    ax.set_title(title, fontsize=14, fontweight="bold", color=COLORS["text"], pad=12)
    ax.set_xlabel(xlabel, fontsize=11, color=COLORS["text"])
    ax.set_ylabel(ylabel, fontsize=11, color=COLORS["text"])
    ax.tick_params(colors=COLORS["text"], labelsize=9)
    ax.grid(True, alpha=0.15, color=COLORS["grid"])
    for spine in ax.spines.values():
        spine.set_color(COLORS["grid"])


# ---------------------------------------------------------------------------
# 1. Actual vs Predicted scatter
# ---------------------------------------------------------------------------

def plot_actual_vs_predicted(save=True):
    """Scatter plot of BS prices vs. AI predictions for Call and Put."""
    df = pd.read_csv(os.path.join(DATA_DIR, "evaluation_predictions.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor=COLORS["bg_dark"])

    for ax, true_col, pred_col, label, color in [
        (axes[0], "call_price", "call_pred", "Call Option", COLORS["primary"]),
        (axes[1], "put_price",  "put_pred",  "Put Option",  COLORS["secondary"]),
    ]:
        ax.scatter(df[true_col], df[pred_col], alpha=0.3, s=8, c=color, edgecolors="none")
        lims = [min(df[true_col].min(), df[pred_col].min()),
                max(df[true_col].max(), df[pred_col].max())]
        ax.plot(lims, lims, "--", color=COLORS["accent"], linewidth=1.5, label="y = x (perfect)")
        _apply_style(ax,
                     title=f"{label} — Actual vs Predicted",
                     xlabel="Black-Scholes Price ($)",
                     ylabel="AI Predicted Price ($)")
        ax.legend(fontsize=9, loc="upper left")

    plt.tight_layout()
    if save:
        path = os.path.join(PLOT_DIR, "actual_vs_predicted.png")
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=COLORS["bg_dark"])
        print(f"  Saved: {path}")
    plt.close()


# ---------------------------------------------------------------------------
# 2. Error distribution histogram
# ---------------------------------------------------------------------------

def plot_error_distribution(save=True):
    """Histogram of prediction errors for Call and Put."""
    df = pd.read_csv(os.path.join(DATA_DIR, "evaluation_predictions.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor=COLORS["bg_dark"])

    for ax, true_col, pred_col, label, color in [
        (axes[0], "call_price", "call_pred", "Call Option", COLORS["primary"]),
        (axes[1], "put_price",  "put_pred",  "Put Option",  COLORS["secondary"]),
    ]:
        errors = df[pred_col] - df[true_col]
        ax.hist(errors, bins=80, color=color, alpha=0.8, edgecolor="none")
        ax.axvline(0, color=COLORS["accent"], linestyle="--", linewidth=1.5)
        _apply_style(ax,
                     title=f"{label} — Error Distribution",
                     xlabel="Prediction Error ($)",
                     ylabel="Frequency")
        # Stats annotation
        stats_text = f"μ = {errors.mean():.4f}\nσ = {errors.std():.4f}"
        ax.text(0.97, 0.95, stats_text, transform=ax.transAxes, fontsize=10,
                verticalalignment="top", horizontalalignment="right",
                color=COLORS["text"], family="monospace",
                bbox=dict(boxstyle="round,pad=0.4", facecolor=COLORS["bg_card"], alpha=0.8))

    plt.tight_layout()
    if save:
        path = os.path.join(PLOT_DIR, "error_distribution.png")
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=COLORS["bg_dark"])
        print(f"  Saved: {path}")
    plt.close()


# ---------------------------------------------------------------------------
# 3. Training loss curve
# ---------------------------------------------------------------------------

def plot_training_loss(save=True):
    """Plot train and validation loss over epochs."""
    with open(os.path.join(MODEL_DIR, "training_history.json")) as f:
        history = json.load(f)

    epochs = history["epoch"]
    train_loss = history["train_loss"]
    val_loss   = history["val_loss"]

    fig, ax = plt.subplots(figsize=(10, 6), facecolor=COLORS["bg_dark"])

    ax.semilogy(epochs, train_loss, color=COLORS["primary"], linewidth=2, label="Train Loss")
    ax.semilogy(epochs, val_loss,   color=COLORS["secondary"], linewidth=2, label="Validation Loss")

    # Mark best epoch
    best_epoch = epochs[np.argmin(val_loss)]
    best_loss  = min(val_loss)
    ax.axvline(best_epoch, color=COLORS["accent"], linestyle=":", alpha=0.6)
    ax.scatter([best_epoch], [best_loss], color=COLORS["accent"], s=80, zorder=5,
               label=f"Best (epoch {best_epoch})")

    _apply_style(ax,
                 title="Training & Validation Loss (Log Scale)",
                 xlabel="Epoch",
                 ylabel="MSE Loss")
    ax.legend(fontsize=10)

    plt.tight_layout()
    if save:
        path = os.path.join(PLOT_DIR, "training_loss.png")
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=COLORS["bg_dark"])
        print(f"  Saved: {path}")
    plt.close()


# ---------------------------------------------------------------------------
# 4. Feature importance bar chart
# ---------------------------------------------------------------------------

def plot_feature_importance(save=True):
    """Horizontal bar chart of gradient-based feature importance."""
    with open(os.path.join(MODEL_DIR, "evaluation_results.json")) as f:
        results = json.load(f)

    importance = results["feature_importance"]
    names = list(importance.keys())
    values = list(importance.values())

    # Sort descending
    idx = np.argsort(values)[::-1]
    names  = [names[i]  for i in idx]
    values = [values[i] for i in idx]

    # Assign gradient colors
    cmap = plt.cm.get_cmap("cool", len(names))
    colors = [cmap(i) for i in range(len(names))]

    fig, ax = plt.subplots(figsize=(10, 5), facecolor=COLORS["bg_dark"])

    bars = ax.barh(names[::-1], values[::-1], color=colors[::-1],
                   edgecolor="none", height=0.6)

    # Add percentage labels
    for bar, val in zip(bars, values[::-1]):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", ha="left", fontsize=10, color=COLORS["text"])

    _apply_style(ax,
                 title="Feature Importance (Gradient-Based)",
                 xlabel="Relative Importance (%)",
                 ylabel="")

    plt.tight_layout()
    if save:
        path = os.path.join(PLOT_DIR, "feature_importance.png")
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=COLORS["bg_dark"])
        print(f"  Saved: {path}")
    plt.close()


# ---------------------------------------------------------------------------
# 5. Speed comparison bar chart
# ---------------------------------------------------------------------------

def plot_speed_comparison(save=True):
    """Bar chart comparing BS vs NN inference time."""
    with open(os.path.join(MODEL_DIR, "evaluation_results.json")) as f:
        results = json.load(f)

    speed = results["speed"]

    fig, ax = plt.subplots(figsize=(8, 5), facecolor=COLORS["bg_dark"])

    labels = ["Black-Scholes", "Neural Network"]
    times  = [speed["bs_total_ms"], speed["nn_total_ms"]]
    colors = [COLORS["accent"], COLORS["success"]]

    bars = ax.bar(labels, times, color=colors, width=0.5, edgecolor="none")

    # Add time labels on bars
    for bar, t in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{t:.2f} ms", ha="center", va="bottom", fontsize=12,
                fontweight="bold", color=COLORS["text"])

    # Speedup annotation
    ax.text(0.5, 0.85, f"{speed['speedup']:.1f}x faster",
            transform=ax.transAxes, fontsize=18, fontweight="bold",
            ha="center", va="center", color=COLORS["success"],
            bbox=dict(boxstyle="round,pad=0.5", facecolor=COLORS["bg_card"], alpha=0.9))

    _apply_style(ax,
                 title=f"Inference Speed — {speed['n_samples']:,} Samples",
                 xlabel="",
                 ylabel="Time (ms)")

    plt.tight_layout()
    if save:
        path = os.path.join(PLOT_DIR, "speed_comparison.png")
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=COLORS["bg_dark"])
        print(f"  Saved: {path}")
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def visualize_results():
    """Generate all plots."""
    print("\n  Generating visualizations …\n")
    plot_actual_vs_predicted()
    plot_error_distribution()
    plot_training_loss()
    plot_feature_importance()
    plot_speed_comparison()
    print(f"\n  ✓ All plots saved to {PLOT_DIR}/")


if __name__ == "__main__":
    visualize_results()
