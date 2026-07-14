"""
Neural Network Training — AI Option Pricing Emulator
======================================================
Defines a PyTorch MLP with BatchNorm + Dropout, trains it on Black-Scholes
data with early stopping, and saves the best checkpoint.
"""

import os
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
import pickle

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR   = os.path.dirname(__file__)
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODEL_DIR  = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class OptionPricingMLP(nn.Module):
    """
    Multi-Layer Perceptron for option pricing.

    Architecture
    ------------
    Input(5)  →  Linear(256) → BatchNorm → ReLU → Dropout(0.1)
              →  Linear(128) → BatchNorm → ReLU → Dropout(0.1)
              →  Linear(64)  → BatchNorm → ReLU
              →  Linear(n_outputs)

    Parameters
    ----------
    n_outputs : int
        Number of output neurons. 1 for call-only, 2 for call+put.
    """

    def __init__(self, n_inputs: int = 7, n_outputs: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            # Hidden layer 1
            nn.Linear(n_inputs, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.1),
            # Hidden layer 2
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.1),
            # Hidden layer 3
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.05),
            # Hidden layer 4
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            # Output
            nn.Linear(64, n_outputs),
        )

    def forward(self, x):
        # Option prices are non-negative
        return torch.clamp(self.net(x), min=0.0)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

RAW_INPUT_COLS = ["S", "K", "T", "sigma", "r"]
INPUT_COLS     = RAW_INPUT_COLS  # kept for backward compat in evaluate.py
OUTPUT_COLS    = ["call_price", "put_price"]


def _add_features(X_raw):
    """Add engineered features: moneyness (S/K) and log-moneyness."""
    S = X_raw[:, 0]
    K = X_raw[:, 1]
    moneyness     = (S / K).reshape(-1, 1)
    log_moneyness = np.log(S / K).reshape(-1, 1)
    return np.hstack([X_raw, moneyness, log_moneyness])


def load_data(batch_size: int = 1024):
    """
    Load train/test CSVs, engineer features, fit input scaler,
    and return DataLoaders + scaler.
    """
    train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    test_df  = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))

    X_train_raw = train_df[RAW_INPUT_COLS].values.astype(np.float32)
    y_train     = train_df[OUTPUT_COLS].values.astype(np.float32)
    X_test_raw  = test_df[RAW_INPUT_COLS].values.astype(np.float32)
    y_test      = test_df[OUTPUT_COLS].values.astype(np.float32)

    # Feature engineering
    X_train_feat = _add_features(X_train_raw)
    X_test_feat  = _add_features(X_test_raw)

    # Fit input scaler
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_feat).astype(np.float32)
    X_test  = scaler.transform(X_test_feat).astype(np.float32)

    # Save scaler
    with open(os.path.join(MODEL_DIR, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)

    # Save a passthrough y_scaler (identity) for API backward compat
    from sklearn.preprocessing import FunctionTransformer
    y_scaler = FunctionTransformer(func=None, inverse_func=None)
    y_scaler.fit(y_train)  # no-op, but makes .inverse_transform() work
    with open(os.path.join(MODEL_DIR, "y_scaler.pkl"), "wb") as f:
        pickle.dump(y_scaler, f)

    # Wrap in DataLoaders (raw prices as targets)
    train_ds = TensorDataset(
        torch.from_numpy(X_train), torch.from_numpy(y_train)
    )
    test_ds = TensorDataset(
        torch.from_numpy(X_test), torch.from_numpy(y_test)
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, scaler


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    max_epochs: int = 200,
    lr: float = 1e-3,
    patience: int = 10,
):
    """
    Train the model with Adam + ReduceLROnPlateau + early stopping.

    Loss function: MSE
        - Standard for regression tasks
        - Penalizes large errors quadratically → better fit in the tails
        - Matches R² optimisation objective

    Optimizer: Adam
        - Adaptive learning rates per parameter
        - Fast convergence; robust to hyperparameter choice

    Returns
    -------
    dict — training history with keys: train_loss, val_loss, lr, epoch
    """
    model.to(DEVICE)

    criterion = nn.MSELoss()  # Directly minimizes squared errors in price space
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-6)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=50, T_mult=2, eta_min=1e-6
    )

    best_val_loss = float("inf")
    patience_counter = 0
    history = {"train_loss": [], "val_loss": [], "lr": [], "epoch": []}

    print(f"\n{'='*60}")
    print(f"  Training on {DEVICE}  |  Max epochs: {max_epochs}  |  Patience: {patience}")
    print(f"{'='*60}")
    print(f"  {'Epoch':>5}  {'Train Loss':>12}  {'Val Loss':>12}  {'LR':>10}  {'Status'}")
    print(f"  {'-'*5}  {'-'*12}  {'-'*12}  {'-'*10}  {'-'*10}")

    for epoch in range(1, max_epochs + 1):
        # --- Train ---
        model.train()
        train_loss_sum = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            optimizer.zero_grad()
            preds = model(X_batch)
            loss = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * len(X_batch)

        train_loss = train_loss_sum / len(train_loader.dataset)

        # --- Validate ---
        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
                preds = model(X_batch)
                loss = criterion(preds, y_batch)
                val_loss_sum += loss.item() * len(X_batch)

        val_loss = val_loss_sum / len(test_loader.dataset)
        current_lr = optimizer.param_groups[0]["lr"]

        scheduler.step(epoch + val_loss / (val_loss + 1))  # step for cosine annealing

        # Record history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["lr"].append(current_lr)
        history["epoch"].append(epoch)

        # Early stopping logic
        status = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Save best model
            torch.save(model.state_dict(), os.path.join(MODEL_DIR, "best_model.pt"))
            status = "★ best"
        else:
            patience_counter += 1

        if epoch <= 10 or epoch % 10 == 0 or status or epoch == max_epochs:
            print(f"  {epoch:>5}  {train_loss:>12.6f}  {val_loss:>12.6f}  {current_lr:>10.2e}  {status}")

        if patience_counter >= patience:
            print(f"\n  ⏹ Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
            break

    # Save training history
    with open(os.path.join(MODEL_DIR, "training_history.json"), "w") as f:
        json.dump(history, f)

    print(f"\n  Best validation loss: {best_val_loss:.6f}")
    print(f"  Model saved to: {os.path.join(MODEL_DIR, 'best_model.pt')}")

    return history


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Loading data …")
    train_loader, test_loader, scaler = load_data(batch_size=1024)

    print(f"  Train batches: {len(train_loader)}, Test batches: {len(test_loader)}")

    model = OptionPricingMLP(n_inputs=7, n_outputs=2)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"  Model parameters: {param_count:,}")
    print(f"  Architecture:\n{model}")

    t0 = time.time()
    history = train_model(model, train_loader, test_loader, max_epochs=500, lr=1e-3, patience=30)
    elapsed = time.time() - t0
    print(f"\n  Total training time: {elapsed:.1f}s")
