"""
Dataset Generator for AI Option Pricing Emulator
==================================================
Generates 100,000 synthetic samples with uniform random inputs,
computes exact Black-Scholes prices (Call + Put) and Greeks,
splits into train/test sets, and saves to CSV.
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from black_scholes import black_scholes_call, black_scholes_put, greeks

# Reproducibility
SEED = 42
np.random.seed(SEED)

# Output paths
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)


def generate_dataset(n_samples: int = 100_000) -> pd.DataFrame:
    """
    Generate *n_samples* random option-parameter vectors and compute
    the exact Black-Scholes Call price, Put price, and five Greeks.

    Ranges (uniform):
        S     ∈ [50, 200]     Stock price
        K     ∈ [50, 200]     Strike price
        T     ∈ [0.1, 3.0]    Time to maturity (years)
        sigma ∈ [0.1, 0.6]    Volatility
        r     ∈ [0.01, 0.08]  Risk-free rate

    Returns
    -------
    pd.DataFrame with columns:
        S, K, T, sigma, r, call_price, put_price,
        delta, gamma, theta, vega, rho
    """
    print(f"Generating {n_samples:,} random option samples …")

    S     = np.random.uniform(50,   200,  n_samples)
    K     = np.random.uniform(50,   200,  n_samples)
    T     = np.random.uniform(0.1,  3.0,  n_samples)
    sigma = np.random.uniform(0.1,  0.6,  n_samples)
    r     = np.random.uniform(0.01, 0.08, n_samples)

    # Vectorized Black-Scholes computation
    call_price = black_scholes_call(S, K, T, sigma, r)
    put_price  = black_scholes_put(S, K, T, sigma, r)
    g          = greeks(S, K, T, sigma, r)

    df = pd.DataFrame({
        "S":          S,
        "K":          K,
        "T":          T,
        "sigma":      sigma,
        "r":          r,
        "call_price": call_price,
        "put_price":  put_price,
        "delta":      g["delta"],
        "gamma":      g["gamma"],
        "theta":      g["theta"],
        "vega":       g["vega"],
        "rho":        g["rho"],
    })

    print(f"  ✓ Generated {len(df):,} samples")
    return df


def print_statistics(df: pd.DataFrame) -> None:
    """Display summary statistics and the first 5 rows."""
    print("\n" + "=" * 70)
    print("  FIRST 5 ROWS")
    print("=" * 70)
    print(df.head().to_string(index=False))

    print("\n" + "=" * 70)
    print("  DISTRIBUTION STATISTICS")
    print("=" * 70)
    stats = df.describe().T[["mean", "std", "min", "25%", "50%", "75%", "max"]]
    print(stats.to_string())


def save_splits(df: pd.DataFrame, test_size: float = 0.20):
    """
    Split into train (80%) / test (20%) and save as CSV files.
    """
    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=SEED
    )

    train_path = os.path.join(DATA_DIR, "train.csv")
    test_path  = os.path.join(DATA_DIR, "test.csv")
    full_path  = os.path.join(DATA_DIR, "full_dataset.csv")

    df.to_csv(full_path, index=False)
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"\n  Saved full dataset  → {full_path}  ({len(df):,} rows)")
    print(f"  Saved training set  → {train_path}  ({len(train_df):,} rows)")
    print(f"  Saved test set      → {test_path}  ({len(test_df):,} rows)")

    return train_df, test_df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    df = generate_dataset(n_samples=100_000)
    print_statistics(df)
    train_df, test_df = save_splits(df)

    # Quick sanity: moneyness distribution
    moneyness = df["S"] / df["K"]
    print(f"\n  Moneyness (S/K) — mean: {moneyness.mean():.3f}, "
          f"std: {moneyness.std():.3f}, "
          f"range: [{moneyness.min():.3f}, {moneyness.max():.3f}]")
    print(f"  Call price — mean: ${df['call_price'].mean():.2f}, "
          f"max: ${df['call_price'].max():.2f}")
    print(f"  Put  price — mean: ${df['put_price'].mean():.2f}, "
          f"max: ${df['put_price'].max():.2f}")
