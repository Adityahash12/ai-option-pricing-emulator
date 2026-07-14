"""
Black-Scholes Analytical Option Pricing Engine
================================================
Implements the Black-Scholes-Merton model (1973) for European option pricing.
Provides vectorized pricing for Call/Put options and all first-order Greeks.

Reference:
  Black, F. & Scholes, M. (1973). "The Pricing of Options and Corporate
  Liabilities." Journal of Political Economy, 81(3), 637–654.
"""

import numpy as np
from scipy.stats import norm


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------

def _d1(S, K, T, sigma, r):
    """Compute d₁ from the Black-Scholes formula (vectorized)."""
    return (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))


def _d2(S, K, T, sigma, r):
    """Compute d₂ = d₁ − σ√T (vectorized)."""
    return _d1(S, K, T, sigma, r) - sigma * np.sqrt(T)


# ---------------------------------------------------------------------------
# Option pricing
# ---------------------------------------------------------------------------

def black_scholes_call(S, K, T, sigma, r):
    """
    Price a European Call option using the Black-Scholes formula.

    C = S·Φ(d₁) − K·e^(−rT)·Φ(d₂)

    Parameters
    ----------
    S     : float or np.ndarray — Current stock price
    K     : float or np.ndarray — Strike price
    T     : float or np.ndarray — Time to maturity (years)
    sigma : float or np.ndarray — Volatility (annualized)
    r     : float or np.ndarray — Risk-free interest rate

    Returns
    -------
    float or np.ndarray — Call option price(s)
    """
    S, K, T, sigma, r = map(np.asarray, (S, K, T, sigma, r))
    d1 = _d1(S, K, T, sigma, r)
    d2 = d1 - sigma * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def black_scholes_put(S, K, T, sigma, r):
    """
    Price a European Put option via put-call parity.

    P = K·e^(−rT)·Φ(−d₂) − S·Φ(−d₁)

    Parameters are identical to `black_scholes_call`.
    """
    S, K, T, sigma, r = map(np.asarray, (S, K, T, sigma, r))
    d1 = _d1(S, K, T, sigma, r)
    d2 = d1 - sigma * np.sqrt(T)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


# ---------------------------------------------------------------------------
# Greeks
# ---------------------------------------------------------------------------

def greeks(S, K, T, sigma, r):
    """
    Compute the five first-order Greeks for a European Call option.

    Returns
    -------
    dict with keys: delta, gamma, theta, vega, rho
        Each value is a float or np.ndarray matching the input shape.
    """
    S, K, T, sigma, r = map(np.asarray, (S, K, T, sigma, r))
    sqrt_T = np.sqrt(T)
    d1 = _d1(S, K, T, sigma, r)
    d2 = d1 - sigma * sqrt_T

    # Delta: ∂C/∂S = Φ(d₁)
    delta = norm.cdf(d1)

    # Gamma: ∂²C/∂S² = φ(d₁) / (S·σ·√T)
    gamma = norm.pdf(d1) / (S * sigma * sqrt_T)

    # Theta: ∂C/∂t (per-year; divide by 365 for daily)
    #   = −[S·φ(d₁)·σ / (2√T)] − r·K·e^(−rT)·Φ(d₂)
    theta = (
        -(S * norm.pdf(d1) * sigma) / (2.0 * sqrt_T)
        - r * K * np.exp(-r * T) * norm.cdf(d2)
    )

    # Vega: ∂C/∂σ = S·φ(d₁)·√T  (per 1-unit change in σ)
    vega = S * norm.pdf(d1) * sqrt_T

    # Rho: ∂C/∂r = K·T·e^(−rT)·Φ(d₂)
    rho = K * T * np.exp(-r * T) * norm.cdf(d2)

    return {
        "delta": delta,
        "gamma": gamma,
        "theta": theta,
        "vega": vega,
        "rho": rho,
    }


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Example from the project brief:
    # S=180, K=190, T=0.25, σ=0.20, r=0.05  →  Call ≈ $5.42
    S, K, T, sigma, r = 180, 190, 0.25, 0.20, 0.05

    call_price = black_scholes_call(S, K, T, sigma, r)
    put_price = black_scholes_put(S, K, T, sigma, r)
    g = greeks(S, K, T, sigma, r)

    print("=" * 55)
    print("  Black-Scholes Pricing Engine — Sanity Check")
    print("=" * 55)
    print(f"  Inputs:  S={S}, K={K}, T={T}, σ={sigma}, r={r}")
    print("-" * 55)
    print(f"  Call Price : ${call_price:.4f}")
    print(f"  Put  Price : ${put_price:.4f}")
    print("-" * 55)
    print(f"  Delta : {g['delta']:.6f}")
    print(f"  Gamma : {g['gamma']:.6f}")
    print(f"  Theta : {g['theta']:.6f}  (per year)")
    print(f"  Vega  : {g['vega']:.6f}")
    print(f"  Rho   : {g['rho']:.6f}")
    print("=" * 55)

    # Put-call parity check:  C − P = S − K·e^(−rT)
    parity_lhs = call_price - put_price
    parity_rhs = S - K * np.exp(-r * T)
    print(f"\n  Put-Call Parity check:")
    print(f"    C − P          = {parity_lhs:.6f}")
    print(f"    S − K·e^(−rT)  = {parity_rhs:.6f}")
    print(f"    Difference     = {abs(parity_lhs - parity_rhs):.2e}")
