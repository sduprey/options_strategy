"""Black-Scholes for European calls and puts + delta-to-strike inversion.

Deribit BTC options are European-style and cash-settled, so vanilla BS is appropriate.
We assume zero risk-free rate and zero dividend yield (BTC carry is small for short tenors).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def bs_call_price(spot: float, strike: float, iv: float, T: float, r: float = 0.0) -> float:
    """Black-Scholes price of a European call. T in years, iv annualized."""
    if T <= 0 or iv <= 0:
        return max(spot - strike, 0.0)
    d1 = (np.log(spot / strike) + (r + 0.5 * iv * iv) * T) / (iv * np.sqrt(T))
    d2 = d1 - iv * np.sqrt(T)
    return spot * norm.cdf(d1) - strike * np.exp(-r * T) * norm.cdf(d2)


def bs_call_delta(spot: float, strike: float, iv: float, T: float, r: float = 0.0) -> float:
    if T <= 0 or iv <= 0:
        return 1.0 if spot > strike else 0.0
    d1 = (np.log(spot / strike) + (r + 0.5 * iv * iv) * T) / (iv * np.sqrt(T))
    return float(norm.cdf(d1))


def strike_from_delta(spot: float, target_delta: float, iv: float, T: float, r: float = 0.0) -> float:
    """Invert delta -> strike for a European call.

    For a call, delta = N(d1), so d1 = N^-1(delta), and:
        K = S * exp((r + 0.5*iv^2)*T - d1*iv*sqrt(T))
    """
    if not (0.0 < target_delta < 1.0):
        raise ValueError(f"delta must be in (0,1), got {target_delta}")
    d1 = norm.ppf(target_delta)
    return spot * np.exp((r + 0.5 * iv * iv) * T - d1 * iv * np.sqrt(T))


def bs_put_price(spot: float, strike: float, iv: float, T: float, r: float = 0.0) -> float:
    """Black-Scholes price of a European put. T in years, iv annualized."""
    if T <= 0 or iv <= 0:
        return max(strike - spot, 0.0)
    d1 = (np.log(spot / strike) + (r + 0.5 * iv * iv) * T) / (iv * np.sqrt(T))
    d2 = d1 - iv * np.sqrt(T)
    return strike * np.exp(-r * T) * norm.cdf(-d2) - spot * norm.cdf(-d1)


def bs_put_delta(spot: float, strike: float, iv: float, T: float, r: float = 0.0) -> float:
    """Put delta = N(d1) - 1, range (-1, 0)."""
    if T <= 0 or iv <= 0:
        return -1.0 if spot < strike else 0.0
    d1 = (np.log(spot / strike) + (r + 0.5 * iv * iv) * T) / (iv * np.sqrt(T))
    return float(norm.cdf(d1) - 1.0)


def strike_from_put_delta(spot: float, target_abs_delta: float, iv: float, T: float, r: float = 0.0) -> float:
    """Invert |delta| -> strike for a European put.

    Convention: caller passes |Δ_put| ∈ (0, 1), where 0.50 = ATM, 0.25 = "25-delta put" (OTM).
    Δ_put = N(d1) - 1, so for |Δ_put|=p we have N(d1) = 1 - p, hence d1 = N⁻¹(1 - p).
    Then:  K = S * exp((r + 0.5*iv^2)*T - d1*iv*sqrt(T))
    """
    if not (0.0 < target_abs_delta < 1.0):
        raise ValueError(f"|delta| must be in (0,1), got {target_abs_delta}")
    d1 = norm.ppf(1.0 - target_abs_delta)
    return spot * np.exp((r + 0.5 * iv * iv) * T - d1 * iv * np.sqrt(T))


if __name__ == "__main__":
    # Sanity: 25-delta call ~10-12% OTM at 50% IV, 1-week tenor
    S, iv, T = 60_000.0, 0.50, 7 / 365
    K = strike_from_delta(S, 0.25, iv, T)
    px = bs_call_price(S, K, iv, T)
    d = bs_call_delta(S, K, iv, T)
    print(f"S={S:.0f} target_delta=0.25 iv={iv:.2f} T={T*365:.0f}d")
    print(f"  -> CALL K={K:.0f} ({100*(K/S-1):+.2f}% OTM), price={px:.0f} ({100*px/S:.2f}% of spot), realized Δ={d:.3f}")

    # Sanity: 25-delta put ~5% below spot
    Kp = strike_from_put_delta(S, 0.25, iv, T)
    pxp = bs_put_price(S, Kp, iv, T)
    dp = bs_put_delta(S, Kp, iv, T)
    print(f"  -> PUT  K={Kp:.0f} ({100*(Kp/S-1):+.2f}% OTM), price={pxp:.0f} ({100*pxp/S:.2f}% of spot), realized Δ={dp:.3f}")
