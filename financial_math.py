import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def black_scholes_greeks(S, K, T, r, sigma, option_type='call', q=0.0):
    """Generalized Black-Scholes-Merton price and Greeks.

    Args:
        S: spot price of the underlying.
        K: strike.
        T: time to expiry in years.
        r: continuously compounded risk-free rate.
        sigma: annualized volatility.
        option_type: 'call' or 'put'.
        q: continuously compounded dividend/carry yield (default 0).

    Returns:
        dict with keys price, delta, gamma, theta (per day), vega (per 1%), rho.
    """
    if option_type not in ('call', 'put'):
        raise ValueError("Invalid option type. Must be 'call' or 'put'.")

    if T <= 0 or sigma <= 0:
        if option_type == 'call':
            price = max(0.0, S - K)
            delta = 1.0 if S > K else 0.0
        else:
            price = max(0.0, K - S)
            delta = -1.0 if S < K else 0.0
        return {'price': price, 'delta': delta, 'gamma': 0.0, 'theta': 0.0, 'vega': 0.0, 'rho': 0.0}

    sqrtT = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * sqrtT)
    d2 = d1 - sigma * sqrtT
    disc_r = np.exp(-r * T)
    disc_q = np.exp(-q * T)
    pdf_d1 = norm.pdf(d1)

    if option_type == 'call':
        price = S * disc_q * norm.cdf(d1) - K * disc_r * norm.cdf(d2)
        delta = disc_q * norm.cdf(d1)
        rho = K * T * disc_r * norm.cdf(d2)
        theta_annual = (
            -(S * disc_q * pdf_d1 * sigma) / (2 * sqrtT)
            - r * K * disc_r * norm.cdf(d2)
            + q * S * disc_q * norm.cdf(d1)
        )
    else:
        price = K * disc_r * norm.cdf(-d2) - S * disc_q * norm.cdf(-d1)
        delta = -disc_q * norm.cdf(-d1)
        rho = -K * T * disc_r * norm.cdf(-d2)
        theta_annual = (
            -(S * disc_q * pdf_d1 * sigma) / (2 * sqrtT)
            + r * K * disc_r * norm.cdf(-d2)
            - q * S * disc_q * norm.cdf(-d1)
        )

    gamma = disc_q * pdf_d1 / (S * sigma * sqrtT)
    vega = S * disc_q * pdf_d1 * sqrtT / 100.0  # per 1% vol change
    theta = theta_annual / 365.0  # per calendar day

    return {
        'price': float(price),
        'delta': float(delta),
        'gamma': float(gamma),
        'theta': float(theta),
        'vega': float(vega),
        'rho': float(rho),
    }


def implied_volatility(market_price, S, K, T, r, option_type='call', q=0.0,
                       max_iter=100, tol=1e-6, initial_sigma=0.2,
                       sigma_lo=1e-4, sigma_hi=5.0):
    """Implied volatility solver: Newton-Raphson with a Brent bisection fallback.

    Falls back to `scipy.optimize.brentq` over [sigma_lo, sigma_hi] whenever
    Newton steps diverge or vega collapses. Returns NaN if no root is bracketed.
    """
    if market_price <= 0 or T <= 0:
        return float('nan')

    def residual(sig):
        return black_scholes_greeks(S, K, T, r, sig, option_type, q=q)['price'] - market_price

    sigma = max(sigma_lo, float(initial_sigma))
    for _ in range(max_iter):
        greeks = black_scholes_greeks(S, K, T, r, sigma, option_type, q=q)
        vega_raw = greeks['vega'] * 100.0
        diff = greeks['price'] - market_price
        if abs(diff) < tol:
            return float(sigma)
        if vega_raw < 1e-6:
            break  # escape to bracketing solver
        sigma_next = sigma - diff / vega_raw
        if not np.isfinite(sigma_next) or sigma_next <= sigma_lo or sigma_next >= sigma_hi:
            break  # escape to bracketing solver
        sigma = sigma_next

    try:
        lo_res = residual(sigma_lo)
        hi_res = residual(sigma_hi)
        if lo_res * hi_res > 0:
            return float('nan')  # no sign change → no root in bracket
        return float(brentq(residual, sigma_lo, sigma_hi, xtol=tol, maxiter=max_iter))
    except (ValueError, RuntimeError):
        return float('nan')
