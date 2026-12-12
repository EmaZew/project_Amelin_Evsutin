"""Analytical collateral model (Approach B), integrated via strategies/gbm_basis.py.

GBM first-passage risk control with bisection and a collateral corridor.
The barrier assumes matched notionals, proportional prices and no funding
or fees during the modeled horizon; theta is the maintenance margin fraction.
The upper bound uses a heuristic break-even comparison between additional
forecast funding and an assumed intervention cost, not actual execution fees.
The rolling estimator uses sample variance of hourly log returns, not EWMA.
Under matched notionals L = (1 - alpha) / alpha; see README section 8.
"""
import numpy as np
from scipy.stats import norm

def liquidation_barrier(alpha, theta):
    return 1.0 / ((1.0 + theta) * (1.0 - alpha))


def liquidation_probability(alpha, theta, mu, sigma, h):
    b = np.log(liquidation_barrier(alpha, theta))

    if b <= 0:
        return 1.0

    if h == 0:
        return 0.0

    if sigma == 0:
        if mu*h >= b:
            return 1.0
        else:
            return 0.0

    m = mu - sigma**2 / 2
    tmp = sigma*np.sqrt(h)

    k1 = norm.cdf((m*h-b)/tmp)

    k2 = norm.logcdf((-m*h-b)/tmp)
    res = k1 + np.exp(2*m*b/(sigma**2) + k2)
    return res
def optimal_collateral(theta, mu, sigma, h, epsilon,
                       tol=1e-6):

    left = 0.0
    right = 1.0 - 1e-9
    if liquidation_probability(right, theta, mu, sigma, h) > epsilon:
        raise ValueError("No feasible collateral")
    while right - left > tol:
        mid = (left + right) / 2

        if liquidation_probability(mid, theta, mu, sigma, h) > epsilon:
            left = mid
        else:
            right = mid

    return right
def estimate_parameters(prices, dt=1.0):
    prices = np.asarray(prices, dtype=float)
    r = np.diff(np.log(prices))

    rmean = np.mean(r)
    S2 = np.var(r, ddof=1)

    sigma = np.sqrt(S2 / dt)
    mu = rmean / dt + sigma**2 / 2

    return mu, sigma
def collateral_band(theta, mu, sigma, funding_h,
                    cost_fraction, max_leverage,
                    h_lower=3.0, h_target=24.0,
                    eps_lower=1e-4, eps_target=1e-3):

    lower = optimal_collateral(
        theta, mu, sigma, h_lower, eps_lower
    )

    target = optimal_collateral(
        theta, mu, sigma, h_target, eps_target
    )

    min_alpha = 1.0 / (1.0 + max_leverage)

    target = max(target, lower + 0.01, min_alpha)

    if target >= 1.0:
        raise ValueError("No feasible target collateral")

    # Верхняя граница
    if funding_h > 0:
        upper = target + cost_fraction / funding_h
    else:
        upper = np.inf

    return lower, target, upper
def adaptive_band(prices, theta, mu_fixed,
                  funding_h, cost_fraction,
                  max_leverage, window=168, dt=1.0):

    if len(prices) < window + 1:
        raise ValueError("Not enough historical prices")

    recent_prices = prices[-(window + 1):]

    _, sigma = estimate_parameters(recent_prices, dt)

    return collateral_band(
        theta, mu_fixed, sigma, funding_h,
        cost_fraction, max_leverage
    )
def rebalance_decision(current_alpha, lower, upper):
    return current_alpha < lower or current_alpha > upper