"""Annualized arithmetic means and covariance. Weights are fractions of capital."""

import numpy as np
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

CAP = .30
RISK_AVERSION = 5


def estimates(months):
    return months.mean(axis=0) * 12, LedoitWolf().fit(months).covariance_ * 12


def solve(mu, cov, *, reward=0., floor=None, cap=CAP):
    """Minimize variance / 2 minus reward times return, with optional return floor."""
    n = len(mu)
    if n * cap < 1 or cap <= 0:
        raise ValueError("Infeasible position cap")
    constraints = [{"type": "eq", "fun": lambda w: w.sum()-1, "jac": lambda w: np.ones(n)}]
    if floor is not None:
        constraints.append({"type": "ineq", "fun": lambda w: w @ mu - floor,
                            "jac": lambda w: mu})
    result = minimize(lambda w: .5 * w @ cov @ w - reward * (w @ mu),
                      np.full(n, 1/n), jac=lambda w: cov @ w - reward * mu,
                      method="SLSQP", bounds=[(0, cap)] * n, constraints=constraints,
                      options={"ftol": 1e-12, "maxiter": 500})
    w = result.x
    if (not result.success or not np.isfinite(w).all() or abs(w.sum()-1) > 1e-7
            or w.min() < -1e-7 or w.max() > cap + 1e-7
            or (floor is not None and w @ mu < floor - 1e-7)):
        raise ValueError(f"Optimization failed: {result.message}")
    return w


def frontier(mu, cov, points=31):
    # Fill the highest sample means first to find the feasible upper endpoint.
    order = np.argsort(-mu)
    upper = np.clip(1 - np.arange(len(mu)) * CAP, 0, CAP) @ mu[order]
    lower = solve(mu, cov) @ mu
    return np.stack([solve(mu, cov, floor=r) for r in np.linspace(lower, upper, points)])


def random_weights(n, count=50_000, seed=23):
    """Uniform draws on the long-only simplex conditional on the same 30% cap."""
    if n * CAP <= 1 or count <= 0:
        raise ValueError("Need a nonempty feasible interior and a positive sample size")
    rng = np.random.default_rng(seed)
    chunks = []
    remaining = count
    while remaining > 0:
        trial = rng.dirichlet(np.ones(n), size=10_000)
        accepted = trial[trial.max(axis=1) <= CAP][:remaining]
        chunks.append(accepted)
        remaining -= len(accepted)
    return np.vstack(chunks)


def coordinates(weights, mu, cov):
    return np.sqrt(np.sum((weights @ cov) * weights, axis=-1)), weights @ mu
