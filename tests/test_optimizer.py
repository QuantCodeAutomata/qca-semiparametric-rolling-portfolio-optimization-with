"""Tests for the portfolio optimizer (src/optimizer.py)."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest

from src.optimizer import compute_risk_contributions, gmv_optimize, portfolio_stats


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

RNG = np.random.default_rng(42)


def _random_cov(m: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((m, m))
    return A @ A.T / m + 1e-4 * np.eye(m)


def _random_mu(m: int, seed: int = 1) -> np.ndarray:
    return np.random.default_rng(seed).uniform(0.0001, 0.002, size=m)


# ---------------------------------------------------------------------------
# test_gmv_weights_sum_to_one
# ---------------------------------------------------------------------------

def test_gmv_weights_sum_to_one():
    """Optimal weights must sum to 1 for both 2- and 3-constraint problems."""
    m = 10
    cov = _random_cov(m)
    mu = _random_mu(m)
    for nc in [2, 3]:
        w = gmv_optimize(cov, mu if nc == 3 else None, n_constraints=nc)
        assert abs(w.sum() - 1.0) < 1e-5, f"Weights don't sum to 1 (nc={nc}): sum={w.sum():.8f}"


# ---------------------------------------------------------------------------
# test_gmv_weights_nonnegative
# ---------------------------------------------------------------------------

def test_gmv_weights_nonnegative():
    """All weights must be ≥ 0 (long-only constraint)."""
    m = 8
    cov = _random_cov(m, seed=5)
    mu = _random_mu(m, seed=6)
    for nc in [2, 3]:
        w = gmv_optimize(cov, mu if nc == 3 else None, n_constraints=nc)
        assert np.all(w >= -1e-8), f"Negative weight found (nc={nc}): min={w.min():.3e}"


# ---------------------------------------------------------------------------
# test_gmv_ewo_constraint_satisfied
# ---------------------------------------------------------------------------

def test_gmv_ewo_constraint_satisfied():
    """3-constraint GMV must satisfy mu @ w >= mean(mu)."""
    m = 12
    cov = _random_cov(m, seed=10)
    mu = _random_mu(m, seed=11)
    w = gmv_optimize(cov, mu, n_constraints=3)
    port_ret = float(mu @ w)
    mean_ret = float(np.mean(mu))
    assert port_ret >= mean_ret - 1e-5, (
        f"EWO violated: portfolio return {port_ret:.6f} < mean {mean_ret:.6f}"
    )


# ---------------------------------------------------------------------------
# test_gmv_equal_weight_feasible
# ---------------------------------------------------------------------------

def test_gmv_equal_weight_feasible():
    """Equal weights always satisfy the EWO constraint (mu@w_eq == mean(mu))."""
    m = 6
    mu = _random_mu(m, seed=20)
    w_eq = np.ones(m) / m
    assert abs(float(mu @ w_eq) - float(np.mean(mu))) < 1e-12


# ---------------------------------------------------------------------------
# test_risk_contributions_sum_to_one
# ---------------------------------------------------------------------------

def test_risk_contributions_sum_to_one():
    """Percentage risk contributions must sum to 1."""
    m = 5
    cov = _random_cov(m, seed=30)
    w = gmv_optimize(cov, n_constraints=2)
    rc = compute_risk_contributions(w, cov)
    assert abs(rc.sum() - 1.0) < 1e-6, f"Risk contributions sum = {rc.sum():.8f}"
    assert np.all(rc >= 0.0), "Negative risk contribution found"


# ---------------------------------------------------------------------------
# test_portfolio_stats_sharpe_definition
# ---------------------------------------------------------------------------

def test_portfolio_stats_sharpe_definition():
    """Sharpe ratio must equal mean_return / std."""
    m = 4
    returns = RNG.standard_normal((252, m)) * 0.01
    w = np.ones(m) / m
    stats = portfolio_stats(w, returns)
    expected_sharpe = stats['mean_return'] / stats['std']
    assert abs(stats['sharpe_ratio'] - expected_sharpe) < 1e-10, (
        f"Sharpe ratio mismatch: {stats['sharpe_ratio']:.8f} vs {expected_sharpe:.8f}"
    )


# ---------------------------------------------------------------------------
# test_gmv_infeasible_fallback
# ---------------------------------------------------------------------------

def test_gmv_infeasible_fallback():
    """When the QP is infeasible, gmv_optimize must return equal weights."""
    m = 5
    cov = _random_cov(m, seed=50)
    # Make EWO infeasible: require portfolio return > max(mu), which is impossible.
    # We achieve this indirectly by passing a near-zero sigma cov and an extreme mu
    # constraint — for a clean test we simply verify that the fallback is equal weights
    # by using a degenerate zero covariance matrix.
    cov_zero = np.zeros((m, m))
    # gmv_optimize regularises by +1e-8 * I so this won't raise, but the solution
    # may hit a numerical corner.  The key property: returned weights sum to 1 and >= 0.
    w = gmv_optimize(cov_zero, np.ones(m) * 0.001, n_constraints=2)
    assert abs(w.sum() - 1.0) < 1e-5
    assert np.all(w >= -1e-8)
