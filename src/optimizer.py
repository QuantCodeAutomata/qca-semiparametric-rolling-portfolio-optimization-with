"""Portfolio optimizer: Global Minimum Variance (GMV) with optional constraints.

Constraint regimes
------------------
* 2-constraint: full investment (1'w = 1) + long-only (w ≥ min_weight).
* 3-constraint: adds the Expected-return With Optimisation (EWO) floor,
  requiring the portfolio mean return to be ≥ the cross-sectional mean of
  asset expected returns: mu'w ≥ mean(mu).

A safe fallback to equal weights is applied whenever the QP is infeasible
or the solver raises an exception.
"""

import numpy as np
import cvxpy as cp
from typing import Tuple


# ---------------------------------------------------------------------------
# Main optimizer
# ---------------------------------------------------------------------------

def solve_gmv(
    cov_matrix: np.ndarray,
    expected_returns: np.ndarray,
    use_ewo_constraint: bool = True,
    min_weight: float = 0.0,
) -> Tuple[np.ndarray, float, bool]:
    """Solve the Global Minimum Variance (GMV) portfolio optimisation problem.

    Formulation::

        min  w' Sigma w
        s.t. 1'w = 1                        (full investment)
             w_j >= min_weight  for all j   (long-only by default)
             mu'w >= mean(mu)               (EWO, if use_ewo_constraint=True)

    Attempts CLARABEL first, then falls back to SCS.  If both are infeasible
    or raise an exception the equal-weight portfolio is returned together with
    a ``feasible=False`` flag.

    Parameters
    ----------
    cov_matrix : (m, m) ndarray
        Covariance matrix.  Should be symmetric positive semi-definite.
        A small diagonal regularisation (1e-8 I) is added internally before
        passing to the solver.
    expected_returns : (m,) ndarray
        Vector of expected (or mean simulated) returns, used for the EWO
        constraint and as a fall-back mean for the feasibility check.
    use_ewo_constraint : bool, default True
        Whether to impose the expected-return floor ``mu'w >= mean(mu)``.
    min_weight : float, default 0.0
        Minimum weight per asset (0.0 gives a pure long-only constraint).

    Returns
    -------
    weights : (m,) ndarray
        Optimal portfolio weights summing to 1 with all entries >= 0.
    portfolio_variance : float
        Realised portfolio variance w'Σw.
    feasible : bool
        True if a cvxpy-optimal solution was found; False for the equal-weight
        fall-back.

    # Using cvxpy for constrained QP — Context7 confirmed
    """
    cov_matrix = np.asarray(cov_matrix, dtype=float)
    expected_returns = np.asarray(expected_returns, dtype=float)
    m = cov_matrix.shape[0]
    eq_w = np.ones(m) / m

    if m == 0:
        return eq_w, 0.0, False

    # Symmetrise and add a small diagonal nudge for numerical stability
    cov_reg = (cov_matrix + cov_matrix.T) / 2.0 + 1e-8 * np.eye(m)

    w = cp.Variable(m)
    objective = cp.Minimize(cp.quad_form(w, cp.psd_wrap(cov_reg)))
    constraints: list = [cp.sum(w) == 1.0, w >= min_weight]

    if use_ewo_constraint:
        constraints.append(
            expected_returns @ w >= float(np.mean(expected_returns))
        )

    prob = cp.Problem(objective, constraints)

    for solver in [cp.CLARABEL, cp.SCS]:
        try:
            prob.solve(solver=solver, warm_start=True)
            status = prob.status or ""
            if status in ("optimal", "optimal_inaccurate") and w.value is not None:
                weights = np.array(w.value, dtype=float)
                weights = np.clip(weights, 0.0, None)
                total = weights.sum()
                if total > 1e-12:
                    weights /= total
                    port_var = float(weights @ cov_matrix @ weights)
                    return weights, port_var, True
        except Exception:
            continue

    # Infeasible fall-back: equal weights
    port_var = float(eq_w @ cov_matrix @ eq_w)
    return eq_w, port_var, False


# ---------------------------------------------------------------------------
# Risk contribution analysis
# ---------------------------------------------------------------------------

def compute_risk_contributions(
    weights: np.ndarray,
    cov_matrix: np.ndarray,
) -> np.ndarray:
    """Compute fractional risk contributions for each asset.

    The marginal risk contribution of asset *i* is::

        RC_i = w_i * (Sigma @ w)_i / (w' Sigma w)

    The contributions sum to 1 by construction (Euler's theorem on
    homogeneous functions).

    Parameters
    ----------
    weights    : (m,) portfolio weight vector.
    cov_matrix : (m, m) covariance matrix.

    Returns
    -------
    np.ndarray of shape (m,) summing to 1.
    """
    w = np.asarray(weights, dtype=float)
    S = np.asarray(cov_matrix, dtype=float)
    marginal = S @ w
    port_var = float(w @ marginal)
    if port_var < 1e-16:
        # Degenerate zero-variance portfolio — split risk equally
        return np.ones(len(w)) / len(w)
    return w * marginal / port_var


# ---------------------------------------------------------------------------
# Convenience wrappers (clean public API)
# ---------------------------------------------------------------------------

def gmv_optimize(
    cov: np.ndarray,
    mu: np.ndarray = None,
    n_constraints: int = 3,
) -> np.ndarray:
    """Thin wrapper around :func:`solve_gmv` with a simplified signature.

    Parameters
    ----------
    cov : (m, m) ndarray  — covariance matrix.
    mu  : (m,) ndarray or None — expected returns (required for n_constraints=3).
    n_constraints : {2, 3}
        * 2 — full investment + long-only.
        * 3 — adds the EWO return floor (requires *mu*).

    Returns
    -------
    (m,) ndarray — optimal portfolio weights.
    """
    cov = np.asarray(cov, dtype=float)
    m = cov.shape[0]
    if mu is None:
        mu = np.zeros(m)
    mu = np.asarray(mu, dtype=float)
    use_ewo = (n_constraints == 3)
    weights, _, _ = solve_gmv(cov, mu, use_ewo_constraint=use_ewo)
    return weights


def portfolio_stats(weights: np.ndarray, returns: np.ndarray) -> dict:
    """Compute summary statistics for a buy-and-hold portfolio.

    Parameters
    ----------
    weights : (m,) portfolio weight vector.
    returns : (T, m) return matrix.

    Returns
    -------
    dict with keys: mean_return, std, sharpe_ratio, annualized_return,
    annualized_vol, annualized_sharpe.
    """
    w = np.asarray(weights, dtype=float)
    r = np.asarray(returns, dtype=float)
    port_r = r @ w
    raw = compute_portfolio_stats(port_r)
    # Expose 'std' as alias for 'std_return' for backward compatibility
    raw['std'] = raw['std_return']
    return raw


# ---------------------------------------------------------------------------
# Portfolio statistics
# ---------------------------------------------------------------------------

def compute_portfolio_stats(realized_returns: np.ndarray) -> dict:
    """Compute summary performance statistics from a realised daily return series.

    No risk-free rate is subtracted; the Sharpe ratio is the mean-to-volatility
    ratio of the raw return series.

    Parameters
    ----------
    realized_returns : 1-D array-like
        Daily portfolio log returns.

    Returns
    -------
    dict with keys:
        mean_return       – arithmetic mean of daily returns
        std_return        – sample standard deviation (ddof=1)
        sharpe_ratio      – mean_return / std_return
        annualized_return – mean_return × 252
        annualized_vol    – std_return × √252
        annualized_sharpe – annualized_return / annualized_vol
    """
    r = np.asarray(realized_returns, dtype=float)
    mean_r = float(np.mean(r))
    std_r = float(np.std(r, ddof=1))
    sharpe = mean_r / std_r if std_r > 1e-16 else 0.0
    ann_return = mean_r * 252.0
    ann_vol = std_r * float(np.sqrt(252.0))
    ann_sharpe = ann_return / ann_vol if ann_vol > 1e-16 else 0.0
    return {
        "mean_return": mean_r,
        "std_return": std_r,
        "sharpe_ratio": sharpe,
        "annualized_return": ann_return,
        "annualized_vol": ann_vol,
        "annualized_sharpe": ann_sharpe,
    }
