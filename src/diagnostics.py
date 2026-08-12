"""Statistical diagnostics for the semiparametric portfolio optimisation project.

Functions
---------
test_multivariate_normality_energy
    Energy-based two-sample test for multivariate normality (Székely & Rizzo 2005).
test_sgt_ad_goodness_of_fit
    Anderson-Darling goodness-of-fit test for a fitted SGT distribution.
compute_descriptive_stats
    Descriptive statistics (mean, std, skewness, kurtosis, min, max) per asset.
compute_rolling_sgt_params
    Rolling SGT MLE parameters for the first asset in a return DataFrame.
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Tuple

from src.sgt import SGT, sgt_mle


# ---------------------------------------------------------------------------
# Multivariate normality test (energy statistic)
# ---------------------------------------------------------------------------

def test_multivariate_normality_energy(returns: np.ndarray) -> dict:
    """Energy-based multivariate normality test (Székely & Rizzo 2005).

    Tests H₀: the distribution is multivariate normal with unknown mean and
    covariance.  The procedure is:

    1. Standardise the data to approximately N(0, I_p) via the sample Cholesky
       decomposition.
    2. Draw a reference sample Y of the same size from N(0, I_p).
    3. Compute the two-sample energy distance between the standardised data Z
       and the reference Y::

           E_n = n * (2·mean(||Z_i - Y_j||) - mean(||Z_i - Z_j||)
                      - mean(||Y_i - Y_j||))

    4. Obtain an approximate p-value via a permutation test (B = 199
       permutations of the pooled sample {Z, Y}).

    For large n the data are sub-sampled to ``n_use = 500`` observations to
    keep pairwise-distance computation tractable.

    Parameters
    ----------
    returns : (n, p) ndarray
        Multivariate return matrix.  Rows are observations, columns are assets.

    Returns
    -------
    dict with keys:
        statistic : float — observed energy statistic (scaled by n).
        p_value   : float — permutation p-value; (count + 1) / (B + 1).

    # Custom — Context7 found no library equivalent for exact energy test
    """
    returns = np.asarray(returns, dtype=float)
    n, p = returns.shape
    rng = np.random.default_rng(42)

    # --- Standardise ---
    mu_hat = returns.mean(axis=0)
    cov_hat = np.cov(returns.T)
    # Handle scalar case (p == 1)
    if p == 1:
        cov_hat = np.atleast_2d(cov_hat)
    try:
        L = np.linalg.cholesky(cov_hat + 1e-8 * np.eye(p))
        Z = np.linalg.solve(L.T, (returns - mu_hat).T).T   # (n, p)
    except np.linalg.LinAlgError:
        std = np.std(returns, axis=0, ddof=1)
        std = np.where(std < 1e-10, 1.0, std)
        Z = (returns - mu_hat) / std

    # --- Sub-sample for computational tractability ---
    n_use = min(n, 500)
    if n > n_use:
        idx = rng.choice(n, n_use, replace=False)
        Z = Z[idx]

    n_z = len(Z)
    Y = rng.standard_normal((n_z, p))   # reference from N(0, I_p)

    def _energy(A: np.ndarray, B: np.ndarray) -> float:
        """Biased energy distance estimator between sample sets A and B."""
        # Pairwise norms via broadcasting — O(nA * nB * p)
        cross   = np.mean(np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2))
        within_A = np.mean(np.linalg.norm(A[:, None, :] - A[None, :, :], axis=2))
        within_B = np.mean(np.linalg.norm(B[:, None, :] - B[None, :, :], axis=2))
        return float(2.0 * cross - within_A - within_B)

    T_obs = n_z * _energy(Z, Y)

    # --- Permutation test: pool Z and Y, permute, re-split ---
    W = np.vstack([Z, Y])   # (2 * n_z, p)
    n_pool = len(W)
    B_perm = 199
    T_perm = np.empty(B_perm)
    for b in range(B_perm):
        perm = rng.permutation(n_pool)
        A_b = W[perm[:n_z]]
        B_b = W[perm[n_z:]]
        T_perm[b] = n_z * _energy(A_b, B_b)

    # +1 in numerator and denominator avoids p-value = 0
    p_value = (float(np.sum(T_perm >= T_obs)) + 1.0) / (B_perm + 1.0)
    return {"statistic": float(T_obs), "p_value": p_value}


# ---------------------------------------------------------------------------
# SGT goodness-of-fit (Anderson-Darling)
# ---------------------------------------------------------------------------

def test_sgt_ad_goodness_of_fit(returns: np.ndarray, sgt_params: dict) -> dict:
    """Anderson-Darling goodness-of-fit test for a fitted SGT distribution.

    Uses the probability integral transform (PIT):

    1. Apply the fitted SGT CDF to the observed returns to obtain
       pseudo-uniforms  u_i = F_SGT(x_i; θ).
    2. Apply the standard-normal quantile function:  z_i = Φ⁻¹(u_i).
    3. Under H₀ (correct SGT fit), z_i should be i.i.d. N(0, 1).
    4. Apply the Anderson-Darling test for normality (``scipy.stats.anderson``).

    The p-value is interpolated from the five tabulated significance levels
    returned by :func:`scipy.stats.anderson` (15 %, 10 %, 5 %, 2.5 %, 1 %).

    Parameters
    ----------
    returns    : 1-D array of observed log returns for a single asset.
    sgt_params : Dict with keys ``mu, sigma, lam, p, q`` (output of
                 :func:`sgt_mle` or :meth:`SGT.fit`).

    Returns
    -------
    dict with keys:
        statistic : float — Anderson-Darling A² statistic.
        p_value   : float — approximate p-value (interpolated).
    """
    returns = np.asarray(returns, dtype=float)

    # --- Probability integral transform ---
    sgt = SGT(**sgt_params)
    u = sgt.cdf(returns)
    u = np.clip(u, 1e-10, 1.0 - 1e-10)

    # --- Transform to standard normal scores ---
    z = stats.norm.ppf(u)
    z = z[np.isfinite(z)]   # guard against any remaining ±inf

    if len(z) < 4:
        return {"statistic": float("nan"), "p_value": float("nan")}

    # --- Anderson-Darling test for N(0,1) ---
    ad_result = stats.anderson(z, dist="norm")
    stat = float(ad_result.statistic)
    cv = ad_result.critical_values          # at 15%, 10%, 5%, 2.5%, 1%
    sig_levels = [0.15, 0.10, 0.05, 0.025, 0.01]

    # Interpolate p-value between adjacent tabulated critical values
    if stat <= cv[0]:
        p_value = sig_levels[0]
    elif stat >= cv[-1]:
        p_value = sig_levels[-1]
    else:
        p_value = sig_levels[0]             # fall-back (overwritten below)
        for i in range(len(cv) - 1):
            if cv[i] <= stat <= cv[i + 1]:
                frac = (stat - cv[i]) / (cv[i + 1] - cv[i])
                p_value = sig_levels[i] - frac * (sig_levels[i] - sig_levels[i + 1])
                break

    return {"statistic": stat, "p_value": float(p_value)}


# ---------------------------------------------------------------------------
# Descriptive statistics
# ---------------------------------------------------------------------------

def compute_descriptive_stats(returns: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive statistics for each asset.

    Parameters
    ----------
    returns : (T, m) DataFrame of log returns.

    Returns
    -------
    pd.DataFrame
        One row per asset (indexed by column name of *returns*) with columns:
        ``mean, std, skewness, kurtosis, min, max``.
    """
    desc = pd.DataFrame(index=returns.columns)
    desc["mean"]     = returns.mean()
    desc["std"]      = returns.std(ddof=1)
    desc["skewness"] = returns.apply(stats.skew)
    desc["kurtosis"] = returns.apply(stats.kurtosis)   # excess kurtosis
    desc["min"]      = returns.min()
    desc["max"]      = returns.max()
    return desc


# ---------------------------------------------------------------------------
# Rolling SGT parameters
# ---------------------------------------------------------------------------

def compute_rolling_sgt_params(
    returns: pd.DataFrame,
    window: int,
    step: int = 1,
) -> pd.DataFrame:
    """Compute rolling SGT parameters for the first asset in *returns*.

    At each step the SGT distribution is fitted by MLE to the ``window``
    most recent observations.  The resulting parameter time series can be
    used to study parameter stability and to diagnose non-stationarity.

    Parameters
    ----------
    returns : (T, m) DataFrame of log returns.  Only the first column is used.
    window  : Estimation-window length in rows.
    step    : Number of rows to advance between consecutive fits.
              ``step=1`` gives a fully rolling estimate; ``step=window`` gives
              non-overlapping blocks.

    Returns
    -------
    pd.DataFrame
        Indexed by the date of the last observation in each window.  Columns:
        ``mu, sigma, lam, p, q``.  Rows where fitting failed are omitted.
    """
    col = returns.iloc[:, 0]   # first asset
    T = len(col)
    data_arr = col.values.astype(float)
    dates = returns.index

    records: list = []
    for t in range(window, T + 1, step):
        window_data = data_arr[t - window: t]
        date = dates[t - 1]   # date of the last observation in the window
        try:
            params = sgt_mle(window_data)
            params["date"] = date
            records.append(params)
        except Exception:
            # Skip windows where MLE fails to converge
            pass

    if not records:
        return pd.DataFrame(columns=["mu", "sigma", "lam", "p", "q"])

    df = pd.DataFrame(records).set_index("date")
    df.index.name = "date"
    return df[["mu", "sigma", "lam", "p", "q"]]
