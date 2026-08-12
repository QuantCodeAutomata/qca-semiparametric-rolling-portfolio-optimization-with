"""Copula implementations for multivariate dependence modelling.

Three families are provided:

* EmpiricalBetaCopula — non-parametric, rank-based Beta mixture (Segers et al. 2017).
* GaussianCopula      — parametric normal copula; correlation estimated via normal scores.
* StudentTCopula      — parametric t copula with fixed or estimated degrees of freedom.

All classes expose a consistent `fit(data)` / `simulate(n_samples, rng)` API.
"""

import numpy as np
from scipy import stats, optimize


# ---------------------------------------------------------------------------
# Empirical Beta Copula
# ---------------------------------------------------------------------------

class EmpiricalBetaCopula:
    """Non-parametric copula based on rank-order Beta kernel smoothing.

    Simulation algorithm (Segers et al. 2017):
    1. Pick a random observation index k ~ Uniform{0 … n-1}.
    2. For each variable j draw U_j ~ Beta(r_{kj}, n + 1 - r_{kj})
       where r_{kj} is the rank (1-based) of the k-th observation of variable j.

    The marginals of the simulated U are approximately Uniform(0,1) for
    all sample sizes and converge to exact uniforms as n → ∞.
    """

    def __init__(self):
        self.ranks_: np.ndarray | None = None
        self.n_: int | None = None
        self.m_: int | None = None

    def fit(self, data: np.ndarray) -> 'EmpiricalBetaCopula':
        """Compute and store 1-based ranks from *data* (n_obs × n_vars).

        The copula representation is based solely on the rank matrix, so
        the marginal distributions of *data* are irrelevant.
        """
        data = np.asarray(data, dtype=float)
        if data.ndim == 1:
            data = data[:, None]
        n, m = data.shape
        ranks = np.column_stack(
            [stats.rankdata(data[:, j]) for j in range(m)]
        ).astype(float)
        self.ranks_ = ranks
        self.n_ = n
        self.m_ = m
        return self

    def simulate(self, n_samples: int, rng=None) -> np.ndarray:
        """Draw *n_samples* rows from the fitted empirical beta copula.

        Parameters
        ----------
        n_samples : int
            Number of rows to generate.
        rng : numpy Generator, optional
            Random number generator; defaults to ``np.random.default_rng()``.

        Returns
        -------
        np.ndarray of shape (n_samples, m) with values in (0, 1).
        """
        if self.ranks_ is None:
            raise RuntimeError("Call fit() before simulate().")
        if rng is None:
            rng = np.random.default_rng()
        idx = rng.integers(0, self.n_, size=n_samples)
        sel = self.ranks_[idx]                           # (n_samples, m)
        u = rng.beta(sel, self.n_ + 1.0 - sel)          # vectorised Beta sampling
        return u


# ---------------------------------------------------------------------------
# Gaussian Copula
# ---------------------------------------------------------------------------

class GaussianCopula:
    """Parametric Gaussian copula.

    Fitting: transform pseudo-uniforms to normal scores via Φ⁻¹ and estimate
    the Pearson correlation matrix (clipped to be positive semi-definite).

    Simulation: draw from multivariate Normal with that correlation, then
    apply Φ to return values in (0, 1).
    """

    def __init__(self):
        self.corr_: np.ndarray | None = None
        self.m_: int | None = None

    @staticmethod
    def _uniforms_to_scores(u: np.ndarray) -> np.ndarray:
        u_clipped = np.clip(u, 1e-6, 1.0 - 1e-6)
        return stats.norm.ppf(u_clipped)

    @staticmethod
    def _make_psd(A: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        """Nearest positive-definite matrix via eigenvalue clipping."""
        A = (A + A.T) / 2.0
        eigvals, eigvecs = np.linalg.eigh(A)
        eigvals = np.maximum(eigvals, eps)
        return eigvecs @ np.diag(eigvals) @ eigvecs.T

    def fit(self, data: np.ndarray) -> 'GaussianCopula':
        """Fit correlation from *data* (n_obs × n_vars) of pseudo-uniforms."""
        data = np.asarray(data, dtype=float)
        z = self._uniforms_to_scores(data)
        corr = np.corrcoef(z.T)
        self.corr_ = self._make_psd(corr)
        self.m_ = data.shape[1]
        return self

    def simulate(self, n_samples: int, rng=None) -> np.ndarray:
        if self.corr_ is None:
            raise RuntimeError("Call fit() before simulate().")
        if rng is None:
            rng = np.random.default_rng()
        z = rng.multivariate_normal(np.zeros(self.m_), self.corr_, size=n_samples)
        return stats.norm.cdf(z)


# ---------------------------------------------------------------------------
# Student-t Copula
# ---------------------------------------------------------------------------

class StudentTCopula:
    """Parametric Student-t copula with estimated degrees of freedom.

    Fitting:
    1. Transform pseudo-uniforms to t-scores using the marginal t_{df} ppf.
    2. Estimate the correlation matrix from t-scores.
    3. Select df by maximising the copula log-likelihood on a grid.

    Simulation: multivariate t-distribution → apply t CDF component-wise.
    """

    # Grid searched over for df estimation
    _DF_GRID = [3, 4, 5, 6, 8, 10, 15, 20, 30]

    def __init__(self, df: float | None = None):
        self.df_: float | None = df
        self.corr_: np.ndarray | None = None
        self.m_: int | None = None

    @staticmethod
    def _t_scores(u: np.ndarray, df: float) -> np.ndarray:
        return stats.t.ppf(np.clip(u, 1e-6, 1.0 - 1e-6), df=df)

    @staticmethod
    def _make_psd(A: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        A = (A + A.T) / 2.0
        vals, vecs = np.linalg.eigh(A)
        return vecs @ np.diag(np.maximum(vals, eps)) @ vecs.T

    def _t_copula_loglik(self, u: np.ndarray, df: float) -> float:
        t = self._t_scores(u, df)
        corr = np.corrcoef(t.T)
        corr = self._make_psd(corr)
        n, m = t.shape
        try:
            sign, logdet = np.linalg.slogdet(corr)
            if sign <= 0:
                return -np.inf
            corr_inv = np.linalg.inv(corr)
        except np.linalg.LinAlgError:
            return -np.inf
        ll = 0.0
        for i in range(n):
            ti = t[i]
            quad = float(ti @ corr_inv @ ti)
            ll += (
                np.log(special_t_pdf(ti, df, corr_inv, logdet, m))
                - np.sum(stats.t.logpdf(ti, df=df))
            )
        return ll

    def fit(self, data: np.ndarray) -> 'StudentTCopula':
        """Fit t-copula to *data* (pseudo-uniforms, n_obs × n_vars)."""
        data = np.asarray(data, dtype=float)
        self.m_ = data.shape[1]

        if self.df_ is None:
            # Grid search over candidate dfs
            best_df, best_ll = 5.0, -np.inf
            for df_cand in self._DF_GRID:
                try:
                    ll = self._t_copula_loglik(data, float(df_cand))
                    if ll > best_ll:
                        best_ll = ll
                        best_df = float(df_cand)
                except Exception:
                    pass
            self.df_ = best_df

        t_scores = self._t_scores(data, self.df_)
        corr = np.corrcoef(t_scores.T)
        self.corr_ = self._make_psd(corr)
        return self

    def simulate(self, n_samples: int, rng=None) -> np.ndarray:
        if self.corr_ is None:
            raise RuntimeError("Call fit() before simulate().")
        if rng is None:
            rng = np.random.default_rng()
        # Draw from multivariate t via Normal / chi-squared decomposition
        z = rng.multivariate_normal(np.zeros(self.m_), self.corr_, size=n_samples)
        chi2 = rng.chisquare(df=self.df_, size=(n_samples, 1))
        t_draws = z / np.sqrt(chi2 / self.df_)
        return stats.t.cdf(t_draws, df=self.df_)


# ---------------------------------------------------------------------------
# Internal helper for t-copula log-likelihood
# ---------------------------------------------------------------------------

def special_t_pdf(t_vec: np.ndarray, df: float,
                  corr_inv: np.ndarray, logdet: float, m: int) -> float:
    """Multivariate t density evaluated at *t_vec*."""
    from scipy.special import gammaln
    quad = float(t_vec @ corr_inv @ t_vec)
    log_num = gammaln((df + m) / 2.0)
    log_den = (
        gammaln(df / 2.0)
        + (m / 2.0) * np.log(df * np.pi)
        + 0.5 * logdet
        + ((df + m) / 2.0) * np.log(1.0 + quad / df)
    )
    return float(np.exp(log_num - log_den))
