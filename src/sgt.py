"""Skewed Generalized t (SGT) distribution.

Parameterised as in Theodossiou (1998) with mean-centering (mean.cent=TRUE)
and variance adjustment (var.adj=TRUE), so that:
    E[X] = mu   and   Var[X] = sigma^2.

PDF of the base distribution (mu=0, sigma=1):

    f_0(x; lam, p, q) = p / (2 * q^(1/p) * B(1/p, q))
                        * (1 + |x|^p / (q * (1 + lam*sign(x))^p))^-(q+1/p)

With centering/scaling the full SGT PDF is:

    f_Z(z) = (v_std / sigma) * f_0(t;  lam, p, q)
    where  t = (z - mu) / sigma * v_std + m1
           m1   = E[X_0]      (first moment of f_0)
           v_std = sqrt(Var[X_0])
"""

import numpy as np
from scipy import optimize, special


class SGT:
    """Skewed Generalized t distribution with mean centering and variance adjustment.

    Parameters
    ----------
    mu : float
        Location (mean).
    sigma : float
        Scale (standard deviation).  Must be > 0.
    lam : float
        Skewness parameter in (-1, 1).
    p : float
        First shape parameter (> 0).  Controls peakedness.
    q : float
        Second shape parameter.  Must satisfy q > 2/p for variance to exist.
    """

    def __init__(self, mu: float = 0.0, sigma: float = 1.0,
                 lam: float = 0.0, p: float = 2.0, q: float = 10.0):
        self.mu = float(mu)
        self.sigma = float(sigma)
        self.lam = float(lam)
        self.p = float(p)
        self.q = float(q)

    # ------------------------------------------------------------------
    # Base-distribution helpers (mu=0, sigma=1)
    # ------------------------------------------------------------------

    @staticmethod
    def _moments(lam: float, p: float, q: float):
        """Return (m1, vstd) for the base SGT(0,1,lam,p,q).

        m1   = 2*lam*q^(1/p)*B(2/p, q-1/p) / B(1/p, q)
        m2   = (1+3*lam^2)*q^(2/p)*B(3/p, q-2/p) / B(1/p, q)
        vstd = sqrt(m2 - m1^2)

        Requires q > 2/p.
        """
        b1 = special.beta(1 / p, q)
        m1 = 2.0 * lam * q ** (1.0 / p) * special.beta(2.0 / p, q - 1.0 / p) / b1
        m2 = (1.0 + 3.0 * lam ** 2) * q ** (2.0 / p) * special.beta(3.0 / p, q - 2.0 / p) / b1
        var = m2 - m1 ** 2
        vstd = float(np.sqrt(max(var, 1e-14)))
        return float(m1), vstd

    @staticmethod
    def _base_logpdf(x: np.ndarray, lam: float, p: float, q: float) -> np.ndarray:
        log_c = np.log(p) - np.log(2.0) - np.log(q) / p - special.betaln(1.0 / p, q)
        g = 1.0 + lam * np.sign(x)
        g = np.where(np.abs(g) < 1e-10, 1e-10, g)
        log_kern = np.log1p(np.abs(x) ** p / (q * g ** p))
        return log_c - (q + 1.0 / p) * log_kern

    @staticmethod
    def _base_cdf(x: np.ndarray, lam: float, p: float, q: float) -> np.ndarray:
        """CDF of base SGT(0, 1, lam, p, q).

        Derived from the PDF integral via the substitution
        v = q·g^p / (q·g^p + |x|^p), which maps to a Beta(q, 1/p) CDF:

            F(x < 0) = (1-lam)/2 · I_y(q, 1/p),   y = q/(q + |x|^p/g^p), g=1-lam
            F(x ≥ 0) = 1 - (1+lam)/2 · I_y(q, 1/p), y = q/(q + x^p/g^p),  g=1+lam
        """
        x = np.asarray(x, dtype=float)
        out = np.empty_like(x)

        neg = x < 0.0
        if neg.any():
            xn = np.abs(x[neg])
            g = 1.0 - lam
            y = q / (q + xn ** p / g ** p)
            out[neg] = (1.0 - lam) / 2.0 * special.betainc(q, 1.0 / p, np.clip(y, 0.0, 1.0))

        pos = ~neg
        if pos.any():
            xp = x[pos]
            g = 1.0 + lam
            y = q / (q + xp ** p / g ** p)
            out[pos] = 1.0 - (1.0 + lam) / 2.0 * special.betainc(q, 1.0 / p, np.clip(y, 0.0, 1.0))

        return out

    @staticmethod
    def _base_ppf(u: np.ndarray, lam: float, p: float, q: float) -> np.ndarray:
        """PPF (quantile function) of base SGT(0, 1, lam, p, q).

        Inverts the Beta(q, 1/p) CDF representation of the SGT CDF.
        """
        u = np.asarray(u, dtype=float)
        out = np.empty_like(u)
        threshold = (1.0 - lam) / 2.0

        neg = u < threshold
        if neg.any():
            ratio = np.clip(2.0 * u[neg] / (1.0 - lam), 0.0, 1.0)
            y = special.betaincinv(q, 1.0 / p, ratio)
            out[neg] = -(1.0 - lam) * (q * (1.0 - y) / np.maximum(y, 1e-15)) ** (1.0 / p)

        pos = ~neg
        if pos.any():
            ratio = np.clip(2.0 * (1.0 - u[pos]) / (1.0 + lam), 0.0, 1.0)
            y = special.betaincinv(q, 1.0 / p, ratio)
            out[pos] = (1.0 + lam) * (q * (1.0 - y) / np.maximum(y, 1e-15)) ** (1.0 / p)

        return out

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def _standardise(self, x: np.ndarray):
        """Map x → t (the base-distribution argument)."""
        m1, vstd = self._moments(self.lam, self.p, self.q)
        t = (np.asarray(x, dtype=float) - self.mu) / self.sigma * vstd + m1
        return t, m1, vstd

    def logpdf(self, x) -> np.ndarray:
        t, _, vstd = self._standardise(x)
        return (np.log(vstd) - np.log(self.sigma)
                + self._base_logpdf(t, self.lam, self.p, self.q))

    def pdf(self, x) -> np.ndarray:
        return np.exp(self.logpdf(x))

    def cdf(self, x) -> np.ndarray:
        t, _, _ = self._standardise(x)
        return self._base_cdf(t, self.lam, self.p, self.q)

    def ppf(self, u) -> np.ndarray:
        """Quantile function: inverse of cdf."""
        m1, vstd = self._moments(self.lam, self.p, self.q)
        t = self._base_ppf(np.asarray(u, dtype=float), self.lam, self.p, self.q)
        return self.mu + self.sigma * (t - m1) / vstd

    # ------------------------------------------------------------------
    # MLE fitting
    # ------------------------------------------------------------------

    @classmethod
    def fit(cls, data) -> 'SGT':
        """Fit SGT parameters to *data* by maximum likelihood.

        Parameters
        ----------
        data : array-like
            1-D array of observations.

        Returns
        -------
        SGT
            Fitted instance.
        """
        data = np.asarray(data, dtype=float)
        if data.size == 0:
            raise ValueError("Cannot fit SGT to an empty array.")
        if data.size == 1:
            return cls(mu=data[0], sigma=1.0, lam=0.0, p=2.0, q=10.0)

        mu0 = float(np.mean(data))
        sig0 = float(np.std(data))
        sig0 = max(sig0, 1e-8)

        def _neg_ll(params):
            mu, log_sig, atanh_lam, log_p, log_qoff = params
            sigma = np.exp(log_sig)
            lam = np.tanh(atanh_lam)
            p = np.exp(log_p)
            q = 2.0 / p + np.exp(log_qoff)  # ensures q > 2/p
            try:
                m1, vstd = cls._moments(lam, p, q)
                if not (np.isfinite(m1) and np.isfinite(vstd) and vstd > 1e-12):
                    return 1e15
                t = (data - mu) / sigma * vstd + m1
                ll = np.sum(
                    np.log(vstd)
                    - np.log(sigma)
                    + cls._base_logpdf(t, lam, p, q)
                )
                return -ll if np.isfinite(ll) else 1e15
            except Exception:
                return 1e15

        x0 = [mu0, np.log(sig0), 0.0, np.log(2.0), np.log(5.0)]
        # Powell converges in ~6 outer iterations vs Nelder-Mead's ~400 for the
        # same tolerance, giving a 2-3× wall-clock speedup per window.
        res = optimize.minimize(
            _neg_ll, x0,
            method='Powell',
            options={'maxiter': 2000, 'xtol': 1e-5, 'ftol': 1e-5},
        )
        mu_f = res.x[0]
        sig_f = float(np.exp(res.x[1]))
        lam_f = float(np.clip(np.tanh(res.x[2]), -0.999, 0.999))
        p_f = float(np.clip(np.exp(res.x[3]), 0.1, 20.0))
        q_f = float(max(2.0 / p_f + np.exp(res.x[4]), 2.0 / p_f + 1e-3))
        return cls(mu_f, sig_f, lam_f, p_f, q_f)


# ---------------------------------------------------------------------------
# Module-level convenience function
# ---------------------------------------------------------------------------

def sgt_mle(data: np.ndarray) -> dict:
    """Fit SGT parameters to *data* by MLE and return them as a plain dict.

    Convenience wrapper around :meth:`SGT.fit` that returns a ``dict`` with
    keys ``mu``, ``sigma``, ``lam``, ``p``, ``q``, suitable for serialisation
    or passing to ``SGT(**params)``.

    Parameters
    ----------
    data : array-like
        1-D array of observations.

    Returns
    -------
    dict
        Fitted parameter dictionary with keys: mu, sigma, lam, p, q.
    """
    sgt = SGT.fit(np.asarray(data, dtype=float))
    return {
        "mu": sgt.mu,
        "sigma": sgt.sigma,
        "lam": sgt.lam,
        "p": sgt.p,
        "q": sgt.q,
    }

