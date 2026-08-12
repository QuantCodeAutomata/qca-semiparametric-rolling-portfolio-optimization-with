"""Tests for the SGT distribution (src/sgt.py)."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest
from scipy import integrate

from src.sgt import SGT


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

RNG = np.random.default_rng(42)

_DEFAULT_PARAMS = dict(mu=0.001, sigma=0.02, lam=0.1, p=1.8, q=6.0)
_NORMAL_PARAMS  = dict(mu=0.0,   sigma=1.0,  lam=0.0, p=2.0, q=1_000.0)


def _make_sgt(**kw) -> SGT:
    p = dict(_DEFAULT_PARAMS)
    p.update(kw)
    return SGT(**p)


# ---------------------------------------------------------------------------
# test_sgt_pdf_integrates_to_one
# ---------------------------------------------------------------------------

def test_sgt_pdf_integrates_to_one():
    """Numerical integral of SGT PDF must equal 1 to within 1 %."""
    for params in [_DEFAULT_PARAMS, _NORMAL_PARAMS]:
        sgt = SGT(**params)
        lo = sgt.ppf(1e-5)
        hi = sgt.ppf(1.0 - 1e-5)
        area, _ = integrate.quad(sgt.pdf, float(lo), float(hi))
        assert abs(area - 1.0) < 0.01, (
            f"PDF does not integrate to 1: got {area:.6f} for params {params}"
        )


# ---------------------------------------------------------------------------
# test_sgt_mean_variance
# ---------------------------------------------------------------------------

def test_sgt_mean_variance():
    """Monte-Carlo sample mean and variance should match mu and sigma^2."""
    sgt = _make_sgt()
    u = RNG.uniform(1e-5, 1 - 1e-5, size=200_000)
    samples = sgt.ppf(u)
    assert abs(float(np.mean(samples)) - sgt.mu) < 5e-4, "Mean too far from mu"
    assert abs(float(np.std(samples)) - sgt.sigma) < 5e-4, "Std too far from sigma"


# ---------------------------------------------------------------------------
# test_sgt_cdf_monotone
# ---------------------------------------------------------------------------

def test_sgt_cdf_monotone():
    """CDF must be non-decreasing over a grid of x values."""
    sgt = _make_sgt()
    x = np.linspace(sgt.ppf(1e-4), sgt.ppf(1.0 - 1e-4), 500)
    cdf_vals = sgt.cdf(x)
    diffs = np.diff(cdf_vals)
    assert np.all(diffs >= -1e-10), (
        f"CDF is not monotone; min diff = {diffs.min():.3e}"
    )


# ---------------------------------------------------------------------------
# test_sgt_ppf_inverse_of_cdf
# ---------------------------------------------------------------------------

def test_sgt_ppf_inverse_of_cdf():
    """ppf(cdf(x)) ≈ x for a range of x values."""
    sgt = _make_sgt()
    x_orig = np.linspace(sgt.ppf(0.01), sgt.ppf(0.99), 100)
    x_back = sgt.ppf(sgt.cdf(x_orig))
    max_err = float(np.max(np.abs(x_back - x_orig)))
    assert max_err < 1e-5, f"ppf(cdf(x)) != x; max error = {max_err:.3e}"


# ---------------------------------------------------------------------------
# test_sgt_mle_converges
# ---------------------------------------------------------------------------

def test_sgt_mle_converges():
    """MLE fit on SGT-simulated data should recover parameters approximately."""
    true = SGT(mu=0.0, sigma=0.02, lam=0.05, p=1.8, q=6.0)
    u = RNG.uniform(1e-5, 1.0 - 1e-5, size=2_000)
    data = true.ppf(u)

    fitted = SGT.fit(data)

    # Loose checks: within reasonable MLE estimation error for n=2000
    assert abs(fitted.mu - true.mu) < 0.01,     f"mu too far: {fitted.mu:.4f} vs {true.mu}"
    assert abs(fitted.sigma - true.sigma) < 0.01, f"sigma too far: {fitted.sigma:.4f} vs {true.sigma}"
    assert -1.0 < fitted.lam < 1.0,              f"lam out of bounds: {fitted.lam}"
    assert fitted.p > 0.0,                        f"p must be positive: {fitted.p}"
    assert fitted.q > 2.0 / fitted.p,            f"q must be > 2/p: q={fitted.q}, 2/p={2/fitted.p}"


# ---------------------------------------------------------------------------
# test_sgt_edge_cases
# ---------------------------------------------------------------------------

def test_sgt_edge_cases():
    """Empty array raises ValueError; single value returns a valid SGT."""
    with pytest.raises(ValueError, match='empty'):
        SGT.fit(np.array([]))

    single = SGT.fit(np.array([0.005]))
    assert isinstance(single, SGT)
    assert np.isfinite(single.mu)


# ---------------------------------------------------------------------------
# test_sgt_parameters_valid_after_fit
# ---------------------------------------------------------------------------

def test_sgt_parameters_valid_after_fit():
    """All constraints on fitted parameters must hold."""
    data = RNG.standard_normal(500) * 0.01
    sgt = SGT.fit(data)

    assert sgt.sigma > 0.0,               f"sigma={sgt.sigma} must be positive"
    assert -1.0 < sgt.lam < 1.0,          f"lam={sgt.lam} must be in (-1, 1)"
    assert sgt.p > 0.0,                   f"p={sgt.p} must be positive"
    assert sgt.q > 2.0 / sgt.p,           (
        f"q={sgt.q} must be > 2/p={2/sgt.p:.4f}"
    )
    # CDF must return finite values in [0, 1]
    x_test = np.array([sgt.mu - 2*sgt.sigma, sgt.mu, sgt.mu + 2*sgt.sigma])
    cdf_vals = sgt.cdf(x_test)
    assert np.all(np.isfinite(cdf_vals)),  "CDF returned non-finite values"
    assert np.all(cdf_vals >= 0.0),        "CDF returned negative values"
    assert np.all(cdf_vals <= 1.0),        "CDF returned values > 1"
