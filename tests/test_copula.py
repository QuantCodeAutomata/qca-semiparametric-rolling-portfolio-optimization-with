"""Tests for copula implementations (src/copula.py)."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest
from scipy import stats

from src.copula import EmpiricalBetaCopula, GaussianCopula, StudentTCopula


# ---------------------------------------------------------------------------
# Shared synthetic data
# ---------------------------------------------------------------------------

RNG = np.random.default_rng(42)

_N_OBS    = 300       # training observations
_N_SIM    = 20_000    # simulation samples for margin checks
_N_ASSETS = 4
_ALPHA    = 0.01      # KS test significance level


def _make_training_data(seed: int = 0) -> np.ndarray:
    """Correlated multivariate normal pseudo-data."""
    rng = np.random.default_rng(seed)
    L = np.eye(_N_ASSETS)
    L[1, 0] = 0.6
    L[2, 0] = 0.3
    L[2, 1] = 0.4
    cov = L @ L.T
    return rng.multivariate_normal(np.zeros(_N_ASSETS), cov, size=_N_OBS)


_TRAIN = _make_training_data(seed=7)


# ---------------------------------------------------------------------------
# Helper: check approximate uniformity of margins via KS test
# ---------------------------------------------------------------------------

def _margins_are_uniform(u: np.ndarray, alpha: float = _ALPHA) -> bool:
    """Return True if all marginal KS tests fail to reject uniformity at *alpha*."""
    for j in range(u.shape[1]):
        ks_stat, p_val = stats.kstest(u[:, j], 'uniform')
        if p_val < alpha:
            return False
    return True


# ---------------------------------------------------------------------------
# EmpiricalBetaCopula
# ---------------------------------------------------------------------------

class TestEmpiricalBetaCopula:

    def test_shape(self):
        """Simulated output must have shape (n_samples, m)."""
        cop = EmpiricalBetaCopula().fit(_TRAIN)
        u = cop.simulate(500, rng=np.random.default_rng(0))
        assert u.shape == (500, _N_ASSETS), f"Wrong shape: {u.shape}"

    def test_range(self):
        """All simulated values must be in (0, 1)."""
        cop = EmpiricalBetaCopula().fit(_TRAIN)
        u = cop.simulate(_N_SIM, rng=np.random.default_rng(1))
        assert np.all(u > 0.0) and np.all(u < 1.0), "Values outside (0, 1)"

    def test_uniform_margins(self):
        """Simulated margins should not reject uniformity at 1 % significance."""
        cop = EmpiricalBetaCopula().fit(_TRAIN)
        u = cop.simulate(_N_SIM, rng=np.random.default_rng(2))
        assert _margins_are_uniform(u), (
            "EmpiricalBetaCopula margins failed KS uniformity test"
        )

    def test_reproducibility(self):
        """Same RNG seed must give identical output."""
        cop = EmpiricalBetaCopula().fit(_TRAIN)
        u1 = cop.simulate(200, rng=np.random.default_rng(99))
        u2 = cop.simulate(200, rng=np.random.default_rng(99))
        assert np.allclose(u1, u2), "Simulation not reproducible with same seed"


# ---------------------------------------------------------------------------
# GaussianCopula
# ---------------------------------------------------------------------------

class TestGaussianCopula:

    def _fit_on_uniforms(self) -> GaussianCopula:
        # Convert training data to pseudo-uniforms via rank-based transform
        n, m = _TRAIN.shape
        u = np.column_stack([
            stats.rankdata(_TRAIN[:, j]) / (n + 1) for j in range(m)
        ])
        return GaussianCopula().fit(u)

    def test_shape(self):
        cop = self._fit_on_uniforms()
        u = cop.simulate(300, rng=np.random.default_rng(10))
        assert u.shape == (300, _N_ASSETS)

    def test_range(self):
        cop = self._fit_on_uniforms()
        u = cop.simulate(_N_SIM, rng=np.random.default_rng(11))
        assert np.all(u > 0.0) and np.all(u < 1.0)

    def test_uniform_margins(self):
        cop = self._fit_on_uniforms()
        u = cop.simulate(_N_SIM, rng=np.random.default_rng(12))
        assert _margins_are_uniform(u), (
            "GaussianCopula margins failed KS uniformity test"
        )

    def test_reproducibility(self):
        cop = self._fit_on_uniforms()
        u1 = cop.simulate(100, rng=np.random.default_rng(55))
        u2 = cop.simulate(100, rng=np.random.default_rng(55))
        assert np.allclose(u1, u2)


# ---------------------------------------------------------------------------
# StudentTCopula
# ---------------------------------------------------------------------------

class TestStudentTCopula:

    def _fit_on_uniforms(self, df: float | None = 5.0) -> StudentTCopula:
        n, m = _TRAIN.shape
        u = np.column_stack([
            stats.rankdata(_TRAIN[:, j]) / (n + 1) for j in range(m)
        ])
        return StudentTCopula(df=df).fit(u)

    def test_shape(self):
        cop = self._fit_on_uniforms()
        u = cop.simulate(400, rng=np.random.default_rng(20))
        assert u.shape == (400, _N_ASSETS)

    def test_range(self):
        cop = self._fit_on_uniforms()
        u = cop.simulate(_N_SIM, rng=np.random.default_rng(21))
        assert np.all(u > 0.0) and np.all(u < 1.0)

    def test_uniform_margins(self):
        """t-copula margins should be approximately uniform."""
        cop = self._fit_on_uniforms()
        u = cop.simulate(_N_SIM, rng=np.random.default_rng(22))
        assert _margins_are_uniform(u), (
            "StudentTCopula margins failed KS uniformity test"
        )

    def test_reproducibility(self):
        cop = self._fit_on_uniforms()
        u1 = cop.simulate(100, rng=np.random.default_rng(77))
        u2 = cop.simulate(100, rng=np.random.default_rng(77))
        assert np.allclose(u1, u2)
