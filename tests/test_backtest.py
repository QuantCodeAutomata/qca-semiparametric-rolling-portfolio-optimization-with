"""Tests for the rolling backtest engine (src/backtest.py) and regime utilities."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
import pytest

from src.backtest import RollingBacktest
from exp.exp_utils import filter_by_regime


# ---------------------------------------------------------------------------
# Synthetic return data (no network calls)
# ---------------------------------------------------------------------------

RNG = np.random.default_rng(42)

_M     = 6       # number of assets
_T     = 120     # total time steps  (small for fast tests)
_W     = 60      # estimation window
_STEP  = 5       # rebalancing step

# Expected number of output columns per strategy:
#   weights_0..m-1, risk_contrib_0..m-1, realized_return, model_vol
_N_COLS = 2 * _M + 2


def _make_returns(T: int = _T, m: int = _M, seed: int = 0) -> pd.DataFrame:
    """Synthetic daily log-return DataFrame with DatetimeIndex."""
    rng = np.random.default_rng(seed)
    vals = rng.standard_normal((T, m)) * 0.01
    idx = pd.date_range('2020-01-02', periods=T, freq='B')
    return pd.DataFrame(vals, index=idx, columns=[f'A{j}' for j in range(m)])


_RETURNS = _make_returns()


# ---------------------------------------------------------------------------
# test_rolling_backtest_no_lookahead
# ---------------------------------------------------------------------------

def test_rolling_backtest_no_lookahead():
    """Weights at window t must be identical whether future data is normal or 'poisoned'.

    We poison all return rows *after* the first estimation window with an
    extreme value (1 000 ×).  The equal-weight strategy doesn't use the
    window data at all.  Weights must be identical regardless.
    """
    normal = _make_returns(seed=1)
    poisoned = normal.copy()
    poisoned.iloc[_W:] *= 1_000.0

    bt_normal   = RollingBacktest(normal,   window=_W, step=_STEP, n_sim=500)
    bt_poisoned = RollingBacktest(poisoned, window=_W, step=_STEP, n_sim=500)

    res_normal   = bt_normal.run(strategy='eq_weights')
    res_poisoned = bt_poisoned.run(strategy='eq_weights')

    # Weight columns
    w_cols = [c for c in res_normal.columns if c.startswith('weights_')]
    np.testing.assert_allclose(
        res_normal[w_cols].values,
        res_poisoned[w_cols].values,
        atol=1e-12,
        err_msg="eq_weights changed when future data was poisoned — lookahead leak!",
    )


# ---------------------------------------------------------------------------
# test_rolling_backtest_eq_weights_correct
# ---------------------------------------------------------------------------

def test_rolling_backtest_eq_weights_correct():
    """Equal-weight strategy must produce exactly 1/m for every window."""
    bt = RollingBacktest(_RETURNS, window=_W, step=_STEP, n_sim=500)
    res = bt.run(strategy='eq_weights')

    w_cols = [c for c in res.columns if c.startswith('weights_')]
    weights = res[w_cols].values
    expected = 1.0 / _M
    assert np.allclose(weights, expected, atol=1e-12), (
        f"eq_weights not exactly 1/m={expected:.6f}; "
        f"min={weights.min():.6f}, max={weights.max():.6f}"
    )


# ---------------------------------------------------------------------------
# test_rolling_backtest_output_shape
# ---------------------------------------------------------------------------

def test_rolling_backtest_output_shape():
    """Output DataFrame must have the expected number of rows and columns."""
    bt = RollingBacktest(_RETURNS, window=_W, step=_STEP, n_sim=500)
    res = bt.run(strategy='eq_weights')

    # Expected windows: how many step-sized blocks fit after the warm-up window
    expected_rows = (_T - _W) // _STEP
    assert len(res) == expected_rows, (
        f"Expected {expected_rows} rows; got {len(res)}"
    )

    # Columns: weights_j + risk_contrib_j + realized_return + model_vol
    assert res.shape[1] == _N_COLS, (
        f"Expected {_N_COLS} columns; got {res.shape[1]}: {list(res.columns)}"
    )

    # DatetimeIndex
    assert isinstance(res.index, pd.DatetimeIndex), "Index must be DatetimeIndex"

    # realized_return must be present
    assert 'realized_return' in res.columns


# ---------------------------------------------------------------------------
# test_regime_filter
# ---------------------------------------------------------------------------

def test_regime_filter():
    """filter_by_regime must correctly slice by date range."""
    idx = pd.date_range('2019-01-02', periods=1_500, freq='B')
    df = pd.DataFrame({'realized_return': np.zeros(len(idx))}, index=idx)

    # Pre-pandemic: 2019-04-01 to 2020-02-29
    pre = filter_by_regime(df, 'pre_pandemic')
    assert pre.index.min() >= pd.Timestamp('2019-04-01')
    assert pre.index.max() <= pd.Timestamp('2020-02-29')
    assert len(pre) > 0, "Pre-pandemic slice is empty"

    # Pandemic
    pan = filter_by_regime(df, 'pandemic')
    assert pan.index.min() >= pd.Timestamp('2020-03-01')
    assert pan.index.max() <= pd.Timestamp('2022-02-28')

    # 'full' returns unchanged DataFrame
    full = filter_by_regime(df, 'full')
    assert len(full) == len(df)

    # Unknown regime raises
    with pytest.raises(ValueError):
        filter_by_regime(df, 'unknown_regime')
