"""Shared utilities for all experiment scripts."""

import os
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')

# ---------------------------------------------------------------------------
# Regime date boundaries
# ---------------------------------------------------------------------------

REGIME_DATES: Dict[str, Tuple[str, str]] = {
    'pre_pandemic':  ('2019-04-01', '2020-02-29'),
    'pandemic':      ('2020-03-01', '2022-02-28'),
    'post_pandemic': ('2022-03-01', '2025-03-31'),
}

# ---------------------------------------------------------------------------
# Strategy display properties
# ---------------------------------------------------------------------------

STRATEGY_COLORS: Dict[str, str] = {
    'copula_cov_3constraint': 'navy',
    'data_cov_3constraint':   'crimson',
    'copula_cov_2constraint': 'darkorange',
    'eq_weights':             'green',
}

STRATEGY_LABELS: Dict[str, str] = {
    'copula_cov_3constraint': 'Copula-3C',
    'data_cov_3constraint':   'Sample-3C',
    'copula_cov_2constraint': 'Copula-2C',
    'eq_weights':             'Equal Weight',
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def ensure_results_dir() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)


def filter_by_regime(df: pd.DataFrame, regime: str) -> pd.DataFrame:
    """Filter *df* to the date range for *regime*.

    Parameters
    ----------
    df : pd.DataFrame
        Must have a DatetimeIndex.
    regime : str
        One of the keys in :data:`REGIME_DATES`, or ``'full'`` to return
        the entire DataFrame unchanged.

    Returns
    -------
    pd.DataFrame
        Row-filtered copy (or the original when *regime* == ``'full'``).
    """
    if regime == 'full':
        return df
    if regime not in REGIME_DATES:
        raise ValueError(f"Unknown regime {regime!r}. Choose from {list(REGIME_DATES)} or 'full'.")
    start, end = REGIME_DATES[regime]
    return df.loc[start:end]


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

_PANDEMIC_START = pd.Timestamp(REGIME_DATES['pandemic'][0])
_PANDEMIC_END   = pd.Timestamp(REGIME_DATES['pandemic'][1])


def _shade_pandemic(ax: plt.Axes) -> None:
    ax.axvspan(_PANDEMIC_START, _PANDEMIC_END,
               alpha=0.12, color='grey', label='Pandemic period')


def plot_cumulative_returns(
    results: Dict[str, pd.DataFrame],
    market: str,
    freq: str,
    save_path: str = None,
) -> plt.Figure:
    """Plot cumulative realised log returns for all strategies.

    A grey vertical shaded band marks the pandemic period.

    Parameters
    ----------
    results : dict
        Strategy name → backtest result DataFrame (must have ``realized_return``).
    market : str
        Market label used in the plot title.
    freq : str
        Frequency label (e.g. ``'f1'``, ``'f5'``).
    save_path : str, optional
        File path to save the figure (PNG).  If *None*, the figure is not saved.
    """
    fig, ax = plt.subplots(figsize=(12, 5))
    for strat, df in results.items():
        if 'realized_return' not in df.columns:
            continue
        cum = (1.0 + df['realized_return']).cumprod()
        label = STRATEGY_LABELS.get(strat, strat)
        color = STRATEGY_COLORS.get(strat, None)
        ax.plot(cum.index, cum.values, label=label, color=color, linewidth=1.4)

    _shade_pandemic(ax)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.set_title(f'Cumulative Returns — {market} ({freq})')
    ax.set_ylabel('Portfolio Value (base 1)')
    ax.set_xlabel('Date')
    ax.legend(loc='best', fontsize=8)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig


def plot_rolling_weights(
    backtest_result: pd.DataFrame,
    market: str,
    strategy: str,
    n_assets: int = 5,
    save_path: str = None,
) -> plt.Figure:
    """Plot stacked-area chart of the top-*n_assets* rolling portfolio weights.

    Parameters
    ----------
    backtest_result : pd.DataFrame
        Backtest output with asset-weight columns and a DatetimeIndex.
    market : str
        Market label for the plot title.
    strategy : str
        Strategy label for the plot title.
    n_assets : int
        Number of assets to show (selected by average weight, descending).
    save_path : str, optional
        If given, the figure is saved there and closed.
    """
    weight_cols = [c for c in backtest_result.columns if c.startswith('weights_')]
    if not weight_cols:
        return plt.figure()

    avg_w = backtest_result[weight_cols].mean()
    top_cols = avg_w.nlargest(min(n_assets, len(weight_cols))).index.tolist()
    weights = backtest_result[top_cols]

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.stackplot(weights.index, weights.values.T, labels=top_cols, alpha=0.75)
    _shade_pandemic(ax)
    ax.set_title(f'Rolling Portfolio Weights — {market} | {STRATEGY_LABELS.get(strategy, strategy)}')
    ax.set_ylabel('Weight')
    ax.set_xlabel('Date')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.legend(loc='upper left', fontsize=7, ncol=2)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig


# ---------------------------------------------------------------------------
# Performance summaries
# ---------------------------------------------------------------------------

_ANNUALISE = 252.0  # trading days per year


def summarize_performance(
    results: Dict[str, pd.DataFrame],
    regime: str = 'full',
) -> pd.DataFrame:
    """Build a performance table for each strategy.

    Columns: mean_return, std, sharpe_ratio, annualized_return, annualized_sharpe.

    Parameters
    ----------
    results : dict
        Strategy name → backtest result DataFrame.
    regime : str
        Filter rows to this regime before computing stats.
    """
    rows = []
    for strat, df in results.items():
        df_r = filter_by_regime(df, regime)
        if 'realized_return' not in df_r.columns or df_r.empty:
            continue
        r = df_r['realized_return'].values.astype(float)
        mn = float(np.mean(r))
        sd = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
        sharpe = mn / sd if sd > 1e-14 else 0.0
        ann_ret = float((1.0 + mn) ** _ANNUALISE - 1.0)
        ann_vol = sd * float(np.sqrt(_ANNUALISE))
        ann_sharpe = ann_ret / ann_vol if ann_vol > 1e-14 else 0.0
        rows.append({
            'strategy':          strat,
            'mean_return':       mn,
            'std':               sd,
            'sharpe_ratio':      sharpe,
            'annualized_return': ann_ret,
            'annualized_sharpe': ann_sharpe,
            'n_windows':         len(r),
        })
    return pd.DataFrame(rows).set_index('strategy')


def compute_outperformance_rate(
    results: Dict[str, pd.DataFrame],
    strategy_a: str,
    strategy_b: str,
    metric: str = 'realized_return',
) -> float:
    """Fraction of windows where strategy_a outperforms strategy_b.

    Returns a float in [0, 1], or NaN if either strategy is missing.
    """
    if strategy_a not in results or strategy_b not in results:
        return float('nan')
    da = results[strategy_a].get(metric)
    db = results[strategy_b].get(metric)
    if da is None or db is None:
        return float('nan')
    common = da.index.intersection(db.index)
    if common.empty:
        return float('nan')
    return float((da.loc[common].values > db.loc[common].values).mean())
