"""
Exp 5: Crisis-Regime Evaluation (Pre / Pandemic / Post-Pandemic)

Partitions backtest windows into three labelled regimes and computes
strategy-level performance statistics for each sub-period.

Regime boundaries
-----------------
* Pre-pandemic  : 2019-04-01 – 2020-02-29
* Pandemic      : 2020-03-01 – 2022-02-28
* Post-pandemic : 2022-03-01 – 2025-03-31

Outputs
-------
* results/exp5_regime_perf_<market>_f<freq>.csv — regime × strategy table.
* results/exp5_regime_cumret_<market>_f<freq>.png — cumulative returns
  with shaded regime bands.
* results/exp5_regime_sharpe_heatmap.png — Sharpe ratio heatmap.
* results/exp5_summary.csv — consolidated table.
"""

import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from data.download import load_market_prices
from data.returns import compute_log_returns
from data.universe import MARKET_CONFIG
from src.backtest import RollingBacktest
from exp.exp_utils import (
    Dict, REGIME_DATES, RESULTS_DIR, STRATEGY_COLORS, STRATEGY_LABELS,
    ensure_results_dir, filter_by_regime, summarize_performance,
)
from exp.config import MARKETS, REBAL_FREQS, N_SIM, N_JOBS, CACHE_RESULTS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_REGIMES = ['pre_pandemic', 'pandemic', 'post_pandemic', 'full']
_REGIME_LABELS = {
    'pre_pandemic':  'Pre-Pandemic',
    'pandemic':      'Pandemic',
    'post_pandemic': 'Post-Pandemic',
    'full':          'Full Period',
}
_REGIME_COLORS = {
    'pre_pandemic':  '#aec6cf',
    'pandemic':      '#ffb347',
    'post_pandemic': '#77dd77',
}

_STRATEGIES = [
    'copula_cov_3constraint',
    'data_cov_3constraint',
    'eq_weights',
]


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_regime_cumret(
    results: Dict[str, pd.DataFrame],
    market: str,
    freq: str,
    save_path: str = None,
) -> plt.Figure:
    """Cumulative return plot with coloured vertical bands for each regime."""
    fig, ax = plt.subplots(figsize=(13, 5))

    # Shade regime bands
    for regime, (rs, re) in REGIME_DATES.items():
        color = _REGIME_COLORS.get(regime, 'grey')
        ax.axvspan(pd.Timestamp(rs), pd.Timestamp(re),
                   alpha=0.15, color=color,
                   label=_REGIME_LABELS[regime])

    for strat, df in results.items():
        if 'realized_return' not in df.columns:
            continue
        cum = (1.0 + df['realized_return']).cumprod()
        ax.plot(cum.index, cum.values,
                label=STRATEGY_LABELS.get(strat, strat),
                color=STRATEGY_COLORS.get(strat, None),
                linewidth=1.4)

    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.set_title(f'Exp 5: Regime Analysis — {market} ({freq})')
    ax.set_ylabel('Portfolio Value')
    ax.set_xlabel('Date')
    ax.legend(loc='upper left', fontsize=7, ncol=2)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig


def plot_sharpe_heatmap(
    regime_perf: pd.DataFrame,
    save_path: str = None,
) -> plt.Figure:
    """Heatmap of annualised Sharpe ratios: (regime × strategy) rows per market."""
    if regime_perf.empty:
        return plt.figure()
    try:
        pivot = regime_perf.pivot_table(
            values='annualized_sharpe',
            index=['market_freq', 'regime'],
            columns='strategy',
        )
        fig, ax = plt.subplots(figsize=(max(8, len(pivot.columns) * 2), max(6, len(pivot) * 0.4)))
        sns.heatmap(pivot, annot=True, fmt='.2f', cmap='RdYlGn', center=0,
                    linewidths=0.4, ax=ax)
        ax.set_title('Exp 5 — Annualised Sharpe by Regime and Strategy')
        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150)
            plt.close(fig)
        return fig
    except Exception as exc:
        logger.warning("Heatmap failed: %s", exc)
        return plt.figure()


# ---------------------------------------------------------------------------
# Per-market runner
# ---------------------------------------------------------------------------

def run_exp5_market(market: str, freq: int) -> tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """Run backtest and compute per-regime statistics."""
    prices = load_market_prices(market)
    returns = compute_log_returns(prices)
    window = MARKET_CONFIG[market]['window']
    bt = RollingBacktest(
        returns, window=window, step=freq, n_sim=N_SIM,
        strategies=_STRATEGIES,
        n_jobs=N_JOBS, cache_results=CACHE_RESULTS,
    )
    logger.info('  %s f%d: running %d strategies in one pass', market, freq, len(_STRATEGIES))
    results: Dict[str, pd.DataFrame] = bt.run()  # dict[strategy → DataFrame]

    # Compute performance per regime
    rows = []
    for regime in _REGIMES:
        perf = summarize_performance(results, regime=regime)
        for strat, row in perf.iterrows():
            rows.append({
                'market': market,
                'freq': freq,
                'market_freq': f'{market}_f{freq}',
                'regime': regime,
                'strategy': strat,
                **row.to_dict(),
            })
    regime_df = pd.DataFrame(rows)
    return results, regime_df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ensure_results_dir()
    all_regime_rows = []

    for market in MARKETS:
        for freq in REBAL_FREQS:
            logger.info('Running exp_5: market=%s, freq=%d', market, freq)
            results, regime_df = run_exp5_market(market, freq)

            regime_df.to_csv(
                os.path.join(RESULTS_DIR, f'exp5_regime_perf_{market}_f{freq}.csv'),
                index=False,
            )
            all_regime_rows.append(regime_df)

            # Cumulative return with regime bands
            plot_regime_cumret(
                results, market, f'f{freq}',
                save_path=os.path.join(RESULTS_DIR,
                                       f'exp5_regime_cumret_{market}_f{freq}.png'),
            )

    summary = pd.concat(all_regime_rows, ignore_index=True)
    summary.to_csv(os.path.join(RESULTS_DIR, 'exp5_summary.csv'), index=False)

    # Sharpe heatmap across all markets/regimes
    plot_sharpe_heatmap(
        summary[summary['regime'] != 'full'],
        save_path=os.path.join(RESULTS_DIR, 'exp5_regime_sharpe_heatmap.png'),
    )
    logger.info('Exp 5 complete.\n%s', summary.head(20).to_string())
    return summary


if __name__ == '__main__':
    main()
