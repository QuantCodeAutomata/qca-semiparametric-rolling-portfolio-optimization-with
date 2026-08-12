"""
Exp 2: Benchmark Comparison of Constrained GMV Strategies

Runs all four strategies for each market × frequency combination:
  - copula_cov_3constraint  (Copula-3C)
  - data_cov_3constraint    (Sample-3C)
  - copula_cov_2constraint  (Copula-2C)
  - eq_weights              (Equal Weight)

Produces comparison tables and plots, and computes pairwise outperformance rates.
"""

import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from data.download import load_market_prices
from data.returns import compute_log_returns
from data.universe import MARKET_CONFIG
from src.backtest import RollingBacktest
from exp.exp_utils import (
    Dict, RESULTS_DIR, STRATEGY_COLORS, STRATEGY_LABELS,
    compute_outperformance_rate, ensure_results_dir,
    plot_cumulative_returns, summarize_performance,
)
from exp.config import N_SIM, REBAL_FREQS, MARKETS, N_JOBS, CACHE_RESULTS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_ALL_STRATEGIES = [
    'copula_cov_3constraint',
    'data_cov_3constraint',
    'copula_cov_2constraint',
    'eq_weights',
]


def run_exp2_market(market: str, freq: int = 1) -> Dict[str, pd.DataFrame]:
    """Run all four strategies for one market and rebalancing frequency."""
    prices = load_market_prices(market)
    returns = compute_log_returns(prices)
    window = MARKET_CONFIG[market]['window']

    logger.info("  %s f%d: %d assets, %d rows, window=%d",
                market, freq, returns.shape[1], len(returns), window)

    # Run all four strategies in a single pass so SGT fits and copula
    # simulations are computed once per window and shared across strategies.
    bt = RollingBacktest(
        returns, window=window, step=freq, n_sim=N_SIM,
        strategies=_ALL_STRATEGIES,
        n_jobs=N_JOBS, cache_results=CACHE_RESULTS,
    )
    return bt.run()  # returns dict[strategy → DataFrame]


def _outperformance_table(results: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build an n×n outperformance-rate matrix."""
    strategies = [s for s in _ALL_STRATEGIES if s in results]
    n = len(strategies)
    mat = np.full((n, n), np.nan)
    for i, sa in enumerate(strategies):
        for j, sb in enumerate(strategies):
            if i != j:
                mat[i, j] = compute_outperformance_rate(results, sa, sb)
    labels = [STRATEGY_LABELS.get(s, s) for s in strategies]
    return pd.DataFrame(mat, index=labels, columns=labels)


def plot_sharpe_comparison(
    all_perf: Dict[str, pd.DataFrame],
    save_path: str = None,
) -> plt.Figure:
    """Bar chart comparing annualised Sharpe ratios across markets and strategies."""
    records = []
    for key, perf in all_perf.items():
        for strat in perf.index:
            records.append({
                'Market/Freq': key,
                'Strategy': STRATEGY_LABELS.get(strat, strat),
                'Annualised Sharpe': perf.loc[strat, 'annualized_sharpe'],
            })
    if not records:
        return plt.figure()
    df = pd.DataFrame(records)
    fig, ax = plt.subplots(figsize=(14, 5))
    x = np.arange(len(df['Market/Freq'].unique()))
    markets = df['Market/Freq'].unique()
    strategies = df['Strategy'].unique()
    width = 0.2
    for k, strat in enumerate(strategies):
        vals = [
            df[(df['Market/Freq'] == m) & (df['Strategy'] == strat)]['Annualised Sharpe'].values
            for m in markets
        ]
        vals_flat = [v[0] if len(v) > 0 else 0.0 for v in vals]
        ax.bar(x + k * width, vals_flat, width, label=strat, alpha=0.85)
    ax.set_xticks(x + width * (len(strategies) - 1) / 2)
    ax.set_xticklabels(markets, rotation=30, ha='right')
    ax.set_ylabel('Annualised Sharpe')
    ax.set_title('Exp 2 — Annualised Sharpe by Strategy and Market')
    ax.legend(fontsize=8)
    ax.axhline(0, color='black', linewidth=0.7)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig


def main():
    ensure_results_dir()
    all_perf: Dict[str, pd.DataFrame] = {}
    outperf_tables: dict = {}

    for market in MARKETS:
        for freq in REBAL_FREQS:
            logger.info('Running exp_2: market=%s, freq=%d', market, freq)
            key = f'{market}_f{freq}'
            results = run_exp2_market(market, freq)

            # Cumulative return plot
            plot_cumulative_returns(
                results, market, f'f{freq}',
                save_path=os.path.join(RESULTS_DIR, f'exp2_cumret_{market}_f{freq}.png'),
            )
            # Performance table
            perf = summarize_performance(results, regime='full')
            perf.to_csv(os.path.join(RESULTS_DIR, f'exp2_perf_{market}_f{freq}.csv'))
            all_perf[key] = perf

            # Outperformance rates
            ot = _outperformance_table(results)
            ot.to_csv(os.path.join(RESULTS_DIR, f'exp2_outperf_{market}_f{freq}.csv'))
            outperf_tables[key] = ot

    # Consolidated Sharpe plot
    plot_sharpe_comparison(
        all_perf,
        save_path=os.path.join(RESULTS_DIR, 'exp2_sharpe_comparison.png'),
    )

    # Full performance summary
    full_summary = pd.concat(all_perf, names=['market_freq'])
    full_summary.to_csv(os.path.join(RESULTS_DIR, 'exp2_full_summary.csv'))
    logger.info('Exp 2 complete.\n%s', full_summary.to_string())
    return all_perf


if __name__ == '__main__':
    main()
