"""
Exp 1: Semiparametric Rolling Portfolio Optimization
Main pipeline: SGT marginals + Empirical Beta Copula + GMV with 3 constraints
"""

import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd

from data.download import load_market_prices
from data.returns import compute_log_returns
from data.universe import MARKET_CONFIG
from src.backtest import RollingBacktest
from exp.exp_utils import (
    Dict, RESULTS_DIR, STRATEGY_LABELS,
    ensure_results_dir, plot_cumulative_returns, plot_rolling_weights,
    summarize_performance,
)
from exp.config import N_SIM, REBAL_FREQS, MARKETS, N_JOBS, CACHE_RESULTS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_exp1_market(market: str, freq: int = 1) -> Dict[str, pd.DataFrame]:
    """Run the main SGT+Copula+GMV pipeline for one market and rebalancing frequency.

    Parameters
    ----------
    market : str
        Market key ('US', 'IN', or 'HK').
    freq : int
        Rebalancing step size in trading days (1 = daily, 5 = weekly).

    Returns
    -------
    dict
        Mapping strategy name → backtest result DataFrame.
    """
    prices = load_market_prices(market)
    returns = compute_log_returns(prices)
    window = MARKET_CONFIG[market]['window']
    n_sim = N_SIM

    logger.info("  %s: %d assets, %d return rows, window=%d, step=%d",
                market, returns.shape[1], len(returns), window, freq)

    bt = RollingBacktest(
        returns, window=window, step=freq, n_sim=n_sim,
        n_jobs=N_JOBS, cache_results=CACHE_RESULTS,
    )
    result = bt.run(strategy='copula_cov_3constraint')

    return {'copula_cov_3constraint': result}


def summarize_exp1(all_results: dict) -> pd.DataFrame:
    """Produce a summary table across markets and frequencies.

    Parameters
    ----------
    all_results : dict
        Mapping '{market}_f{freq}' → strategy_results dict.

    Returns
    -------
    pd.DataFrame
        Multi-index (market_freq, strategy) performance table.
    """
    rows = []
    for key, strat_dict in all_results.items():
        perf = summarize_performance(strat_dict, regime='full')
        for strategy, row in perf.iterrows():
            rows.append({'market_freq': key, **row.to_dict(), 'strategy': strategy})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).set_index(['market_freq', 'strategy'])
    return df


def main():
    ensure_results_dir()
    all_results: dict = {}

    for market in MARKETS:
        for freq in REBAL_FREQS:
            logger.info('Running exp_1: market=%s, freq=%d', market, freq)
            key = f'{market}_f{freq}'
            results = run_exp1_market(market, freq)
            all_results[key] = results

            # Cumulative return plot
            plot_cumulative_returns(
                results, market, f'f{freq}',
                save_path=os.path.join(RESULTS_DIR, f'exp1_cumret_{market}_f{freq}.png'),
            )
            # Rolling weights plot
            if 'copula_cov_3constraint' in results:
                plot_rolling_weights(
                    results['copula_cov_3constraint'], market, 'copula_cov_3constraint',
                    save_path=os.path.join(RESULTS_DIR, f'exp1_weights_{market}_f{freq}.png'),
                )

    summary = summarize_exp1(all_results)
    summary.to_csv(os.path.join(RESULTS_DIR, 'exp1_summary.csv'))
    logger.info('Exp 1 complete. Summary:\n%s', summary.to_string())
    return all_results


if __name__ == '__main__':
    main()
