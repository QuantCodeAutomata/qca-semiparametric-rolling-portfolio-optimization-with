"""
Exp 4: Copula-Family Robustness Comparison

Compares three copula families — Empirical Beta, Gaussian, and Student-t —
using the same SGT marginals and GMV-3C optimiser.  The portfolio weights
distribution and realised Sharpe ratio are compared across copulas.

Outputs
-------
* results/exp4_cumret_<market>_f<freq>.png   — cumulative return plots.
* results/exp4_sharpe_copulas.png            — consolidated Sharpe bar chart.
* results/exp4_weights_dist_<market>.png     — weight-distribution box-plots.
* results/exp4_summary.csv                   — full performance table.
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
from joblib import Parallel, delayed
from scipy import stats as scipy_stats

from data.download import load_market_prices
from data.returns import compute_log_returns
from data.universe import MARKET_CONFIG
from src.backtest import RollingBacktest, _fit_single_asset_sgt
from src.copula import EmpiricalBetaCopula, GaussianCopula, StudentTCopula
from src.optimizer import gmv_optimize
from src.sgt import SGT
from exp.exp_utils import (
    Dict, RESULTS_DIR, ensure_results_dir,
    plot_cumulative_returns, summarize_performance,
)
from exp.config import MARKETS, REBAL_FREQS, N_SIM, N_JOBS, CACHE_RESULTS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_COPULA_LABELS = {
    'empirical_beta': 'Empirical Beta',
    'gaussian':       'Gaussian',
    'student_t':      'Student-t',
}
_COPULA_COLORS = {
    'empirical_beta': 'navy',
    'gaussian':       'darkorange',
    'student_t':      'crimson',
}


# ---------------------------------------------------------------------------
# Custom backtest for arbitrary copula family
# ---------------------------------------------------------------------------

class CopulaBacktest:
    """Rolling-window backtest for arbitrary copula families.

    Shares the same paper-faithful methodology as ``RollingBacktest`` but
    exposes the copula family as a constructor argument so the three families
    (Empirical Beta, Gaussian, Student-t) can be compared on equal footing.

    Key paper-alignment points
    --------------------------
    * ``mu`` for the GMV optimiser is derived from **observed** in-window
      sample means, not from simulated returns  (paper: "rolling sample means
      of the observed in-window returns").
    * ``n_jobs`` parallelises the per-asset SGT MLE across CPU cores.
    """

    def __init__(
        self,
        returns: pd.DataFrame,
        window: int,
        step: int = 1,
        n_sim: int = N_SIM,
        copula_family: str = 'empirical_beta',
        n_jobs: int = N_JOBS,
    ) -> None:
        self.returns = returns
        self.window = window
        self.step = step
        self.n_sim = n_sim
        self.m = returns.shape[1]
        self.copula_family = copula_family
        self.n_jobs = n_jobs

    def _make_copula(self):
        """Instantiate the requested copula estimator."""
        if self.copula_family == 'empirical_beta':
            return EmpiricalBetaCopula()
        elif self.copula_family == 'gaussian':
            return GaussianCopula()
        elif self.copula_family == 'student_t':
            return StudentTCopula()
        else:
            raise ValueError(f"Unknown copula family: {self.copula_family!r}")

    def run(self) -> pd.DataFrame:
        """Execute the rolling backtest and return a results DataFrame."""
        T = len(self.returns)
        ret_arr = self.returns.values.astype(float)
        dates_idx = self.returns.index
        cols = list(self.returns.columns)
        rng = np.random.default_rng(seed=42)

        out_dates, out_weights, out_rets = [], [], []

        t = self.window
        while t + self.step <= T:
            win = ret_arr[t - self.window: t]
            try:
                # Fit SGT marginals in parallel across assets
                sgt_params = Parallel(n_jobs=self.n_jobs)(
                    delayed(_fit_single_asset_sgt)(win[:, j])
                    for j in range(self.m)
                )
                # PIT → pseudo-uniform matrix
                U = np.column_stack([
                    np.clip(SGT(**p).cdf(win[:, j]), 1e-6, 1 - 1e-6)
                    for j, p in enumerate(sgt_params)
                ])
                # Fit copula on pseudo-uniforms (not on raw returns)
                copula = self._make_copula().fit(U)
                # Simulate copula draws and invert through SGT quantiles
                u_sim = np.clip(copula.simulate(self.n_sim, rng=rng), 1e-6, 1 - 1e-6)
                ret_sim = np.column_stack([
                    SGT(**sgt_params[j]).ppf(u_sim[:, j]) for j in range(self.m)
                ])
                cov = np.cov(ret_sim.T)
                cov = (cov + cov.T) / 2.0 + 1e-8 * np.eye(self.m)
                # mu from observed in-window returns (paper methodology)
                mu = win.mean(axis=0)
                w = gmv_optimize(cov, mu, n_constraints=3)
            except Exception as exc:
                logger.debug("Window t=%d failed: %s — fallback to EW", t, exc)
                w = np.ones(self.m) / self.m

            future = ret_arr[t: t + self.step]
            r_p = float((future @ w).sum())
            out_dates.append(dates_idx[t])
            out_weights.append(w)
            out_rets.append(r_p)
            t += self.step

        result = pd.DataFrame(out_weights, columns=cols, index=out_dates)
        result['realized_return'] = out_rets
        return result


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def plot_weight_distributions(
    results: Dict[str, pd.DataFrame],
    market: str,
    save_path: str = None,
) -> plt.Figure:
    """Box-plot of all portfolio weights pooled across windows, per copula."""
    fig, ax = plt.subplots(figsize=(10, 5))
    data_list, labels = [], []
    for copula_key, df in results.items():
        w_cols = [c for c in df.columns if c != 'realized_return']
        weights_flat = df[w_cols].values.flatten()
        data_list.append(weights_flat)
        labels.append(_COPULA_LABELS.get(copula_key, copula_key))
    ax.boxplot(data_list, tick_labels=labels, showfliers=False, patch_artist=True)
    ax.set_title(f'Portfolio Weight Distribution by Copula — {market}')
    ax.set_ylabel('Weight')
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig


def plot_exp4_cumret(
    results: Dict[str, pd.DataFrame],
    market: str,
    freq: str,
    save_path: str = None,
) -> plt.Figure:
    """Cumulative return plot with copula-specific colours."""
    fig, ax = plt.subplots(figsize=(12, 5))
    for copula_key, df in results.items():
        if 'realized_return' not in df.columns:
            continue
        cum = (1.0 + df['realized_return']).cumprod()
        ax.plot(cum.index, cum.values,
                label=_COPULA_LABELS.get(copula_key, copula_key),
                color=_COPULA_COLORS.get(copula_key, None),
                linewidth=1.4)
    ax.set_title(f'Exp 4: Copula Comparison — {market} ({freq})')
    ax.set_ylabel('Portfolio Value')
    ax.legend(fontsize=9)
    ax.set_xlabel('Date')
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ensure_results_dir()
    all_perf: Dict[str, pd.DataFrame] = {}

    for market in MARKETS:
        for freq in REBAL_FREQS:
            logger.info('Running exp_4: market=%s, freq=%d', market, freq)
            prices = load_market_prices(market)
            returns = compute_log_returns(prices)
            window = MARKET_CONFIG[market]['window']

            results_copula: Dict[str, pd.DataFrame] = {}
            for cf in ['empirical_beta', 'gaussian', 'student_t']:
                logger.info('  Copula: %s', cf)
                bt = CopulaBacktest(
                    returns, window=window, step=freq,
                    n_sim=N_SIM, copula_family=cf, n_jobs=N_JOBS,
                )
                results_copula[cf] = bt.run()

            key = f'{market}_f{freq}'
            # Cumulative plot
            plot_exp4_cumret(
                results_copula, market, f'f{freq}',
                save_path=os.path.join(RESULTS_DIR, f'exp4_cumret_{market}_f{freq}.png'),
            )
            # Weight distribution
            plot_weight_distributions(
                results_copula, market,
                save_path=os.path.join(RESULTS_DIR, f'exp4_weights_dist_{market}_f{freq}.png'),
            )
            # Rename for summarize_performance (needs 'realized_return' column)
            named = {_COPULA_LABELS.get(k, k): v for k, v in results_copula.items()}
            perf = summarize_performance(named, regime='full')
            perf.to_csv(os.path.join(RESULTS_DIR, f'exp4_perf_{market}_f{freq}.csv'))
            all_perf[key] = perf

    summary = pd.concat(all_perf, names=['market_freq'])
    summary.to_csv(os.path.join(RESULTS_DIR, 'exp4_summary.csv'))
    logger.info('Exp 4 complete.\n%s', summary.to_string())
    return all_perf


if __name__ == '__main__':
    main()
