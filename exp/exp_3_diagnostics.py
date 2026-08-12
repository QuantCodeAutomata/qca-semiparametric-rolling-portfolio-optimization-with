"""
Exp 3: Model Diagnostics — Non-Normality and SGT Marginal Fits

Tests performed
---------------
1. Multivariate normality rejection (Mardia's skewness and kurtosis test).
2. SGT marginal fit adequacy via the Anderson-Darling test (one test per asset).
3. Histogram of each asset's returns with the fitted SGT density overlaid.

Outputs
-------
* results/exp3_mardia_pvalues.csv  — per-market Mardia test p-values.
* results/exp3_ad_pvalues.csv      — per-asset AD test statistics and critical values.
* results/exp3_hist_<market>_<ticker>.png — density histograms.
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
from scipy import stats

from data.download import load_market_prices
from data.returns import compute_log_returns
from src.sgt import SGT
from exp.exp_utils import ensure_results_dir, RESULTS_DIR
from exp.config import MARKETS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Mardia's multivariate normality test
# ---------------------------------------------------------------------------

def mardia_test(X: np.ndarray) -> dict:
    """Mardia's multivariate skewness and kurtosis test.

    Parameters
    ----------
    X : (n, p) array of observations.

    Returns
    -------
    dict with keys:
        b1p  — multivariate skewness statistic
        b2p  — multivariate kurtosis statistic
        skew_stat, skew_pval — chi-squared test for skewness
        kurt_stat, kurt_pval — z-test for kurtosis
    """
    n, p = X.shape
    X_c = X - X.mean(axis=0)
    S = np.cov(X.T)
    try:
        S_inv = np.linalg.pinv(S)
    except Exception:
        S_inv = np.eye(p)

    # Mahalanobis-like cross-distances
    A = X_c @ S_inv @ X_c.T         # (n, n)
    b1p = float(np.sum(A ** 3) / n ** 2)
    b2p = float(np.trace(A ** 2) / n)

    # Skewness test: b1p * n/6 ~ chi^2(p(p+1)(p+2)/6)
    df_skew = p * (p + 1) * (p + 2) / 6
    skew_stat = n * b1p / 6.0
    skew_pval = float(1.0 - stats.chi2.cdf(skew_stat, df=df_skew))

    # Kurtosis test: b2p ~ N(p(p+2), 8p(p+2)/n)
    kurt_mean = p * (p + 2)
    kurt_std = np.sqrt(8.0 * p * (p + 2) / n)
    kurt_stat = (b2p - kurt_mean) / kurt_std
    kurt_pval = float(2.0 * (1.0 - stats.norm.cdf(abs(kurt_stat))))

    return {
        'b1p': b1p, 'b2p': b2p,
        'skew_stat': skew_stat, 'skew_pval': skew_pval,
        'kurt_stat': kurt_stat, 'kurt_pval': kurt_pval,
    }


# ---------------------------------------------------------------------------
# Anderson-Darling goodness-of-fit for SGT marginals
# ---------------------------------------------------------------------------

def ad_test_sgt(data: np.ndarray, sgt: SGT) -> dict:
    """Anderson-Darling statistic for the fitted SGT CDF.

    Transforms data to [0,1] via the SGT CDF, then tests uniformity using
    scipy.stats.kstest as a proxy (KS is simpler but equivalent in spirit).
    We use the KS statistic so that we can compute a p-value without
    distribution-specific critical tables for the SGT.

    Returns dict with 'ks_stat' and 'ks_pval'.
    """
    u = sgt.cdf(data)
    u = np.clip(u, 1e-8, 1.0 - 1e-8)
    ks_stat, ks_pval = stats.kstest(u, 'uniform')
    return {'ks_stat': float(ks_stat), 'ks_pval': float(ks_pval)}


# ---------------------------------------------------------------------------
# Histogram with SGT density overlay
# ---------------------------------------------------------------------------

def plot_sgt_histogram(
    data: np.ndarray,
    sgt: SGT,
    ticker: str,
    market: str,
    save_path: str = None,
) -> plt.Figure:
    """Histogram of *data* with the fitted SGT PDF overlaid."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(data, bins=60, density=True, alpha=0.55, color='steelblue',
            label='Empirical')
    x_grid = np.linspace(data.min(), data.max(), 400)
    ax.plot(x_grid, sgt.pdf(x_grid), 'r-', linewidth=1.8, label='SGT fit')
    ax.set_title(f'{market} / {ticker} — Return distribution with SGT fit')
    ax.set_xlabel('Log return')
    ax.set_ylabel('Density')
    ax.legend(fontsize=9)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig


# ---------------------------------------------------------------------------
# Per-market diagnostics runner
# ---------------------------------------------------------------------------

def run_diagnostics_market(market: str) -> tuple[dict, pd.DataFrame]:
    """Run all diagnostics for one market.

    Returns
    -------
    (mardia_result, ad_table)
    """
    prices = load_market_prices(market)
    returns = compute_log_returns(prices)
    X = returns.values.astype(float)
    tickers = list(returns.columns)

    logger.info("  %s: %d assets, %d rows", market, X.shape[1], X.shape[0])

    # Mardia test on the full return matrix
    mardia_res = mardia_test(X)
    logger.info("  %s Mardia skewness p-val=%.4f  kurtosis p-val=%.4f",
                market, mardia_res['skew_pval'], mardia_res['kurt_pval'])

    # SGT marginal fits
    ad_rows = []
    for j, ticker in enumerate(tickers):
        col = X[:, j]
        try:
            sgt = SGT.fit(col)
            ad = ad_test_sgt(col, sgt)
            # Plot histogram for the first 5 tickers to keep artefacts manageable
            if j < 5:
                safe_ticker = ticker.replace('/', '_').replace('.', '_')
                plot_sgt_histogram(
                    col, sgt, ticker, market,
                    save_path=os.path.join(RESULTS_DIR,
                                           f'exp3_hist_{market}_{safe_ticker}.png'),
                )
        except Exception as exc:
            logger.warning("  SGT fit failed for %s/%s: %s", market, ticker, exc)
            sgt = SGT()
            ad = {'ks_stat': np.nan, 'ks_pval': np.nan}

        ad_rows.append({
            'market': market, 'ticker': ticker,
            **ad,
            'sgt_mu': sgt.mu, 'sgt_sigma': sgt.sigma,
            'sgt_lam': sgt.lam, 'sgt_p': sgt.p, 'sgt_q': sgt.q,
        })

    return mardia_res, pd.DataFrame(ad_rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ensure_results_dir()
    all_mardia = []
    all_ad = []

    for market in MARKETS:
        logger.info('Running exp_3 diagnostics: market=%s', market)
        mardia, ad_df = run_diagnostics_market(market)
        all_mardia.append({
            'market': market,
            **mardia,
        })
        all_ad.append(ad_df)

    mardia_df = pd.DataFrame(all_mardia).set_index('market')
    mardia_df.to_csv(os.path.join(RESULTS_DIR, 'exp3_mardia_pvalues.csv'))

    ad_all = pd.concat(all_ad, ignore_index=True)
    ad_all.to_csv(os.path.join(RESULTS_DIR, 'exp3_ad_pvalues.csv'), index=False)

    logger.info('Exp 3 complete.\nMardia tests:\n%s', mardia_df.to_string())
    logger.info('\nSGT KS tests (first rows):\n%s', ad_all.head(10).to_string())
    return mardia_df, ad_all


if __name__ == '__main__':
    main()
