"""Rolling-window portfolio backtest engine.

Supported strategies
--------------------
copula_cov_3constraint
    SGT marginals + Empirical Beta Copula for covariance estimation + GMV
    with full-investment, long-only, and EWO (expected-return floor) constraints.

data_cov_3constraint
    Sample (empirical) covariance + GMV with the same 3 constraints.

copula_cov_2constraint
    SGT marginals + Empirical Beta Copula + GMV with only full-investment
    and long-only constraints (no EWO).

eq_weights
    Constant equal-weight (1/m per asset), no optimisation.

Pipeline (copula strategies, per decision date)
-----------------------------------------------
1. Extract the previous L days of returns (strictly no look-ahead).
2. Fit SGT marginals to each asset column by MLE.
3. Apply the probability integral transform (PIT) to obtain pseudo-uniforms.
4. Fit the empirical beta copula to the pseudo-uniforms.
5. Simulate N=100,000 draws; invert through SGT quantile functions.
6. Estimate covariance from the simulated returns.
7. Solve the GMV optimisation.
8. Apply weights for the next rebalancing horizon (f days).
9. Record realised portfolio return (sum of daily log returns over f days).
"""

import hashlib
import logging
import os
import pickle
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.copula import EmpiricalBetaCopula, GaussianCopula, StudentTCopula
from src.optimizer import compute_risk_contributions, compute_portfolio_stats, solve_gmv
from src.sgt import SGT, sgt_mle

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level cache directory (can be overridden)
# ---------------------------------------------------------------------------
_CACHE_DIR: str = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "results", ".cache"
)

# ---------------------------------------------------------------------------
# Module-level SGT helper (must be picklable by joblib)
# ---------------------------------------------------------------------------

def _fit_single_asset_sgt(col: np.ndarray) -> dict:
    """Fit SGT MLE to one asset column; return param dict (with fallback)."""
    fallback = {
        "mu":    float(col.mean()),
        "sigma": float(max(col.std(ddof=1), 1e-8)),
        "lam":   0.0,
        "p":     2.0,
        "q":     10.0,
    }
    try:
        p_dict = sgt_mle(col)
        p_dict["q"] = float(min(p_dict["q"], 1e4))
        if not all(np.isfinite(v) for v in p_dict.values()):
            raise ValueError("Non-finite SGT parameters.")
        return p_dict
    except Exception:
        return fallback


# ---------------------------------------------------------------------------
# Strategy registry
# ---------------------------------------------------------------------------

STRATEGY_CONFIGS: Dict[str, dict] = {
    "copula_cov_3constraint": {"copula": "empirical_beta", "use_ewo": True},
    "data_cov_3constraint":   {"copula": "sample",         "use_ewo": True},
    "copula_cov_2constraint": {"copula": "empirical_beta", "use_ewo": False},
    "eq_weights":             {"copula": None,             "use_ewo": False},
}


# ---------------------------------------------------------------------------
# Main backtest class
# ---------------------------------------------------------------------------

class RollingBacktest:
    """Rolling-window portfolio backtest engine.

    At each decision time *t* the engine:

    1. Extracts the previous ``window`` days of returns (no look-ahead).
    2. Fits SGT marginals to each asset (shared across copula strategies at
       the same *t* to avoid redundant computation).
    3. Transforms returns to pseudo-uniforms via the fitted SGT CDF.
    4. Fits the requested copula and simulates ``n_simulations`` draws.
    5. Inverts through the SGT quantile functions to obtain simulated returns.
    6. Estimates the covariance matrix from the simulated returns.
    7. Solves the GMV optimisation with the configured constraints.
    8. Holds the portfolio for the next ``rebalance_freq`` days.
    9. Records the realised return (sum of daily log-returns over the period).

    Parameters
    ----------
    returns : pd.DataFrame
        (T × m) DataFrame of daily log returns with a ``DatetimeIndex``.
    window : int
        Estimation-window length in trading days (e.g. 250 for US).
    rebalance_freq : int
        Holding-period length: 1 for daily rebalancing, 5 for weekly.
    n_simulations : int
        Monte-Carlo draws used by copula strategies to estimate covariance.
    strategies : list of str, optional
        Subset of ``STRATEGY_CONFIGS`` to run.  Defaults to all four.
    random_state : int
        Seed for the internal numpy random-number generator.
    """

    def __init__(
        self,
        returns: pd.DataFrame,
        window: int,
        rebalance_freq: int = 1,
        n_simulations: int = 100_000,
        strategies: Optional[List[str]] = None,
        random_state: int = 42,
        n_jobs: int = 1,
        cache_results: bool = True,
        cache_dir: Optional[str] = None,
        # Convenience aliases used by experiment scripts
        step: int = None,
        n_sim: int = None,
    ) -> None:
        self.returns = returns
        self.window = window
        self.rebalance_freq = step if step is not None else rebalance_freq
        self.n_simulations = n_sim if n_sim is not None else n_simulations
        self.strategies = strategies if strategies is not None else list(STRATEGY_CONFIGS)
        self.random_state = random_state
        # joblib parallel workers for per-window SGT asset fitting (n_jobs=-1 → all CPUs)
        self.n_jobs = n_jobs
        self.cache_results = cache_results
        self.cache_dir = cache_dir if cache_dir is not None else _CACHE_DIR

        # Validated against the registry
        for s in self.strategies:
            if s not in STRATEGY_CONFIGS:
                raise ValueError(
                    f"Unknown strategy {s!r}. Choose from {sorted(STRATEGY_CONFIGS)}."
                )

        # Internal state set/reset per decision step (thread-unsafe by design)
        self._last_cov: Optional[np.ndarray] = None
        self._sim_cache: Dict[str, np.ndarray] = {}
        self.rng = np.random.default_rng(random_state)

    # ------------------------------------------------------------------
    # Public runner
    # ------------------------------------------------------------------

    def run(
        self,
        strategy: Optional[str] = None,
    ) -> "pd.DataFrame | Dict[str, pd.DataFrame]":
        """Execute the rolling backtest.

        Parameters
        ----------
        strategy : str, optional
            When provided, run only this strategy and return its result as a
            plain ``pd.DataFrame``.  When *None* (default), run all configured
            strategies and return a ``dict`` mapping strategy name → DataFrame.

        Returns
        -------
        pd.DataFrame
            (when *strategy* is given) Result for that single strategy.
        dict[str, pd.DataFrame]
            (when *strategy* is None) Results for every configured strategy.

        The estimation window uses only data strictly before the decision date
        (no look-ahead).  Simulated returns from a shared copula type are
        cached within each decision step to avoid redundant fitting.

        Each DataFrame is indexed by decision date with columns::

            realized_return,
            weights_0 … weights_{m-1},
            model_vol,
            risk_contrib_0 … risk_contrib_{m-1}
        """
        # If a single strategy is requested, temporarily narrow the list
        if strategy is not None:
            if strategy not in STRATEGY_CONFIGS:
                raise ValueError(
                    f"Unknown strategy {strategy!r}. "
                    f"Choose from {sorted(STRATEGY_CONFIGS)}."
                )
            orig_strategies = self.strategies
            self.strategies = [strategy]
            result_dict = self._run_all()
            self.strategies = orig_strategies
            return result_dict[strategy]

        return self._run_all()

    # ------------------------------------------------------------------
    # Cache helpers
    # ------------------------------------------------------------------

    def _cache_key(self) -> str:
        """Stable string key that identifies this exact computation."""
        parts = [
            "_".join(sorted(self.strategies)),
            str(self.window),
            str(self.rebalance_freq),
            str(self.n_simulations),
            str(self.returns.shape),
            str(self.returns.index[0]),
            str(self.returns.index[-1]),
            "_".join(self.returns.columns.astype(str).tolist()),
        ]
        return hashlib.sha256("|".join(parts).encode()).hexdigest()[:20]

    def _cache_path(self) -> str:
        return os.path.join(self.cache_dir, f"bt_{self._cache_key()}.pkl")

    def _load_cache(self) -> Optional[Dict[str, pd.DataFrame]]:
        path = self._cache_path()
        if os.path.exists(path):
            try:
                with open(path, "rb") as f:
                    data = pickle.load(f)
                logger.info("Loaded backtest results from cache: %s", path)
                return data
            except Exception as exc:
                logger.warning("Cache load failed (%s); re-running backtest.", exc)
        return None

    def _save_cache(self, results: Dict[str, pd.DataFrame]) -> None:
        os.makedirs(self.cache_dir, exist_ok=True)
        path = self._cache_path()
        try:
            with open(path, "wb") as f:
                pickle.dump(results, f, protocol=pickle.HIGHEST_PROTOCOL)
            logger.info("Saved backtest results to cache: %s", path)
        except Exception as exc:
            logger.warning("Cache save failed: %s", exc)

    # ------------------------------------------------------------------
    # Core runner
    # ------------------------------------------------------------------

    def _run_all(self) -> Dict[str, pd.DataFrame]:
        # ---- cache lookup ----
        if self.cache_results:
            cached = self._load_cache()
            if cached is not None:
                # Return only the requested strategies (superset may be cached)
                return {s: cached[s] for s in self.strategies if s in cached}

        ret_arr = self.returns.values.astype(float)
        dates_idx = self.returns.index
        n, m = ret_arr.shape

        records: Dict[str, list] = {s: [] for s in self.strategies}

        # Does at least one strategy need SGT fitting?
        needs_sgt = any(
            STRATEGY_CONFIGS[s]["copula"] not in (None, "sample")
            for s in self.strategies
        )

        total_windows = len(range(self.window, n - self.rebalance_freq + 1, self.rebalance_freq))
        log_every = max(1, total_windows // 10)

        # Decision times: t is the first index of the out-of-sample holding period
        for step_i, t in enumerate(
            range(self.window, n - self.rebalance_freq + 1, self.rebalance_freq)
        ):
            if step_i % log_every == 0:
                logger.info(
                    "Window %d/%d (date=%s)", step_i + 1, total_windows, dates_idx[t]
                )

            window_returns = ret_arr[t - self.window: t]       # (window, m)
            future_returns = ret_arr[t: t + self.rebalance_freq]  # (f, m)
            date = dates_idx[t]

            # Fit SGT marginals once per step (shared across copula strategies)
            # Uses joblib parallel across assets when n_jobs != 1.
            sgt_params: Optional[List[dict]] = (
                self._fit_sgt_marginals(window_returns) if needs_sgt else None
            )

            # Reset within-step copula simulation cache
            self._sim_cache = {}

            for strategy in self.strategies:
                self._last_cov = None
                try:
                    weights = self._compute_strategy_weights(
                        window_returns, strategy, sgt_params
                    )
                except Exception as exc:
                    logger.warning(
                        "Weight computation failed for strategy=%s at t=%d: %s "
                        "— falling back to equal weights.",
                        strategy, t, exc,
                    )
                    weights = np.ones(m) / m
                    self._last_cov = np.cov(window_returns.T)

                cov = self._last_cov
                model_vol = float(np.sqrt(max(float(weights @ cov @ weights), 0.0)))
                rc = compute_risk_contributions(weights, cov)
                realized = self._compute_realized_return(weights, future_returns)

                row: dict = {
                    "realized_return": realized,
                    "model_vol": model_vol,
                }
                for j in range(m):
                    row[f"weights_{j}"] = float(weights[j])
                    row[f"risk_contrib_{j}"] = float(rc[j])
                row["date"] = date
                records[strategy].append(row)

        out: Dict[str, pd.DataFrame] = {}
        for strategy in self.strategies:
            df = pd.DataFrame(records[strategy]).set_index("date")
            df.index.name = "date"
            out[strategy] = df

        # ---- cache save ----
        if self.cache_results:
            self._save_cache(out)

        return out

    # ------------------------------------------------------------------
    # Step-level helpers
    # ------------------------------------------------------------------

    def _fit_sgt_marginals(self, window_returns: np.ndarray) -> List[dict]:
        """Fit SGT to each asset column of *window_returns*.

        When ``self.n_jobs != 1``, the fits are parallelised across assets with
        joblib using the module-level ``_fit_single_asset_sgt`` function (which
        is picklable).  The sequential fallback (n_jobs=1) avoids joblib overhead
        for small asset counts.

        Parameters
        ----------
        window_returns : (window, m) array of daily log returns.

        Returns
        -------
        List of m parameter dicts, each with keys ``mu, sigma, lam, p, q``.
        """
        cols = [window_returns[:, j] for j in range(window_returns.shape[1])]
        if self.n_jobs == 1:
            return [_fit_single_asset_sgt(c) for c in cols]
        return Parallel(n_jobs=self.n_jobs, prefer="threads")(
            delayed(_fit_single_asset_sgt)(c) for c in cols
        )

    def _transform_to_uniforms(
        self,
        window_returns: np.ndarray,
        sgt_params: List[dict],
    ) -> np.ndarray:
        """Apply the probability integral transform to each asset.

        Parameters
        ----------
        window_returns : (window, m) array of daily log returns.
        sgt_params     : List of m fitted SGT parameter dicts.

        Returns
        -------
        (window, m) array of pseudo-uniforms clipped to ``[1e-6, 1-1e-6]``
        for numerical stability in subsequent copula fitting.  Any NaN produced
        by the SGT CDF (e.g. for extreme parameter values) is replaced by the
        empirical rank-based pseudo-uniform.
        """
        n, m = window_returns.shape
        U = np.empty((n, m), dtype=float)
        for j, params in enumerate(sgt_params):
            sgt = SGT(**params)
            u_j = sgt.cdf(window_returns[:, j])
            # Replace non-finite CDF values with empirical ranks
            bad = ~np.isfinite(u_j)
            if bad.any():
                from scipy.stats import rankdata
                ranks = rankdata(window_returns[:, j])
                u_j[bad] = ranks[bad] / (n + 1.0)
            U[:, j] = u_j
        return np.clip(U, 1e-6, 1.0 - 1e-6)

    def _simulate_returns(
        self,
        U: np.ndarray,
        sgt_params: List[dict],
        copula_type: str,
    ) -> np.ndarray:
        """Simulate joint returns via copula then invert through SGT quantiles.

        Parameters
        ----------
        U          : (window, m) pseudo-uniform matrix from PIT.
        sgt_params : List of m fitted SGT parameter dicts.
        copula_type: One of ``"empirical_beta"``, ``"gaussian"``,
                     ``"student_t"``.

        Returns
        -------
        (n_simulations, m) array of simulated log returns.  Any NaN or Inf
        produced by the SGT PPF is replaced by the fitted mean for that asset.
        """
        if copula_type == "empirical_beta":
            copula = EmpiricalBetaCopula().fit(U)
        elif copula_type == "gaussian":
            copula = GaussianCopula().fit(U)
        elif copula_type == "student_t":
            copula = StudentTCopula().fit(U)
        else:
            raise ValueError(f"Unknown copula type: {copula_type!r}.")

        U_sim = copula.simulate(self.n_simulations, rng=self.rng)
        U_sim = np.clip(U_sim, 1e-6, 1.0 - 1e-6)

        m = U_sim.shape[1]
        X_sim = np.empty_like(U_sim)
        for j, params in enumerate(sgt_params):
            sgt = SGT(**params)
            x_j = sgt.ppf(U_sim[:, j])
            # Replace non-finite PPF values with the fitted asset mean
            bad = ~np.isfinite(x_j)
            if bad.any():
                x_j = np.where(bad, params["mu"], x_j)
            X_sim[:, j] = x_j
        return X_sim

    def _compute_strategy_weights(
        self,
        window_returns: np.ndarray,
        strategy: str,
        sgt_params: Optional[List[dict]],
    ) -> np.ndarray:
        """Compute portfolio weights for *strategy* given the estimation window.

        As a side-effect, sets ``self._last_cov`` to the covariance matrix used
        so that ``run()`` can derive ``model_vol`` and risk contributions without
        changing this method's public return type.

        For copula strategies, simulated returns keyed by copula type are cached
        in ``self._sim_cache`` so that two strategies sharing the same copula
        family (e.g. ``copula_cov_3constraint`` and ``copula_cov_2constraint``)
        only pay the simulation cost once per decision step.

        Parameters
        ----------
        window_returns : (window, m) array of daily log returns.
        strategy       : Key in ``STRATEGY_CONFIGS``.
        sgt_params     : Pre-fitted SGT param dicts (None for non-copula strategies).

        Returns
        -------
        (m,) weight vector summing to 1 with all entries >= 0.
        """
        config = STRATEGY_CONFIGS[strategy]
        m = window_returns.shape[1]

        if strategy == "eq_weights":
            cov = np.cov(window_returns.T)
            self._last_cov = (cov + cov.T) / 2.0 + 1e-8 * np.eye(m)
            return np.ones(m) / m

        use_ewo: bool = config["use_ewo"]
        copula_type: Optional[str] = config["copula"]

        if copula_type == "sample":
            cov = np.cov(window_returns.T)
            mu = window_returns.mean(axis=0)
        else:
            # Copula-based covariance — use cache to share simulation across strategies.
            # mu uses the observed in-window sample means per paper methodology:
            # "the rolling sample means of the observed in-window returns".
            if copula_type not in self._sim_cache:
                U = self._transform_to_uniforms(window_returns, sgt_params)
                sim_returns = self._simulate_returns(U, sgt_params, copula_type)
                self._sim_cache[copula_type] = sim_returns
            sim_returns = self._sim_cache[copula_type]
            cov = np.cov(sim_returns.T)
            mu = window_returns.mean(axis=0)  # observed means, not simulated (paper spec)

        # Symmetrise and regularise before storing and solving
        cov = (cov + cov.T) / 2.0 + 1e-8 * np.eye(m)
        self._last_cov = cov

        weights, _, _ = solve_gmv(cov, mu, use_ewo_constraint=use_ewo)
        return weights

    def _compute_realized_return(
        self,
        weights: np.ndarray,
        future_returns: np.ndarray,
    ) -> float:
        """Compute realised portfolio return over the holding period.

        For both daily (f=1) and weekly (f=5) rebalancing the portfolio is
        held at fixed weights for the entire period.  The realised return is
        the sum of daily log-return contributions::

            R_portfolio = sum_{tau=1}^{f} (w · r_tau)

        Parameters
        ----------
        weights        : (m,) portfolio weight vector.
        future_returns : (f, m) array of daily log returns in the holding period.

        Returns
        -------
        float — portfolio log return over the holding period.
        """
        daily_portfolio = future_returns @ weights   # (f,)
        return float(daily_portfolio.sum())


# ---------------------------------------------------------------------------
# Post-processing helpers
# ---------------------------------------------------------------------------

def aggregate_results(results: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Aggregate backtest results into a summary statistics DataFrame.

    Parameters
    ----------
    results : dict
        Output of :meth:`RollingBacktest.run` — maps strategy name to a
        DataFrame with a ``realized_return`` column.

    Returns
    -------
    pd.DataFrame
        One row per strategy, indexed by strategy name, with columns:
        ``mean_return, std_return, sharpe_ratio, annualized_return,
        annualized_vol, annualized_sharpe``.
    """
    rows: list = []
    for strategy, df in results.items():
        stats = compute_portfolio_stats(df["realized_return"].values)
        rows.append({"strategy": strategy, **stats})
    return pd.DataFrame(rows).set_index("strategy")


def compute_regime_stats(
    results: Dict[str, pd.DataFrame],
    regime_dates: Dict[str, Tuple[str, str]],
) -> pd.DataFrame:
    """Compute performance statistics broken down by market regime.

    Parameters
    ----------
    results : dict
        Output of :meth:`RollingBacktest.run`.
    regime_dates : dict
        Maps regime label (e.g. ``"pandemic"``) to a ``(start, end)`` tuple
        of ISO-8601 date strings (e.g. ``("2020-03-01", "2022-02-28")``).
        Both endpoints are inclusive.

    Returns
    -------
    pd.DataFrame
        Columns: ``regime, strategy, mean_return, std_return, sharpe_ratio,
        annualized_return, annualized_vol, annualized_sharpe``.
    """
    rows: list = []
    for regime_name, (start, end) in regime_dates.items():
        for strategy, df in results.items():
            mask = (df.index >= start) & (df.index <= end)
            subset = df.loc[mask, "realized_return"].values
            if len(subset) == 0:
                continue
            stats = compute_portfolio_stats(subset)
            rows.append({"regime": regime_name, "strategy": strategy, **stats})
    return pd.DataFrame(rows)
