# Repository Knowledge for OpenHands

## Project
Semiparametric Rolling Portfolio Optimization (SGT marginals + Empirical Beta Copula + GMV).

## Layout
```
data/     — universe definitions, yfinance download, log-return helpers
src/      — SGT fitter, copula, optimizer, backtest engine
exp/      — five experiment scripts (exp_1 … exp_5) + run_all.py
tests/    — pytest suite
results/  — saved metrics, plots, RESULTS.md
```

## Data Pipeline (`data/`)

| File | Purpose |
|------|---------|
| `__init__.py` | empty package marker |
| `universe.py` | ticker lists + `MARKET_CONFIG` + `START_DATE`/`END_DATE` |
| `download.py` | `download_market_prices`, `load_market_prices`, `save_all_markets` |
| `returns.py` | `compute_log_returns`, `load_market_returns`, `get_window_returns`, `align_returns_to_common_dates` |

### Running the downloader
```bash
# from repo root — imports use `data.*` namespace
python -m data.download
# or
python data/download.py
```
Writes `data/prices_{US,IN,HK}.csv` (add to .gitignore; not committed).

### Actual downloaded shapes (2018-04-01 → 2025-03-31)
| Market | Dates | Tickers | Notes |
|--------|-------|---------|-------|
| US | 1 759 | 20 | all tickers OK |
| IN | 1 729 | 20 | all tickers OK |
| HK | 1 720 | 19 | `0011.HK` delisted → dropped (>5 % missing) |

### Key design decisions
- **Adjusted close** via `yf.download(..., auto_adjust=True)`; `'Close'` column of the MultiIndex result.
- Missing-value policy: drop ticker if >5 % NaN; then `ffill(limit=5)`; then `dropna()`.
- Each market keeps its own trading calendar — **no cross-market date alignment**.
- `get_window_returns(returns, end_idx, window)` → `returns.iloc[end_idx-window : end_idx]`.
- Tickers are representative large-caps (supplement tables unavailable); documented in `universe.py`.

## Markets
| Key | Name | Window | Tickers |
|-----|------|--------|---------|
| US | United States | 250 | S&P 500 large-caps |
| IN | India | 245 | NIFTY 50 large-caps |
| HK | Hong Kong | 244 | HKEX top-traded |

## Dependencies
`numpy`, `pandas`, `scipy`, `scikit-learn`, `statsmodels`, `matplotlib`, `seaborn`,
`yfinance`, `cvxpy`, `pytest`, `quantstats`, `pyportfolioopt`, `skfolio`

---

## `src/` module interfaces

### sgt.py
- `SGT(mu, sigma, lam, p, q)` — fitted or constructed SGT instance.
  Methods: `.cdf(x)`, `.ppf(u)`, `.logpdf(x)`, `.pdf(x)`.
- `SGT.fit(data)` — classmethod; returns SGT (Nelder-Mead MLE).
- `sgt_mle(data)` — module-level wrapper; returns `dict {mu, sigma, lam, p, q}`.

### copula.py — shared API for all three copulas
- `.fit(data)`: `EmpiricalBetaCopula` accepts raw data or pseudo-uniforms
  (rank-invariant). `GaussianCopula` / `StudentTCopula` expect pseudo-uniforms.
- `.simulate(n_samples, rng=rng)`: `rng` is a `numpy.random.Generator`.

### optimizer.py
- `solve_gmv(cov_matrix, expected_returns, use_ewo_constraint, min_weight)`
  → `(weights, portfolio_variance, feasible)`.
  Solver chain: CLARABEL → SCS → equal-weight fallback (`feasible=False`).
  Adds `1e-8 * I` regularisation internally before solving.
- `gmv_optimize(cov, mu=None, n_constraints=3)` → `(m,)` weights.
  **Clean public API** wrapping `solve_gmv`. `n_constraints=2` drops EWO.
- `compute_risk_contributions(weights, cov_matrix)` → `(m,)` summing to 1.
- `compute_portfolio_stats(realized_returns)` → dict with keys:
  `mean_return, std_return, sharpe_ratio, annualized_return,
  annualized_vol, annualized_sharpe`. Annualisation factor = ×252 / ×√252.
- `portfolio_stats(weights, returns)` → same dict plus `std` alias for `std_return`.
  Takes `(m,)` weights and `(T, m)` return matrix; computes portfolio returns first.

### backtest.py
- `STRATEGY_CONFIGS` — `{name: {copula, use_ewo}}` for 4 strategies.
- Constructor aliases: `step=` maps to `rebalance_freq`; `n_sim=` maps to `n_simulations`.
- `RollingBacktest(returns, window, rebalance_freq=1, n_simulations=100_000, strategies=None, random_state=42, step=None, n_sim=None)`
- `.run(strategy=None)`:
  - `strategy=None` → `dict[str, DataFrame]` (all configured strategies).
  - `strategy='name'` → `DataFrame` (single strategy, temporarily restricts list).
  - DataFrame index = decision dates; columns:
    `realized_return, model_vol, weights_0..m-1, risk_contrib_0..m-1`.
  - No-lookahead enforced: estimation window = `returns[t-window:t]`.
  - Decision range: `range(window, n-rebalance_freq+1, rebalance_freq)`.
  - **Copula sim cache** (`self._sim_cache`): shared per decision step, reset
    at each `t`. Prevents double-fitting when 3c and 2c share `empirical_beta`.
  - **Side-effect covariance**: `_compute_strategy_weights` sets
    `self._last_cov` for use by `_run_all()` (model_vol, risk contributions).

### diagnostics.py
- `test_multivariate_normality_energy(returns)` — Székely-Rizzo two-sample
  energy test; sub-samples to n=500, B=199 permutations.
  Returns `{statistic, p_value}`.
- `test_sgt_ad_goodness_of_fit(returns, sgt_params)` — PIT → Φ⁻¹ → AD test
  for normality; p-value interpolated from 5 tabulated levels.
  Returns `{statistic, p_value}`.
- `compute_descriptive_stats(returns)` → DataFrame columns
  `[mean, std, skewness, kurtosis, min, max]`.
- `compute_rolling_sgt_params(returns, window, step)` → DataFrame columns
  `[mu, sigma, lam, p, q]` indexed by date (last obs in each window).

---

## Test Suite (`tests/`)

```
tests/test_sgt.py       — 7 tests: PDF integral, mean/var, monotone CDF, ppf/cdf roundtrip,
                           MLE convergence, edge cases (empty/single), valid params after fit
tests/test_copula.py    — 12 tests (4 per copula): shape, range, uniform margins, reproducibility
tests/test_optimizer.py — 7 tests: weights sum to 1, nonneg, EWO satisfied, EW feasible,
                           risk-contrib sum, Sharpe definition, infeasible fallback
tests/test_backtest.py  — 4 tests: no-lookahead, eq-weights correct, output shape, regime filter
```

Run with: `python -m pytest tests/ -v`  (30 tests, ~3 s on local hardware)

### Test design rules
- All tests are self-contained; **no network calls** (synthetic data via `np.random.default_rng(42)`).
- Backtest tests use `T=120, window=60, step=5, m=6` for speed.
- Copula tests use `n_obs=300, n_sim=20_000, n_assets=4`.

## exp/ module — Experiment scripts

| Script | Description |
|--------|-------------|
| `exp_1_main_pipeline.py` | Main SGT+Copula+GMV pipeline, one market × freq at a time |
| `exp_2_benchmark_comparison.py` | All 4 strategies, outperformance rate matrix, Sharpe bar chart |
| `exp_3_diagnostics.py` | Mardia multivariate normality, KS-SGT fit test, density histograms |
| `exp_4_copula_comparison.py` | Three copula families (EmpBeta/Gaussian/t) via `CopulaBacktest` |
| `exp_5_regime_analysis.py` | Pre/Pandemic/Post regimes, Sharpe heatmap |
| `run_all.py` | Runs all 5 sequentially; writes `results/RESULTS.md` |

### `exp_utils.py` key functions
- `filter_by_regime(df, regime)` — valid values: `'pre_pandemic'`, `'pandemic'`, `'post_pandemic'`,
  `'full'`; raises `ValueError` for anything else.
- `plot_rolling_weights` — filters on `c.startswith('weights_')` (not just `c != 'realized_return'`).
- `summarize_performance(results, regime)` → DataFrame with columns:
  `mean_return, std, sharpe_ratio, annualized_return, annualized_sharpe, n_windows`.

## Numerical gotchas

1. **SGT betainc argument order** (fixed): `_base_cdf` / `_base_ppf` must call
   `betainc(q, 1/p, ...)` not `betainc(1/p, q, ...)`. Bug was corrected in `src/sgt.py`.
2. **SGT q-overflow**: for near-normal data, MLE converges to `q → ∞`.
   `backtest._fit_sgt_marginals` caps `q` at `1e4` and replaces any
   non-finite CDF/PPF outputs with empirical ranks / fitted mean.
3. **SGT cdf/ppf round-trip** precision ≈ 1e-5 after the betainc fix.
4. **SCS "LDL factorization" messages** appear when copula-estimated cov is
   near-singular; handled gracefully by CLARABEL→SCS→fallback chain.
5. **EWO infeasibility**: if the expected-return floor forces all assets
   above mean-return but that's incompatible with long-only, `solve_gmv`
   returns equal weights with `feasible=False`.

## Regime date conventions (paper)

| Label       | Start      | End        |
|-------------|------------|------------|
| Pre-pandemic | 2019-04-01 | 2020-02-29 |
| Pandemic    | 2020-03-01 | 2022-02-28 |
| Post-pandemic | 2022-03-01 | 2025-03-31 |
