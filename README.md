# Semiparametric Rolling Portfolio Optimization with Empirical Beta Copula and SGT Marginals

## Overview

This repository reproduces the main experiments from a semiparametric portfolio optimization paper that combines:
- **Skewed Generalized t (SGT)** distribution for individual asset return marginals
- **Empirical Beta Copula** for cross-asset dependence modeling
- **Global Minimum Variance (GMV)** portfolio optimization with long-only, full-investment, and expected-return floor (EWO) constraints

## Experiments

| ID | Title |
|----|-------|
| exp_1 | Semiparametric Rolling Portfolio Optimization (main pipeline) |
| exp_2 | Benchmark Comparison of Constrained GMV Strategies |
| exp_3 | Model Diagnostics: Non-Normality and SGT Marginal Fits |
| exp_4 | Copula-Family Robustness Comparison |
| exp_5 | Crisis-Regime Evaluation (Pre/Pandemic/Post-Pandemic) |

## Repository Structure

```
repo/
├── data/           # Data loading scripts and universe definitions
├── src/            # Core implementations (SGT, copula, optimizer, backtest)
├── exp/            # Experiment scripts
├── tests/          # pytest tests
├── results/        # Artifacts (metrics, plots, RESULTS.md)
├── README.md
└── .gitignore
```

## Markets and Asset Universes

- **United States**: 20 large-cap S&P 500 firms, rolling window L=250 trading days
- **India**: 20 large-cap NIFTY 50 firms, rolling window L=245 trading days
- **Hong Kong**: 20 top-traded HKEX stocks, rolling window L=244 trading days

Data period: 2018-04-01 to 2025-03-31

## Setup

```bash
pip install -r requirements.txt
```

## Running Experiments

```bash
# Download data
python data/download.py

# Run individual experiments
python exp/exp_1_main_pipeline.py
python exp/exp_2_benchmark_comparison.py
python exp/exp_3_diagnostics.py
python exp/exp_4_copula_comparison.py
python exp/exp_5_regime_analysis.py

# Run all experiments
python exp/run_all.py
```

## Running Tests

```bash
pytest tests/ -v
```

## Key Methodology

1. **SGT Marginals**: Fit Skewed Generalized t distribution by MLE with `mean.cent=TRUE`, `var.adj=TRUE`
2. **Pseudo-Uniforms**: Transform each asset return through fitted SGT CDF
3. **Empirical Beta Copula**: Nonparametric copula using rank-based Beta distribution mixture
4. **Monte Carlo**: Simulate N=100,000 joint draws, invert through SGT quantiles
5. **Covariance**: Estimate covariance from simulated returns
6. **GMV Optimization**: `min w'Σw` subject to `1'w=1`, `w≥0`, `μ'w ≥ mean(μ)` (EWO)

## Regime Labels

- Pre-pandemic: 2019-04-01 to 2020-02-29
- Pandemic (COVID): 2020-03-01 to 2022-02-28
- Post-pandemic: 2022-03-01 to 2025-03-31

## Dependencies

See `requirements.txt` for full list. Key packages:
- `yfinance` — data download
- `scipy` — optimization and statistics
- `cvxpy` — constrained quadratic programming
- `numpy`, `pandas` — numerical computing
- `matplotlib`, `seaborn` — visualization
- `pytest` — testing
