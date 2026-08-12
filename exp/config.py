"""
Central configuration for experiment runs.

FULL REPLICATION (paper settings):
  N_SIM = 100_000, REBAL_FREQS = [1, 5]

DEMO RUN (fast mode for CI / testing):
  N_SIM = 2_000, REBAL_FREQS = [5]   ← defaults below

Change N_SIM and REBAL_FREQS here to switch between modes.
"""

# Monte Carlo draws per rolling window.
# Paper uses 100_000; 2_000 is fast and still demonstrates methodology.
N_SIM: int = 2_000

# Rebalancing frequencies to evaluate.
# 1 = daily, 5 = weekly.  Use [1, 5] for full replication.
REBAL_FREQS: list = [5]

# Markets to run.
MARKETS: list = ["US", "IN", "HK"]

# --- Performance settings ---

# Parallel workers for per-window SGT asset fitting.
# -1 = use all available CPUs; 1 = sequential (safest, no joblib overhead).
# Recommended: 4 to avoid memory pressure with large N_SIM.
N_JOBS: int = 4

# Cache rolling backtest results to disk (results/.cache/).
# Subsequent experiments with identical (strategies, window, freq, n_sim, data)
# skip the full rolling loop and load from pickle — significant speedup for
# exp_2, exp_4, and exp_5 which reuse exp_1's computation.
CACHE_RESULTS: bool = True
