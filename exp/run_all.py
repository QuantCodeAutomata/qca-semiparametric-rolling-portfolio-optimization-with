import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

"""
Run all experiments sequentially and compile a RESULTS.md summary.

Usage
-----
    python exp/run_all.py

Outputs
-------
All experiment artefacts are written to ``results/``.
A Markdown summary is appended (or created) at ``results/RESULTS.md``.
"""

import logging
import time
import traceback
from datetime import datetime

import pandas as pd

from exp.exp_1_main_pipeline import main as run_exp1
from exp.exp_2_benchmark_comparison import main as run_exp2
from exp.exp_3_diagnostics import main as run_exp3
from exp.exp_4_copula_comparison import main as run_exp4
from exp.exp_5_regime_analysis import main as run_exp5
from exp.exp_utils import RESULTS_DIR, ensure_results_dir

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-8s  %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Experiment registry
# ---------------------------------------------------------------------------

_EXPERIMENTS = [
    ('exp_1', 'Semiparametric Rolling Portfolio Optimization', run_exp1),
    ('exp_2', 'Benchmark Comparison of Constrained GMV Strategies', run_exp2),
    ('exp_3', 'Model Diagnostics: Non-Normality and SGT Marginal Fits', run_exp3),
    ('exp_4', 'Copula-Family Robustness Comparison', run_exp4),
    ('exp_5', 'Crisis-Regime Evaluation (Pre/Pandemic/Post-Pandemic)', run_exp5),
]


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_all() -> dict:
    ensure_results_dir()
    outcomes: dict = {}

    for exp_id, title, runner in _EXPERIMENTS:
        logger.info('=' * 60)
        logger.info('Starting %s: %s', exp_id, title)
        logger.info('=' * 60)
        t0 = time.perf_counter()
        try:
            result = runner()
            elapsed = time.perf_counter() - t0
            outcomes[exp_id] = {'status': 'OK', 'elapsed_s': elapsed, 'result': result}
            logger.info('%s finished in %.1f s', exp_id, elapsed)
        except Exception:
            elapsed = time.perf_counter() - t0
            tb = traceback.format_exc()
            outcomes[exp_id] = {'status': 'FAILED', 'elapsed_s': elapsed, 'traceback': tb}
            logger.error('%s FAILED after %.1f s\n%s', exp_id, elapsed, tb)

    _write_results_md(outcomes)
    return outcomes


# ---------------------------------------------------------------------------
# RESULTS.md writer
# ---------------------------------------------------------------------------

def _write_results_md(outcomes: dict) -> None:
    md_path = os.path.join(RESULTS_DIR, 'RESULTS.md')
    now = datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')
    lines = [
        f'# Experiment Results\n',
        f'Generated: {now}\n',
        '',
        '## Run Summary\n',
        '| Experiment | Title | Status | Duration (s) |',
        '|------------|-------|--------|--------------|',
    ]
    for exp_id, title, _ in _EXPERIMENTS:
        info = outcomes.get(exp_id, {})
        status = info.get('status', 'NOT RUN')
        elapsed = f"{info.get('elapsed_s', 0.0):.1f}"
        lines.append(f'| {exp_id} | {title} | {status} | {elapsed} |')

    lines += ['', '---', '', '## Per-Experiment Notes', '']
    for exp_id, title, _ in _EXPERIMENTS:
        info = outcomes.get(exp_id, {})
        lines.append(f'### {exp_id}: {title}\n')
        if info.get('status') == 'FAILED':
            lines.append('**Status:** FAILED\n')
            lines.append('```')
            lines.append(info.get('traceback', ''))
            lines.append('```\n')
        else:
            lines.append(f'**Status:** {info.get("status", "NOT RUN")}')
            lines.append(f'**Duration:** {info.get("elapsed_s", 0.0):.1f} s\n')
            result = info.get('result')
            if isinstance(result, pd.DataFrame):
                lines.append('**Result preview:**\n')
                lines.append('```')
                lines.append(result.head(5).to_string())
                lines.append('```\n')
        lines.append('')

    with open(md_path, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    logger.info('RESULTS.md written to %s', md_path)


if __name__ == '__main__':
    run_all()
