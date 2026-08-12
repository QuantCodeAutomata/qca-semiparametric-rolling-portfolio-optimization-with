import numpy as np
import pandas as pd

from data.download import load_market_prices


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute daily log returns from an adjusted close price DataFrame.

    The return at date *t* for asset *j* is defined as::

        R_{t,j} = log(P_{t,j} / P_{t-1,j})

    The first row (which would be NaN after differencing) is dropped, so the
    returned DataFrame has ``len(prices) - 1`` rows and the same columns as
    *prices*.

    Parameters
    ----------
    prices:
        Date-indexed adjusted close price DataFrame (dates × tickers).
        Must contain at least two rows and no NaN values.

    Returns
    -------
    pd.DataFrame
        Log-return DataFrame aligned to ``prices.index[1:]``.

    Raises
    ------
    ValueError
        If *prices* has fewer than 2 rows.
    """
    if len(prices) < 2:
        raise ValueError(f"prices must have at least 2 rows; got {len(prices)}.")

    log_returns = np.log(prices / prices.shift(1)).iloc[1:]
    return log_returns


def load_market_returns(market: str) -> pd.DataFrame:
    """Load adjusted close prices for *market* and return daily log returns.

    Parameters
    ----------
    market:
        Market key ('US', 'IN', or 'HK').

    Returns
    -------
    pd.DataFrame
        Log-return DataFrame (dates × tickers) with the first price date
        consumed by the differencing step.
    """
    prices = load_market_prices(market)
    return compute_log_returns(prices)


def get_window_returns(returns: pd.DataFrame, end_idx: int, window: int) -> pd.DataFrame:
    """Extract a rolling window of *window* return rows ending at *end_idx*.

    Selects the slice ``returns.iloc[end_idx - window : end_idx]``, i.e. the
    *window* rows strictly before position *end_idx* (exclusive upper bound,
    consistent with Python slice semantics).

    Parameters
    ----------
    returns:
        Full log-return DataFrame (dates × tickers).
    end_idx:
        Exclusive upper row index (0-based).  Must satisfy
        ``window <= end_idx <= len(returns)``.
    window:
        Number of trading-day rows to include.  Must be a positive integer.

    Returns
    -------
    pd.DataFrame
        Sub-DataFrame of shape ``(window, n_tickers)``.

    Raises
    ------
    ValueError
        If *end_idx* or *window* are out of range, or if the resulting slice
        does not contain exactly *window* rows.
    """
    if window <= 0:
        raise ValueError(f"window must be a positive integer; got {window}.")
    if end_idx < window:
        raise ValueError(
            f"end_idx ({end_idx}) must be >= window ({window}); "
            "insufficient history for the requested slice."
        )
    if end_idx > len(returns):
        raise ValueError(
            f"end_idx ({end_idx}) exceeds the number of return rows ({len(returns)})."
        )

    window_ret = returns.iloc[end_idx - window : end_idx]

    if len(window_ret) != window:
        raise ValueError(
            f"Expected {window} rows in window slice but got {len(window_ret)}. "
            "This should not happen — check index integrity."
        )

    return window_ret


def align_returns_to_common_dates(returns_dict: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Validate a per-market returns dictionary and return it unchanged.

    Each market operates on its own trading calendar (NYSE, NSE, HKEX) and
    uses a fixed rolling window measured in that market's own trading days.
    Cross-market date alignment is therefore intentionally **not** performed;
    each market's return series is kept on its native calendar.

    Parameters
    ----------
    returns_dict:
        Mapping from market key (e.g. ``'US'``, ``'IN'``, ``'HK'``) to its
        log-return DataFrame (dates × tickers).

    Returns
    -------
    dict[str, pd.DataFrame]
        The same mapping, unmodified.

    Raises
    ------
    TypeError
        If *returns_dict* is not a dict or any value is not a DataFrame.
    ValueError
        If any DataFrame is empty or contains zero columns.
    """
    if not isinstance(returns_dict, dict):
        raise TypeError(f"returns_dict must be a dict; got {type(returns_dict).__name__}.")

    for market, df in returns_dict.items():
        if not isinstance(df, pd.DataFrame):
            raise TypeError(
                f"returns_dict['{market}'] must be a pd.DataFrame; "
                f"got {type(df).__name__}."
            )
        if df.empty:
            raise ValueError(f"returns_dict['{market}'] is empty.")
        if df.shape[1] == 0:
            raise ValueError(f"returns_dict['{market}'] has no columns (tickers).")

    # Each market's returns stay on its own calendar — no cross-market merging.
    return returns_dict
