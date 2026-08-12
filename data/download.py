import logging
import os

import numpy as np
import pandas as pd
import yfinance as yf

from data.universe import END_DATE, MARKET_CONFIG, START_DATE

DATA_DIR = os.path.dirname(__file__)

logger = logging.getLogger(__name__)


def download_market_prices(
    market: str,
    start: str = START_DATE,
    end: str = END_DATE,
) -> pd.DataFrame:
    """Download adjusted close prices for a market via yfinance.

    Parameters
    ----------
    market:
        Market key ('US', 'IN', or 'HK').
    start:
        Start date string (inclusive), e.g. '2018-04-01'.
    end:
        End date string (inclusive), e.g. '2025-03-31'.

    Returns
    -------
    pd.DataFrame
        Date-indexed DataFrame of adjusted close prices with surviving tickers
        as columns, after:
          - dropping any ticker with >5% missing observations,
          - forward-filling up to 5 consecutive NaN days (market holidays),
          - dropping any rows that still contain NaN.
    """
    if market not in MARKET_CONFIG:
        raise ValueError(f"Unknown market '{market}'. Valid keys: {list(MARKET_CONFIG)}")

    config = MARKET_CONFIG[market]
    tickers: list[str] = config['tickers']
    logger.info("Downloading %s prices for %d tickers (%s to %s)…", market, len(tickers), start, end)

    raw: pd.DataFrame = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
    )

    # yfinance returns MultiIndex columns (field, ticker) for multi-ticker downloads.
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw['Close'].copy()
    else:
        # Single-ticker edge-case: wrap in a DataFrame with the ticker as column name.
        prices = raw[['Close']].copy()
        prices.columns = tickers[:1]

    prices.index = pd.to_datetime(prices.index)

    # ------------------------------------------------------------------
    # 1. Drop tickers with >5% missing values across the full date range.
    # ------------------------------------------------------------------
    missing_frac = prices.isna().mean()
    keep_mask = missing_frac <= 0.05
    dropped = missing_frac[~keep_mask].index.tolist()
    if dropped:
        logger.warning("%s: Dropping %d tickers with >5%% missing values: %s", market, len(dropped), dropped)
    prices = prices.loc[:, keep_mask]

    if prices.empty:
        raise RuntimeError(f"All tickers for market '{market}' were dropped due to excessive missing data.")

    # ------------------------------------------------------------------
    # 2. Forward-fill up to 5 consecutive NaN days (e.g. local holidays).
    # ------------------------------------------------------------------
    prices = prices.ffill(limit=5)

    # ------------------------------------------------------------------
    # 3. Drop rows that still contain NaN after forward-filling.
    # ------------------------------------------------------------------
    n_before = len(prices)
    prices = prices.dropna()
    n_after = len(prices)
    if n_before != n_after:
        logger.info("%s: Dropped %d rows with residual NaN after forward-fill.", market, n_before - n_after)

    logger.info("%s: Final price matrix shape: %s  (dates × tickers)", market, prices.shape)
    return prices


def load_market_prices(market: str) -> pd.DataFrame:
    """Load prices from the local CSV cache; download and cache if absent.

    Parameters
    ----------
    market:
        Market key ('US', 'IN', or 'HK').

    Returns
    -------
    pd.DataFrame
        Date-indexed adjusted close price DataFrame.
    """
    path = os.path.join(DATA_DIR, f'prices_{market}.csv')
    if os.path.exists(path):
        logger.info("Loading %s prices from cache: %s", market, path)
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        df.index = pd.to_datetime(df.index)
        return df
    logger.info("Cache miss for %s — fetching from yfinance.", market)
    return download_market_prices(market)


def save_all_markets() -> None:
    """Download and save adjusted close prices for all configured markets.

    Persists one CSV per market to DATA_DIR with filename ``prices_{market}.csv``.
    """
    for market in MARKET_CONFIG:
        prices = download_market_prices(market)
        path = os.path.join(DATA_DIR, f'prices_{market}.csv')
        prices.to_csv(path)
        logger.info("Saved %s prices → %s  shape=%s", market, path, prices.shape)


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s  %(levelname)-8s  %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )
    save_all_markets()
