# Approximation note: supplement tables from the original paper are unavailable.
# The tickers below are representative large-cap stocks from each market, chosen
# to match the paper's description (S&P 500 / NIFTY 50 / HKEX top-traded).

US_TICKERS = [
    'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'NVDA', 'BRK-B', 'JPM', 'JNJ', 'V',
    'PG', 'MA', 'HD', 'UNH', 'DIS', 'BAC', 'ADBE', 'CRM', 'NFLX', 'CSCO'
]

INDIA_TICKERS = [
    'RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', 'INFY.NS', 'ICICIBANK.NS',
    'HINDUNILVR.NS', 'ITC.NS', 'SBIN.NS', 'BHARTIARTL.NS', 'KOTAKBANK.NS',
    'WIPRO.NS', 'AXISBANK.NS', 'LT.NS', 'MARUTI.NS', 'TITAN.NS',
    'SUNPHARMA.NS', 'ULTRACEMCO.NS', 'BAJFINANCE.NS', 'NESTLEIND.NS', 'POWERGRID.NS'
]

HK_TICKERS = [
    '0700.HK', '0005.HK', '0939.HK', '1299.HK', '0941.HK',
    '2318.HK', '0388.HK', '2628.HK', '0883.HK', '1109.HK',
    '0016.HK', '0011.HK', '1398.HK', '0823.HK', '0003.HK',
    '0066.HK', '0006.HK', '0002.HK', '0012.HK', '0101.HK'
]

MARKET_CONFIG = {
    'US': {'tickers': US_TICKERS, 'window': 250, 'name': 'United States'},
    'IN': {'tickers': INDIA_TICKERS, 'window': 245, 'name': 'India'},
    'HK': {'tickers': HK_TICKERS, 'window': 244, 'name': 'Hong Kong'},
}

START_DATE = '2018-04-01'
END_DATE = '2025-03-31'
