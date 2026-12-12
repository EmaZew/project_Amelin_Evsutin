"""Download historical data for the project.

Downloads:
  - Spot klines 1h        (api.binance.com /api/v3/klines) via fractal loaders
  - Perpetual klines 1h   (fapi.binance.com /fapi/v1/klines) via fractal loaders
  - Funding rate history  (fapi.binance.com /fapi/v1/fundingRate) via fractal loaders
  - Aave V3 Ethereum USDT supply APY, daily (DeFiLlama Yields API, direct REST)

Caches everything to CSV in ./data (relative to this file).
"""
import csv
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from fractal.loaders.binance import (
    BinanceFundingLoader, BinancePriceLoader, BinanceSpotPriceLoader,
)

START = datetime(2025, 1, 1, tzinfo=timezone.utc)
END = datetime(2026, 1, 1, tzinfo=timezone.utc)
DATA_DIR = Path(__file__).resolve().parent / 'data'
DATA_DIR.mkdir(exist_ok=True)

# DeFiLlama Yields pool id: Aave V3 Ethereum USDT (main aToken market).
AAVE_USDT_POOL_ID = 'f981a304-bb6c-45b8-b0c5-fd2f515ad23a'
AAVE_YEARS = ('2025',)


def download_aave_usdt_apy() -> None:
    """Daily supply APY (apyBase, excludes rewards) of Aave V3 ETH USDT."""
    url = f'https://yields.llama.fi/chart/{AAVE_USDT_POOL_ID}'
    with urllib.request.urlopen(url, timeout=60) as resp:
        payload = json.load(resp)
    rows = [r for r in payload['data']
            if r['timestamp'][:4] in AAVE_YEARS and r.get('apyBase') is not None]
    with open(DATA_DIR / 'aave_v3_usdt_apy_2025.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['date', 'apyBase', 'apy', 'tvlUsd'])
        for r in rows:
            w.writerow([r['timestamp'][:10], r['apyBase'], r.get('apy'), r.get('tvlUsd')])
    print('aave v3 usdt apy (daily):', len(rows), 'rows')


def main() -> None:
    spot = BinanceSpotPriceLoader('ETHUSDT', interval='1h', start_time=START, end_time=END)
    spot.read(with_run=True)
    print('spot klines:', len(spot._data), 'rows')
    spot._data.to_csv(DATA_DIR / 'ethusdt_spot_1h_2025.csv', index=False)

    perp = BinancePriceLoader('ETHUSDT', interval='1h', start_time=START, end_time=END)
    perp.read(with_run=True)
    print('perp klines:', len(perp._data), 'rows')
    perp._data.to_csv(DATA_DIR / 'ethusdt_perp_1h_2025.csv', index=False)

    fund = BinanceFundingLoader('ETHUSDT', start_time=START, end_time=END)
    fund.read(with_run=True)
    print('funding events:', len(fund._data), 'rows')
    fund._data.to_csv(DATA_DIR / 'ethusdt_funding_2025.csv', index=False)

    download_aave_usdt_apy()


if __name__ == '__main__':
    main()
