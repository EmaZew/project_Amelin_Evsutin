"""Download and audit Hyperliquid hourly research data without changing Binance files.

Usage: python download_hyperliquid.py [--start 2025-07-01 --end 2026-07-01]
Dependencies: pandas, numpy, pyarrow, huggingface_hub.
Ironflow: CC BY-NC 4.0; retain attribution if redistributing.
The script does not fill missing market or funding observations automatically.
"""
import argparse
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'data' / 'hyperliquid'
CANDLES = 'ironflow/hyperliquid-candles-1h'
FUNDING = 'ironflow/hyperliquid-funding'
MARK = 'ironflow/hyperliquid-open-interest'
POOL = 'aa70268e-4b52-42bf-a116-608b370f9501'


def monthly(repo, months, market, columns):
    chunks = []
    for month in months:
        name = f'data/{month}.parquet'
        print(f'{repo}: {name}', flush=True)
        path = hf_hub_download(repo_id=repo, repo_type='dataset', filename=name)
        x = pd.read_parquet(path, columns=['market', 'timestamp', *columns],
                            filters=[('market', '==', market)])
        chunks.append(x)
    x = pd.concat(chunks, ignore_index=True)
    x['timestamp'] = pd.to_datetime(x['timestamp'], utc=True)
    return x.sort_values('timestamp')


def audit(x, time_col, expected, label):
    idx = pd.DatetimeIndex(x[time_col])
    missing = expected.difference(idx)
    duplicates = int(idx.duplicated().sum())
    off_grid = idx.difference(expected)
    report = dict(rows=len(x), expected=len(expected), missing=len(missing),
                  duplicates=duplicates, off_grid=len(off_grid),
                  first_missing=[str(t) for t in missing[:15]],
                  first=str(idx.min()), last=str(idx.max()))
    print(label, json.dumps(report, ensure_ascii=False), flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start', default='2025-07-01')
    p.add_argument('--end', default='2026-07-01', help='exclusive UTC end')
    p.add_argument('--mark', action='store_true', help='also download mark/oracle series')
    args = p.parse_args()
    start, end = [pd.Timestamp(t, tz='UTC') for t in (args.start, args.end)]
    if start >= end or start != start.normalize() or end != end.normalize():
        p.error('Choose an increasing interval with UTC midnight boundaries.')
    if start < pd.Timestamp('2025-05-26', tz='UTC') or end > pd.Timestamp('2026-08-01', tz='UTC'):
        p.error('Requested interval exceeds documented complete-day candle coverage.')
    expected = pd.date_range(start, end, freq='h', inclusive='left')
    months = pd.period_range(start.tz_localize(None), (end-pd.Timedelta(hours=1)).tz_localize(None), freq='M')
    OUT.mkdir(parents=True, exist_ok=True)
    reports = {}
    def keep(x, col):
        return x.loc[(x[col] >= start) & (x[col] < end)].copy()
    for market, name in [('UETH/USDC', 'spot'), ('ETH-PERP', 'perp')]:
        x = monthly(CANDLES, months, market, ['open','high','low','close','volume','trades'])
        x = keep(x, 'timestamp').rename(columns={'timestamp':'openTime'})
        reports[name] = audit(x, 'openTime', expected, name)
        vals = x[['open','high','low','close']]
        reports[name]['invalid_prices'] = int((~np.isfinite(vals) | (vals <= 0)).any(axis=1).sum())
        x.drop(columns='market').to_csv(OUT / f'{name}_1h.csv', index=False)
    # Funding may be stamped milliseconds before the nominal settlement hour.
    # Load neighbouring months where available, retain exact timestamp, and
    # round to nearest hour only within one minute; never substitute zero.
    fm = pd.period_range((start-pd.Timedelta(minutes=1)).tz_localize(None),
                         min(end, pd.Timestamp('2026-07-31 23:59:59',tz='UTC')).tz_localize(None), freq='M')
    f = monthly(FUNDING, fm, 'ETH-PERP', ['funding_rate','premium'])
    f['fundingTime'] = f['timestamp'].dt.round('h')
    f = keep(f, 'fundingTime')
    reports['funding'] = audit(f, 'fundingTime', expected, 'funding')
    reports['funding']['timestamp_offset_over_60s'] = int(((f['timestamp']-f['fundingTime']).abs()>pd.Timedelta(minutes=1)).sum())
    reports['funding']['invalid_rates'] = int((~np.isfinite(f['funding_rate'])).sum())
    f.rename(columns={'timestamp':'rawFundingTime','funding_rate':'fundingRate'}).drop(columns='market').to_csv(OUT/'funding_1h.csv',index=False)
    if args.mark:
        m = keep(monthly(MARK, months, 'ETH-PERP', ['mark_price','oracle_price']), 'timestamp')
        reports['mark'] = audit(m, 'timestamp', expected, 'mark')
        reports['mark']['invalid_prices'] = int((~np.isfinite(m[['mark_price','oracle_price']]) | (m[['mark_price','oracle_price']] <= 0)).any(axis=1).sum())
        m.drop(columns='market').to_csv(OUT/'mark_oracle_1h.csv',index=False)
    try:
        with urlopen(f'https://yields.llama.fi/chart/{POOL}',timeout=60) as resp:
            a = pd.DataFrame(json.load(resp)['data'])
        a['date'] = pd.to_datetime(a['timestamp'],utc=True).dt.normalize()
        a = keep(a,'date').dropna(subset=['apyBase']).sort_values('date')
        reports['aave'] = audit(a,'date',pd.date_range(start,end,freq='D',inclusive='left'),'aave')
        a['date'] = a['date'].dt.strftime('%Y-%m-%d')
        a[['date','apyBase','apy','tvlUsd']].to_csv(OUT/'aave_v3_usdc_apy.csv',index=False)
    except Exception as exc:
        reports['aave'] = {'error':str(exc)}
        print('Aave download failed:',exc)
    report = dict(start=str(start),end_exclusive=str(end),sources=[CANDLES,FUNDING,MARK] if args.mark else [CANDLES,FUNDING],aave_pool=POOL,series=reports)
    (OUT/'coverage.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    fields = ['missing','duplicates','off_grid','invalid_prices','invalid_rates','timestamp_offset_over_60s']
    good = all('error' not in r and not any(r.get(k,0) for k in fields) for r in reports.values())
    print('All checks passed.' if good else 'Coverage issues detected: inspect coverage.json before backtesting.')
    if not good:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
