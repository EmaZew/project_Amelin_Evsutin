"""Unified metrics table for ALL strategies, computed with ONE method.

Every metric is derived from the raw hourly balance path in
results/<name>.csv (total_balance = SPOT_balance + HEDGE_balance), so all
strategies are treated identically:

  accumulated_return  final / initial - 1                       (full year)
  cagr                (1 + accumulated_return) ** (1 / years) - 1
  oos_return          final / last-IS-balance - 1               (H2 2025)
  sharpe_is/oos/full  annualised Sharpe of hourly returns,
                      strict split: IS = ts < 2025-07-01, OOS = ts >= split
  max_drawdown        min(balance / running_max - 1)            (full year)
  fees_paid, turnover taken from results/metrics_<name>.csv where fractal
                      computes them identically for every basis strategy;
                      lending baselines have zero fees by construction.
  rebalances          strategy-initiated position changes:
                      - GBM strategies: the counter inside metrics_<name>.csv
                      - others: bars where HEDGE_size changed after the open
                        (static configs never trade by construction)
  forced_deleveraging exchange-forced position reductions: bars where
                      HEDGE_size changed for a static (never-rebalance) config.
  liquidations        bars where the perp margin was wiped (HEDGE_balance == 0
                      while SPOT_balance > 0).
  mean_alpha_oos      mean collateral share HEDGE_balance / total_balance
                      over the OOS period (NaN for lending).

Output: results/metrics_summary.csv  (full precision)
Prints a rounded human-readable table to stdout.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from run_experiments import (
    RESULTS, INITIAL_BALANCE, HOURS_PER_YEAR, is_oos_sharpe, IS_OOS_SPLIT,
)

LABELS = {
    'lending_aave_historical': 'Aave V3 USDT lending (historical)',
    'lending_constant_5pct_apy': 'Lending 5% APY (conventional)',
    'static_basis': 'Static basis 1x',
    'static_basis_2x': 'Static basis 2x',
    'dynamic_basis': 'Dynamic basis (fractal)',
    'adaptive': 'Adaptive EWMA (ours)',
    'gbm_fixed': 'Fixed GBM',
    'gbm_adaptive': 'Adaptive GBM 168h',
    'gbm_adaptive_w336': 'Adaptive GBM 336h',
    'gbm_adaptive_w168_u3': 'GBM 168h/3h (fixed fallback)',
    'gbm_adaptive_w168_u6': 'GBM 168h/6h (fixed fallback)',
    'gbm_adaptive_w336_u6': 'GBM 336h/6h (fixed fallback)',
    'gbm_adaptive_w336_u12': 'GBM 336h/12h (fixed fallback)',
}

ORDER = list(LABELS)


def discover() -> list[str]:
    skip = {'metrics_grid', 'data_description', 'adaptive_vol_trace'}
    names = []
    for p in sorted(RESULTS.glob('*.csv')):
        stem = p.stem
        if stem.startswith('metrics_') or stem in skip:
            continue
        try:
            head = pd.read_csv(p, nrows=1)
        except Exception:
            continue
        if 'total_balance' in head.columns:
            names.append(stem)
    # keep the canonical order where possible, append unknowns alphabetically
    known = [n for n in ORDER if n in names]
    unknown = sorted(n for n in names if n not in ORDER)
    return known + unknown


def strategy_row(name: str) -> dict:
    df = pd.read_csv(RESULTS / f'{name}.csv', index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    bal = df['total_balance']
    static = name.startswith('static')
    years = len(bal) / HOURS_PER_YEAR

    row = {
        'strategy': name,
        'accumulated_return': float(bal.iloc[-1] / INITIAL_BALANCE - 1),
        'cagr': (1 + float(bal.iloc[-1] / INITIAL_BALANCE - 1)) ** (1 / years) - 1,
        'oos_return': float(bal.iloc[-1] / bal.loc[bal.index < IS_OOS_SPLIT].iloc[-1] - 1),
        'max_drawdown': float((bal / bal.cummax() - 1).min()),
        'oos_max_drawdown': float((bal.loc[bal.index >= IS_OOS_SPLIT]
                                   / bal.loc[bal.index >= IS_OOS_SPLIT].cummax() - 1).min()),
    }
    s_is, s_oos, s_full = is_oos_sharpe(bal)
    if name.startswith('lending'):
        # Sharpe is meaningless for a (near-)deterministic risk-free stream:
        # report N/A regardless of the tiny day-boundary return variance.
        s_is = s_oos = s_full = float('nan')
    row.update({'sharpe_is': s_is, 'sharpe_oos': s_oos, 'sharpe_full': s_full})

    # fees / turnover from the per-strategy metrics file (uniform fractal calc)
    mfile = RESULTS / f'metrics_{name}.csv'
    if mfile.exists():
        m = pd.read_csv(mfile).iloc[0]
        for c in ('fees_paid', 'turnover'):
            row[c] = float(m[c]) if c in m.index and pd.notna(m[c]) else 0.0
        for c in ('rebalances', 'liquidations'):
            if c in m.index and pd.notna(m[c]):
                row[c] = int(m[c])
    row.setdefault('fees_paid', 0.0)
    row.setdefault('turnover', 0.0)

    # position-change accounting (unified from the raw size series)
    if 'HEDGE_size' in df.columns:
        size = df['HEDGE_size']
        changed = (size.diff().abs() > 1e-9)
        changed.iloc[0] = False  # the initial open is not a rebalance
        if static:
            # a static config never trades by construction: any post-open size
            # change is an exchange-forced reduction (e.g. static 2x on
            # 2025-08-24 18:00), not a strategy rebalance
            row['rebalances'] = 0
            row['forced_deleveraging'] = int(changed.sum())
        elif 'rebalances' not in row:
            row['rebalances'] = int(changed.sum())
            row['forced_deleveraging'] = 0
        else:  # rebalance counter already present (GBM strategies)
            row['forced_deleveraging'] = 0
        row['liquidations'] = int(((df['HEDGE_balance'] == 0)
                                   & (df['SPOT_balance'] > 0)).sum()) \
            if 'liquidations' not in row else row['liquidations']
    else:  # lending paths have no entities
        row.setdefault('rebalances', 0)
        row['forced_deleveraging'] = 0
        row.setdefault('liquidations', 0)

    # mean collateral share over OOS
    if {'HEDGE_balance', 'SPOT_balance'} <= set(df.columns):
        equity = df['total_balance'].replace(0, np.nan)
        alpha = df['HEDGE_balance'] / equity
        row['mean_alpha_oos'] = float(alpha.loc[alpha.index >= IS_OOS_SPLIT].mean())
    else:
        row['mean_alpha_oos'] = float('nan')
    return row


def main():
    names = discover()
    print('strategies:', names)
    rows = [strategy_row(n) for n in names]
    all_m = pd.DataFrame(rows).set_index('strategy')
    cols = ['accumulated_return', 'cagr', 'oos_return', 'sharpe_is', 'sharpe_oos',
            'sharpe_full', 'max_drawdown', 'oos_max_drawdown', 'fees_paid',
            'turnover', 'rebalances', 'forced_deleveraging', 'liquidations',
            'mean_alpha_oos']
    all_m[cols].to_csv(RESULTS / 'metrics_summary.csv')

    # Refresh the raw combined metrics after standalone runs, too. Keep all
    # available per-strategy fields; do not read stale aggregate CSVs.
    raw = pd.concat([pd.read_csv(RESULTS / f'metrics_{n}.csv') for n in names],
                    ignore_index=True)
    raw_cols = ['strategy', 'accumulated_return', 'cagr', 'oos_return', 'sharpe',
                'sharpe_is', 'sharpe_oos', 'sharpe_full', 'max_drawdown',
                'fees_paid', 'turnover', 'rebalances', 'forced_deleveraging',
                'liquidations', 'mean_alpha_oos']
    raw = raw.set_index('strategy').reindex(names)
    for c in ('rebalances', 'forced_deleveraging', 'liquidations', 'mean_alpha_oos'):
        raw[c] = all_m[c]
    raw.reset_index().reindex(columns=raw_cols).to_csv(RESULTS / 'metrics.csv', index=False)

    pretty = all_m[cols].copy()
    for c in ('accumulated_return', 'cagr', 'oos_return', 'max_drawdown',
              'oos_max_drawdown', 'mean_alpha_oos'):
        pretty[c] = (100 * pretty[c]).round(2)
    for c in ('sharpe_is', 'sharpe_oos', 'sharpe_full'):
        pretty[c] = pretty[c].round(2)
    pretty['fees_paid'] = pretty['fees_paid'].round(0)
    pretty['turnover'] = pretty['turnover'].round(2)
    pretty.index = [LABELS.get(s, s) for s in pretty.index]
    print(pretty.to_string())


if __name__ == '__main__':
    main()
