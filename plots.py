"""Generate figures and data-description stats for the project.

Outputs figures/*.png (and *.pdf for the comparison figures) plus
results/data_description.csv.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
FIGURES = ROOT / 'figures'
FIGURES.mkdir(exist_ok=True)

# Same strict IS/OOS split as the backtest protocol (see run_experiments.py)
from run_experiments import IS_OOS_SPLIT  # noqa: E402

# Same strict calendar-2025 window as run_experiments.load_data(): drop the
# final bar stamped 2026-01-01 00:00 so stats match the backtest (8,760 bars).
END_EXCL = pd.Timestamp('2026-01-01', tz='UTC')

plt.rcParams.update({'figure.figsize': (11, 5), 'axes.grid': True, 'grid.alpha': 0.3})


def load(name) -> pd.DataFrame:
    df = pd.read_csv(RESULTS / f'{name}.csv', index_col=0)
    if 'timestamp' in df.columns:
        df = df.set_index(pd.to_datetime(df['timestamp'], utc=True)).drop(columns=['timestamp'])
    else:
        df.index = pd.to_datetime(df.index, utc=True)
    return df


# Friendly labels; unknown strategy files fall back to their file name.
LABELS = {
    'lending': 'Constant 5% APY lending benchmark',
    'lending_constant_5pct_apy': 'Lending 5% APY (conventional)',
    'lending_aave_historical': 'Aave V3 USDT lending (historical)',
    'static_basis': 'Static basis 1x',
    'static_basis_2x': 'Static basis 2x (no rebal)',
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

# strategies shown on the headline comparison charts (the w336 variant and the
# conventional 5% lending benchmark live on their dedicated charts)
MAIN = ['lending_aave_historical', 'static_basis', 'static_basis_2x',
        'dynamic_basis', 'adaptive', 'gbm_fixed', 'gbm_adaptive']


def discover_strategies() -> list[str]:
    """Every results/<name>.csv with a total_balance column = one strategy.

    New strategies (e.g. a GBM-collateral variant) are picked up
    automatically: just write results/<name>.csv with a total_balance column
    and, if needed, add a label to LABELS.
    """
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
    return names


def main():
    # equity curves (all strategies, auto-discovered)
    strategies = discover_strategies()
    print('strategies on plots:', strategies)
    fig, ax = plt.subplots()
    for name in strategies:
        df = load(name)
        nav = df['total_balance'] / 1_000_000
        ax.plot(nav.index, nav, label=LABELS.get(name, name), lw=1.2)
    ax.set_title('ETH/USDT spot-perp basis: NAV (2025, $1M initial)')
    ax.set_ylabel('NAV')
    ax.legend()
    fig.autofmt_xdate()
    fig.savefig(FIGURES / 'equity_curves.png', dpi=150, bbox_inches='tight')
    plt.close(fig)

    # drawdowns (basis strategies; lending is ~flat by construction)
    fig, ax = plt.subplots()
    for name in strategies:
        if 'lending' in name:
            continue
        df = load(name)
        nav = df['total_balance']
        dd = nav / nav.cummax() - 1
        ax.plot(dd.index, 100 * dd, label=LABELS.get(name, name), lw=1.0)
    ax.set_title('Drawdown (%)')
    ax.set_ylabel('Drawdown, %')
    ax.legend()
    fig.autofmt_xdate()
    fig.savefig(FIGURES / 'drawdowns.png', dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 1) headline comparison: equity of the main strategies, full year
    fig, ax = plt.subplots()
    for name in [s for s in MAIN if s in strategies]:
        df = load(name)
        nav = df['total_balance'] / 1_000_000
        ax.plot(nav.index, nav, label=LABELS.get(name, name), lw=1.2)
    ax.axvline(IS_OOS_SPLIT, color='gray', ls='--', lw=0.8)
    ax.text(IS_OOS_SPLIT, ax.get_ylim()[1], ' OOS start (2025-07-01)',
            va='top', fontsize=8, color='gray')
    ax.set_title('ETH/USDT spot-perp basis: NAV of the main strategies (2025, $1M initial)')
    ax.set_ylabel('NAV')
    ax.legend(loc='upper left', fontsize=8, ncols=2)
    fig.autofmt_xdate()
    for ext in ('png', 'pdf'):
        fig.savefig(FIGURES / f'equity_curves_main.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)

    # 2) the same strategies, OOS period only, rebased to 1.0 at the split
    fig, ax = plt.subplots()
    for name in [s for s in MAIN if s in strategies]:
        df = load(name)
        nav = df['total_balance']
        nav = nav.loc[nav.index >= IS_OOS_SPLIT]
        nav = nav / nav.iloc[0]
        ax.plot(nav.index, nav, label=LABELS.get(name, name), lw=1.2)
    ax.set_title('OOS period only (2025-07-01 .. 2025-12-31), NAV rebased to 1.0')
    ax.set_ylabel('NAV (OOS)')
    ax.legend(loc='upper left', fontsize=8, ncols=2)
    fig.autofmt_xdate()
    for ext in ('png', 'pdf'):
        fig.savefig(FIGURES / f'equity_curves_oos.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)

    # 3) collateral share vs the GBM corridor: Fixed GBM and Adaptive GBM 168h
    #    (moved after the market-data section: uses the spot index)

    # 4) accumulated return vs transaction costs, all basis strategies
    fee_rows = []
    for name in [s for s in strategies if not s.startswith('lending')]:
        mfile = RESULTS / f'metrics_{name}.csv'
        if mfile.exists():
            m = pd.read_csv(mfile).iloc[0]
            fee_rows.append({'strategy': LABELS.get(name, name),
                             'ret': 100 * float(m['accumulated_return']),
                             'fees_pct': 100 * float(m['fees_paid']) / 1_000_000,
                             'turnover': float(m['turnover'])})
    fee_df = pd.DataFrame(fee_rows).sort_values('ret')
    ypos = np.arange(len(fee_df))
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.barh(ypos - 0.2, fee_df['ret'], height=0.4, color='tab:green', label='accumulated return, %')
    ax.barh(ypos + 0.2, fee_df['fees_pct'], height=0.4, color='tab:red', label='fees paid, % of initial capital')
    ax.set_yticks(ypos, fee_df['strategy'], fontsize=9)
    ax.axvline(0, color='black', lw=0.8)
    ax.set_xlabel('% (of $1M initial)')
    ax.set_title('Return vs transaction costs (full year 2025)')
    ax.legend(fontsize=9)
    fig.savefig(FIGURES / 'return_vs_costs.png', dpi=200, bbox_inches='tight')
    plt.close(fig)

    # 5) GBM window comparison: fixed vs 168h vs 336h rolling volatility
    gbms = ['gbm_fixed', 'gbm_adaptive', 'gbm_adaptive_w336']
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name in gbms:
        df = load(name)
        nav = df['total_balance'] / 1_000_000
        axes[0].plot(nav.index, nav, label=LABELS.get(name, name), lw=1.2)
    axes[0].axvline(IS_OOS_SPLIT, color='gray', ls='--', lw=0.8)
    axes[0].set_title('NAV: GBM collateral controllers')
    axes[0].set_ylabel('NAV')
    axes[0].legend(fontsize=9)
    wins = pd.DataFrame([{
        'strategy': LABELS.get(n, n),
        'oos_return_pct': 100 * float(pd.read_csv(RESULTS / f'metrics_{n}.csv').iloc[0]['oos_return']),
        'sharpe_oos': float(pd.read_csv(RESULTS / f'metrics_{n}.csv').iloc[0]['sharpe_oos']),
        'rebalances': int(pd.read_csv(RESULTS / f'metrics_{n}.csv').iloc[0]['rebalances']),
    } for n in gbms])
    x = np.arange(len(wins))
    tops = np.maximum(wins['oos_return_pct'], wins['rebalances'] / 10.0)
    b = axes[1].bar(x - 0.2, wins['oos_return_pct'], width=0.4, color='tab:blue', label='OOS return, %')
    axes[1].bar(x + 0.2, wins['rebalances'] / 10.0, width=0.4, color='tab:purple', label='rebalances / 10')
    for xi, (s, nreb) in enumerate(zip(wins['sharpe_oos'], wins['rebalances'])):
        axes[1].annotate(f'Sh={s:.2f}, {int(nreb)} rebal',
                         (xi, tops.iloc[xi] + 0.18), ha='center', fontsize=8)
    axes[1].bar_label(b, fmt='%.2f%%', fontsize=8)
    axes[1].set_ylim(0, float(tops.max()) + 0.55)
    axes[1].set_xticks(x, wins['strategy'], fontsize=9)
    axes[1].set_title('GBM window comparison (OOS)')
    axes[1].legend(fontsize=9)
    fig.autofmt_xdate()
    for ext in ('png', 'pdf'):
        fig.savefig(FIGURES / f'gbm_window_comparison.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)

    # Exploratory periodic-update runs: fixed corridor between update bars.
    variants = [('gbm_adaptive', '168/1'), ('gbm_adaptive_w168_u3', '168/3'),
                ('gbm_adaptive_w168_u6', '168/6'), ('gbm_adaptive_w336', '336/1'),
                ('gbm_adaptive_w336_u6', '336/6'), ('gbm_adaptive_w336_u12', '336/12')]
    variants = [(n, label) for n, label in variants if n in strategies]
    values = [pd.read_csv(RESULTS / f'metrics_{n}.csv').iloc[0] for n, _ in variants]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    names = [label for _, label in variants]
    axes[0].bar(names, [v['sharpe_oos'] for v in values], color='tab:blue')
    fixed = pd.read_csv(RESULTS / 'metrics_gbm_fixed.csv').iloc[0]
    axes[0].axhline(fixed['sharpe_oos'], ls='--', color='gray', label='Fixed GBM')
    axes[0].set_ylabel('Sharpe OOS')
    axes[0].legend()
    axes[1].bar(names, [v['rebalances'] for v in values], color='tab:purple')
    axes[1].axhline(fixed['rebalances'], ls='--', color='gray', label='Fixed GBM')
    axes[1].set_ylabel('Rebalances (full year)')
    axes[1].legend()
    for ax in axes:
        ax.set_xlabel('Rolling window / update interval (hours)')
    fig.suptitle('Exploratory GBM: fixed corridor between updates')
    fig.tight_layout()
    fig.savefig(FIGURES / 'gbm_update_sensitivity.png', dpi=200, bbox_inches='tight')
    plt.close(fig)

    # price, basis and funding
    spot = pd.read_csv(ROOT / 'data' / 'ethusdt_spot_1h_2025.csv', parse_dates=['openTime'], index_col='openTime')
    perp = pd.read_csv(ROOT / 'data' / 'ethusdt_perp_1h_2025.csv', parse_dates=['openTime'], index_col='openTime')
    fund = pd.read_csv(ROOT / 'data' / 'ethusdt_funding_2025.csv', parse_dates=['fundingTime'], index_col='fundingTime')
    spot = spot[spot.index < END_EXCL]
    perp = perp[perp.index < END_EXCL]

    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    axes[0].plot(spot.index, spot['close'], lw=0.8, label='Spot close')
    axes[0].plot(perp.index, perp['close'], lw=0.8, alpha=0.7, label='Perp close')
    axes[0].set_title('ETHUSDT spot vs perpetual (1h closes)')
    axes[0].legend()
    basis = (perp['close'] - spot['close']) / spot['close'] * 100
    axes[1].plot(basis.index, basis, lw=0.6, color='tab:purple')
    axes[1].set_title('Basis (perp - spot) / spot, %')
    axes[2].bar(fund.index, fund['fundingRate'] * 100, width=0.25)
    axes[2].set_title('Funding rate per 8h event, %')
    fig.autofmt_xdate()
    fig.savefig(FIGURES / 'market_data.png', dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 3) collateral share vs the GBM corridor: Fixed GBM and Adaptive GBM 168h
    spot_idx = spot.index[:8760]
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for ax, name in zip(axes, ('gbm_fixed', 'gbm_adaptive')):
        tr = pd.read_csv(RESULTS / f'{name}_band_trace.csv')
        tr = tr[tr['bar'] < len(spot_idx)]
        idx = spot_idx[tr['bar']]
        ax.plot(idx, 100 * tr['alpha_before'], lw=0.9, color='tab:blue',
                label='collateral share alpha (before actions)')
        ax.fill_between(idx, 100 * tr['lower'], 100 * tr['upper'],
                        color='tab:orange', alpha=0.2, label='corridor [lower, upper]')
        ax.plot(idx, 100 * tr['target'], lw=1.0, color='tab:orange',
                ls='--', label='target alpha')
        ax.set_ylabel('alpha, % of equity')
        ax.set_title(LABELS.get(name, name))
        ax.legend(loc='upper right', fontsize=8)
    axes[1].set_xlabel('2025')
    fig.suptitle('GBM controllers: collateral share vs corridor', y=0.995)
    fig.autofmt_xdate()
    for ext in ('png', 'pdf'):
        fig.savefig(FIGURES / f'gbm_band_trace.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)

    # adaptive vol trace + regime
    trace = pd.read_csv(RESULTS / 'adaptive_vol_trace.csv', index_col=0, parse_dates=False)
    idx = spot.index[:len(trace)]
    fig, ax1 = plt.subplots()
    ax1.plot(idx, trace['ewma_vol'] * 100, lw=0.8, color='tab:blue', label='EWMA vol (hourly, %)')
    ax1.set_ylabel('EWMA hourly vol, %')
    ax2 = ax1.twinx()
    ax2.step(idx, trace['target_leverage'], where='post', color='tab:red', lw=1.0, alpha=0.6)
    ax2.set_ylabel('Target leverage')
    ax2.set_ylim(0, 4.5)
    ax1.set_title('Adaptive strategy: EWMA volatility and target leverage')
    fig.autofmt_xdate()
    fig.savefig(FIGURES / 'adaptive_regime.png', dpi=150, bbox_inches='tight')
    plt.close(fig)

    # data description stats
    ret_h = np.log(spot['close']).diff().dropna()
    stats = {
        'bars_hourly': len(spot),
        'start': str(spot.index[0]), 'end': str(spot.index[-1]),
        'missing_spot_hours': int(8760 - len(spot)),
        'eth_price_start': float(spot['close'].iloc[0]),
        'eth_price_end': float(spot['close'].iloc[-1]),
        'eth_price_min': float(spot['low'].min()), 'eth_price_max': float(spot['high'].max()),
        'hourly_vol_ann_pct': float(ret_h.std() * np.sqrt(24 * 365) * 100),
        'funding_events': len(fund),
        'funding_mean_8h_pct': float(fund['fundingRate'].mean() * 100),
        'funding_min_8h_pct': float(fund['fundingRate'].min() * 100),
        'funding_max_8h_pct': float(fund['fundingRate'].max() * 100),
        'funding_neg_share_pct': float((fund['fundingRate'] < 0).mean() * 100),
        'funding_ann_apr_pct': float(fund['fundingRate'].mean() * 3 * 365 * 100),
        'basis_mean_pct': float(basis.mean()), 'basis_std_pct': float(basis.std()),
        'basis_min_pct': float(basis.min()), 'basis_max_pct': float(basis.max()),
    }
    pd.DataFrame([stats]).T.to_csv(RESULTS / 'data_description.csv', header=['value'])
    print(pd.DataFrame([stats]).T)


if __name__ == '__main__':
    main()
